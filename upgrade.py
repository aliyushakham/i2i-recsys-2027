"""Ranking with corrected negative sampling, buyer context and candidate comparisons."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from rerank import ALL, SHORT, extended, initial_top, standardized
from rank import IDCG
from context import PERSONAL, ITEM
from intent import inverse_order
import gc
import tempfile

CONTEXT = ALL + PERSONAL + ITEM
COMPETE = [
    "interest_mix",
    "late_demand",
    "buyer_contact",
    "profile_messages",
    "seed_co_contact",
    "latent_profile",
    "profile_fast",
    "profile_votes",
    "own_priority",
    "real_dwell",
    "contact_per_active",
    "distinct_contact_rate",
    "contact_velocity",
]
NAMES = (
    CONTEXT
    + ["relative_" + x for x in COMPETE]
    + ["strength_" + x for x in COMPETE]
    + ["agreement", "broad_support", "intent_support", "personal_support", "fused_rank"]
)
IDX = [CONTEXT.index(k) for k in COMPETE]
SUPPORT = [
    ALL.index(k)
    for k in [
        "cf_rank",
        "rank_retrieval",
        "buyer_vote_rank",
        "latent_rank",
        "rank_profile_contact",
        "trend_rank",
        "message_rank",
        "buyer_contact_rank",
        "own_priority_rank",
    ]
]


def enrich(cache, day, vocab, parts=None):
    for qs, off, ids, y, r, x, meta, initial in extended(cache, day, vocab, parts):
        k = meta.part.iloc[0]
        with np.load(cache / f"context{day}/{k}.npz") as f:
            assert np.array_equal(f["items"], ids) and np.array_equal(f["qids"], qs)
            z = np.empty((len(x), len(NAMES)), dtype=np.float32)
            z[:, : len(ALL)] = x
            z[:, len(ALL) : len(CONTEXT)] = f["X"]
        for a, b in zip(off[:-1], off[1:]):
            if b <= a:
                continue
            block = z[a:b]
            values = np.maximum(0, np.nan_to_num(block[:, IDX]))
            rel = np.column_stack([inverse_order(v) for v in values.T])
            strength = values / np.maximum(1e-8, values.max(axis=0))
            votes = np.nan_to_num(block[:, SUPPORT])
            total = np.sum(votes / (1 + 10 * votes), axis=1)
            broad = np.sum(votes[:, :4] / (1 + 8 * votes[:, :4]), axis=1)
            intent = np.sum(votes[:, [4, 6, 7]] / (1 + 8 * votes[:, [4, 6, 7]]), axis=1)
            own = rel[:, 8] + rel[:, 9]
            block[:, len(CONTEXT) :] = np.column_stack(
                [rel, strength, total, broad, intent, own, inverse_order(total)]
            )
        yield qs, off, ids, y, r, z, meta


def collect(cache, days, vocab, buffer):
    rng = np.random.default_rng(411)
    ys = []
    weights = []
    groups = []
    for day in days:
        last = set(
            pd.read_parquet(
                cache / f"latest{day}.parquet", columns=["request_id"]
            ).request_id
        )
        for qs, off, ids, y, r, x, meta in enrich(cache, day, vocab):
            for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
                truth = y[a:b].astype(bool)
                if not truth.any():
                    continue
                block = x[a:b]
                # Keep personal items, plus likely alternatives from multiple sources.
                popular = block[:, -1] >= 0.05
                seen = np.isfinite(block[:, ALL.index("own_priority")])
                likely = (block[:, ALL.index("cf_rank")] >= 0.2) | (
                    block[:, ALL.index("trend_rank")] >= 0.2
                )
                p = np.select([seen, popular, likely], [1.0, 0.52, 0.25], default=0.045)
                take = truth | (rng.random(b - a) < p)
                group = take.sum()
                # Inverse inclusion for negatives. A common positive multiplier only shifts the log odds.
                w = np.where(truth[take], 12.0, 1.0 / p[take]) / 12.0
                factor = (1.65 if qs[j] in last else 0.55) / IDCG[min(10, r[j])]
                buffer.write(block[take].tobytes())
                ys.append(y[a:b][take])
                weights.append((w * factor).astype("float32"))
                groups.append(group)
        print("Context training", day, len(groups), sum(groups), flush=True)
    buffer.flush()
    return (
        np.memmap(buffer, mode="r", dtype=np.float32, shape=(sum(groups), len(NAMES))),
        np.concatenate(ys),
        np.concatenate(weights),
        np.array(groups),
    )


def fit_context(cache, days, vocab, folder, pair=True):
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryFile(dir=cache) as buffer:
        x, y, w, g = collect(cache, days, vocab, buffer)
    print("Context matrix", x.shape, y.sum(), flush=True)
    opts = dict(
        learning_rate=0.04,
        num_leaves=27,
        min_data_in_leaf=105,
        lambda_l2=5,
        feature_fraction=0.73,
        max_bin=80,
        num_threads=4,
        verbosity=-1,
        seed=421,
        deterministic=True,
        force_col_wise=True,
        objective="binary",
    )
    for kind in ["global", "pair"] if pair else ["global"]:
        if kind == "pair":
            opts.update(
                objective="lambdarank",
                seed=981,
                num_leaves=19,
                learning_rate=0.035,
                label_gain=[0, 1],
                lambda_l2=7,
                lambdarank_truncation_level=12,
            )
            found = np.add.reduceat(y, np.r_[0, np.cumsum(g)[:-1]])
            wt = np.minimum(w, 1.8) * np.repeat(IDCG[np.minimum(found, 10)], g)
        else:
            wt = w
        ds = lgb.Dataset(
            x,
            label=y,
            weight=wt,
            group=g if kind == "pair" else None,
            feature_name=NAMES,
            categorical_feature=["category", "region"],
        )
        m = lgb.train(opts, ds, num_boost_round=250 if kind == "global" else 210)
        m.save_model(str(folder / f"{kind}.txt"))
        print(kind, "done", flush=True)
        del ds, m
        gc.collect()


def load_context(folder, pair=True):
    return [
        lgb.Booster(model_file=str(folder / f"{kind}.txt"))
        for kind in (["global", "pair"] if pair else ["global"])
    ]


def predictions(cache, day, vocab, models, extras, parts=None):
    screen, contact, order = models
    for qs, off, ids, y, r, x, meta in enrich(cache, day, vocab, parts):
        raw = screen.predict(x[:, SHORT], raw_score=True, num_threads=4)
        kept = initial_top(ids, off, raw)
        chosen = np.concatenate(kept)
        p, s = np.zeros((2, len(ids)))
        if len(chosen):
            mat = x[chosen, : len(ALL)]
            p[chosen] = contact.predict(mat, raw_score=True, num_threads=4)
            s[chosen] = order.predict(mat, num_threads=4)
        other = (
            [m.predict(x[chosen], raw_score=True, num_threads=4) for m in extras]
            if len(chosen)
            else [np.array([]), np.array([])]
        )
        cur = 0
        for j, k in enumerate(kept):
            n = len(k)
            vals = [raw[k], p[k], s[k]] + [e[cur : cur + n] for e in other]
            scores = (
                np.column_stack([standardized(u) for u in vals])
                if n
                else np.empty((0, 5))
            )
            cur += n
            yield (
                qs[j],
                meta.user_id.iloc[j],
                ids[k],
                scores,
                y[k],
                r[j],
                y[off[j] : off[j + 1]].sum(),
                x[off[j], CONTEXT.index("all_visits")] if n else 0,
            )


def write(data, cache, vocab, models, extras, weights, path):
    assert all(w == 0 for w in weights[len(extras) + 3 :])
    rows = {}
    for q, _, ids, scores, *rest in predictions(cache, 0, vocab, models, extras):
        order = np.lexsort((ids, -(scores @ weights[: scores.shape[1]])))[:10]
        rows[q] = " ".join(map(str, ids[order]))
    df = pd.read_parquet(data / "requests.parquet", columns=["request_id"])
    df["item_ids"] = df.request_id.map(rows)
    assert len(rows) == len(df) and df.item_ids.notna().all()
    df.to_csv(path, index=False, encoding="utf-8")
