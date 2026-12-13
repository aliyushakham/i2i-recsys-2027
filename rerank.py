"""Estimate contact probabilities and pairwise ranking scores over a multi-source pool."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from intent import SIGNALS
from rank import CI, DISCOUNT, FEATURES, IDCG, batches, standardized

ALL = FEATURES + SIGNALS
assert len(set(ALL)) == len(ALL)
SHORT = CI + [
    ALL.index(n)
    for n in (
        "cf_rank",
        "affinity_rank",
        "message_rank",
        "profile_messages",
        "history_contact_to_view",
        "trend_rank",
        "trend_score",
        "loc_history",
        "loc_message",
        "loc_recent",
        "own_priority_rank",
        "own_day_gap",
        "own_last_is_save",
        "own_position",
        "own_distinct_days",
        "recent_fav_rate",
        "recent_conversion_rate",
        "distinct_fav_rate",
        "distinct_contact_rate",
        "time_from_last_contact",
        "user_last_contact_hr",
        "user_repeat_rate",
        "user_anchor_dwell",
    )
]


def extended(cache, day, vocab, parts=None):
    it = batches(cache, day, vocab, parts)
    for qs, off, items, y, r, x, meta in it:
        k = int(meta.part.iloc[0])
        with np.load(cache / f"intent{day}" / f"{k}.npz") as f:
            assert np.array_equal(f["qids"], qs)
            offsets = f["offsets"]
            ids = f["items"]
            full = np.full((len(ids), len(ALL)), np.nan, dtype="float32")
            full[:, len(FEATURES) :] = f["X"]
        label = np.zeros(len(ids), dtype="int8")
        for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
            u, v = offsets[j : j + 2]
            assert np.array_equal(items[a:b], ids[u : u + b - a])
            full[u : u + b - a, : len(FEATURES)] = x[a:b]
            if b > a:
                full[u + b - a : v, len(FEATURES) - 2 : len(FEATURES)] = x[a, -2:]
            if day:
                label[u:v] = np.isin(ids[u:v], meta.truth.iloc[j])
        yield qs, offsets, ids, label, r, full, meta, np.diff(off)


def sample(cache, days, vocab, parts=None):
    xs = []
    ys = []
    groups = []
    importance = []
    latest = []
    rng = np.random.default_rng(2027)
    for day in days:
        last = set(
            pd.read_parquet(cache / f"latest{day}.parquet", columns=["request_id"]).request_id
        )
        use = set(
            pd.read_parquet(cache / f"queries{day}.parquet", columns=["request_id"]).request_id
        )
        for qs, off, items, y, r, x, meta, initial in extended(cache, day, vocab, parts):
            for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
                if qs[j] not in use or not y[a:b].any():
                    continue
                truth = y[a:b].astype(bool)
                keep = truth | (rng.random(b - a) < 0.105)
                xs.append(x[a:b][keep])
                ys.append(y[a:b][keep])
                groups.append(keep.sum())
                importance.append(1 / IDCG[min(10, int(r[j]))])
                latest.append(qs[j] in last)
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.array(groups),
        np.array(importance),
        np.array(latest),
    )


def fit(cache, days, vocab, folder, parts=None):
    folder.mkdir(exist_ok=True, parents=True)
    x, y, group, imp, last = sample(cache, days, vocab, parts)
    print(
        "Training",
        len(group),
        "queries",
        len(y),
        "pairs",
        int(y.sum()),
        "hits",
        int(last.sum()),
        "last views",
        flush=True,
    )
    params = dict(
        learning_rate=0.04,
        num_leaves=23,
        min_data_in_leaf=105,
        lambda_l2=6,
        feature_fraction=0.80,
        max_bin=100,
        num_threads=4,
        verbosity=-1,
        seed=2027,
        deterministic=True,
        force_col_wise=True,
    )
    models = []
    for kind in ["screen", "contact", "order"]:
        target = "lambdarank" if kind == "order" else "binary"
        par = dict(params, objective=target)
        if kind == "screen":
            matrix = x[:, SHORT]
            names = [ALL[i] for i in SHORT]
            weights = np.repeat(imp, group)
            rounds = 190
        elif kind == "contact":
            matrix = x
            names = ALL
            weights = np.repeat(imp * np.where(last, 1.3, 0.75), group)
            rounds = 240
            par.update(num_leaves=31, seed=807)
        else:
            matrix = x
            names = ALL
            found = np.add.reduceat(y, np.r_[0, np.cumsum(group)[:-1]])
            weights = np.repeat(imp * IDCG[np.minimum(10, found)] * np.where(last, 1.6, 0.6), group)
            rounds = 190
            par.update(num_leaves=23, seed=231, lambdarank_truncation_level=11, label_gain=[0, 1])
        source = lgb.Dataset(
            matrix,
            label=y,
            weight=weights,
            group=group if kind == "order" else None,
            feature_name=names,
            categorical_feature=["category", "region"],
        )
        m = lgb.train(par, source, num_boost_round=rounds)
        m.save_model(str(folder / f"{kind}.txt"))
        models.append(m)
        del source, matrix
    return models


def load(folder):
    return [
        lgb.Booster(model_file=str(folder / f"{name}.txt"))
        for name in ["screen", "contact", "order"]
    ]


def initial_top(ids, off, s):
    return [a + np.lexsort((ids[a:b], -s[a:b]))[:100] for a, b in zip(off[:-1], off[1:])]


def baseline_scores(x, ids, off, initial, previous):
    cheap, rank = previous
    where = np.concatenate([np.arange(a, a + n) for a, n in zip(off, initial)])
    raw = np.full(len(x), -np.inf)
    raw[where] = cheap.predict(x[where][:, CI], raw_score=True, num_threads=4)
    kept = initial_top(ids, off, raw)
    idx = np.concatenate([v[:n] for v, n in zip(kept, initial)])
    second = np.zeros(len(x))
    second[idx] = rank.predict(x[idx, : len(FEATURES)], num_threads=4)
    out = np.full(len(x), -4.0, dtype="float32")
    for v, n in zip(kept, initial):
        k = v[:n]
        if len(k):
            out[k] = 0.65 * standardized(second[k]) + 0.35 * standardized(raw[k])
    return out, kept


def predictions(cache, day, vocab, models, previous=None, parts=None):
    screen, contact, order = models
    for qs, off, ids, y, r, x, meta, initial in extended(cache, day, vocab, parts):
        raw = screen.predict(x[:, SHORT], raw_score=True, num_threads=4)
        kept = initial_top(ids, off, raw)
        chosen = np.concatenate(kept)
        p = np.zeros(len(ids))
        s = np.zeros(len(ids))
        if len(chosen):
            p[chosen] = contact.predict(x[chosen], raw_score=True, num_threads=4)
            s[chosen] = order.predict(x[chosen], num_threads=4)
        if previous:
            prior, old = baseline_scores(x, ids, off, initial, previous)
        for j, k in enumerate(kept):
            a, b = off[j : j + 2]
            base = np.zeros(2)
            if previous:
                u = old[j][: initial[j]]
                prior_top = u[np.lexsort((ids[u], -prior[u]))[:10]]
                base = [y[prior_top] @ DISCOUNT[: len(prior_top)], y[u].sum()]
            scores = (
                np.column_stack([standardized(z[k]) for z in [raw, p, s]])
                if len(k)
                else np.empty((0, 3))
            )
            yield qs[j], meta.user_id.iloc[j], ids[k], scores, y[k], r[j], base, y[a:b].sum(), b - a


def write(data, cache, vocab, models, weights, path):
    rows = {}
    for q, user, ids, scores, *_ in predictions(cache, 0, vocab, models):
        order = np.lexsort((ids, -(scores @ weights)))[:10]
        rows[q] = " ".join(map(str, ids[order]))
    df = pd.read_parquet(data / "requests.parquet", columns=["request_id"])
    df["item_ids"] = df.request_id.map(rows)
    assert len(rows) == len(df) and df.item_ids.notna().all()
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)
