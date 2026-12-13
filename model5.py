"""Estimate message probabilities and correct the historical log odds using directed paths."""

import json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from place import GEO
from routes import ROUTES
from rescore import COLUMNS
from rank import IDCG, DISCOUNT, standardized
from stack import initial, rows
from backtest import bootstrap

NAMES = COLUMNS + ROUTES + GEO
TAGS = ["direct", "correction"]


def enhanced(cache, d):
    for k, f in enumerate(rows(cache, d)):
        xs = [f["X"]]
        for prefix in ["routes", "areas"]:
            with np.load(cache / f"{prefix}{d}/{k}.npz") as z:
                assert np.array_equal(f["qids"], z["qids"]) and np.array_equal(
                    f["items"], z["items"]
                )
                xs.append(z["X"])
        yield f, np.column_stack(xs)


def sample(cache, days):
    rng = np.random.default_rng(855)
    X = []
    Y = []
    W = []
    G = []
    for d in days:
        for f, x in enhanced(cache, d):
            n = np.diff(f["offsets"])
            y = f["y"]
            # Keep all positives, the strongest negatives and a probability sample of the tail.
            strong = (x[:, 7] >= 1 / 16) | (
                x[:, NAMES.index("route_order_intent")] >= 0.2
            )
            prob = np.where(strong, 1.0, 0.092)
            keep = y | (rng.random(len(x)) < prob)
            X.append(x[keep])
            Y.append(y[keep])
            w = np.repeat(1 / IDCG[np.minimum(f["r"], 10)], n)
            W.append((np.where(y, 1.0, 1.0 / prob) * w)[keep].astype("float32"))
            G.append(np.diff(np.r_[0, np.cumsum(keep)][f["offsets"]]))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(W), np.concatenate(G)


def fit5(cache, days, folder):
    folder.mkdir(exist_ok=True, parents=True)
    x, y, w, g = sample(cache, days)
    print(time.ctime(), days, x.shape, int(y.sum()), flush=True)
    models = []
    for tag in TAGS:
        residual = tag == "correction"
        pars = dict(
            objective="binary",
            learning_rate=0.048,
            lambda_l2=10,
            min_data_in_leaf=90,
            num_leaves=13 if residual else 19,
            num_threads=4,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            max_bin=80,
            feature_fraction=0.71,
            seed=421 if residual else 780,
        )
        ds = lgb.Dataset(
            x,
            label=y,
            weight=w,
            feature_name=NAMES,
            categorical_feature=["category", "region"],
            init_score=initial(x) if residual else None,
        )
        m = lgb.train(pars, ds, num_boost_round=110 if residual else 180)
        m.save_model(str(folder / f"{tag}.txt"))
        models.append(m)
        del ds
        print(time.ctime(), tag, "ready", flush=True)
    return models


def load5(folder):
    return [lgb.Booster(model_file=str(folder / f"{tag}.txt")) for tag in TAGS]


V4 = [0.35, 0.65, 0.0, 0.0]
OLD_RETRIEVAL = [1.0, 0.0, 0.0, 0.0]
RANKING = [V4] + [
    [0.35 * (1 - w), 0.65 * (1 - w), w * m, w * (1 - m)]
    for w in [0.3, 0.55, 0.8, 1.0]
    for m in [0.35, 0.7, 1.0, 0.0]
]
RETRIEVAL = [
    OLD_RETRIEVAL,
    V4,
    [0.5, 0, 0.25, 0.25],
    [0.5, 0, 0, 0.5],
    [0.25, 0.25, 0.25, 0.25],
    [0.0, 0.0, 0.5, 0.5],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def scores(cache, day, old, models):
    for f, x in enhanced(cache, day):
        raw = f["X"]
        start = initial(x)
        vals = [
            old[0].predict(raw, num_threads=3, raw_score=True) + start,
            old[1].predict(raw, num_threads=3, raw_score=True),
            models[0].predict(x, num_threads=3, raw_score=True),
            models[1].predict(x, num_threads=3, raw_score=True) + start,
        ]
        for j, (a, b) in enumerate(zip(f["offsets"][:-1], f["offsets"][1:])):
            z = (
                np.column_stack([standardized(c[a:b]) for c in vals])
                if b > a
                else np.empty((0, 4))
            )
            yield f["qids"][j], f["user"][j], f["items"][a:b], f["y"][a:b], f["r"][j], z


def shortlist(ids, z, w):
    return np.lexsort((ids, -(z @ w)))[:100]


def order(ids, z, w, t):
    return t[np.lexsort((ids[t], -(z[t] @ w)))[:10]]


def quality(y, r, k):
    return (y[k] @ DISCOUNT[: len(k)]) / IDCG[min(10, r)]


def tune(data):
    sums = np.zeros(len(RETRIEVAL))
    for q, u, ids, y, r, z in data:
        for i, w in enumerate(RETRIEVAL):
            sums[i] += y[shortlist(ids, z, w)].sum() / r
    first = RETRIEVAL[int(np.argmax(sums))]
    nd = np.zeros(len(RANKING))
    for q, u, ids, y, r, z in data:
        t = shortlist(ids, z, first)
        for i, w in enumerate(RANKING):
            nd[i] += quality(y, r, order(ids, z, w, t))
    nd /= len(data)
    # Prefer retaining some of the previous model if estimates are nearly equal.
    selected = min(
        np.flatnonzero(nd >= nd.max() - 0.00012), key=lambda j: (-RANKING[j][0], -nd[j])
    )
    return dict(
        retrieval=first,
        weights=RANKING[selected],
        recalls=(sums / len(data)).tolist(),
        ndcg=nd.tolist(),
        queries=len(data),
    )


def compare_day(data, params):
    records = []
    for q, u, ids, y, r, z in data:
        before = shortlist(ids, z, OLD_RETRIEVAL)
        after = shortlist(ids, z, params["retrieval"])
        b = order(ids, z, V4, before)
        a = order(ids, z, params["weights"], after)
        records.append(
            [
                q,
                u,
                r,
                quality(y, r, b),
                quality(y, r, a),
                y[before].sum() / r,
                y[after].sum() / r,
                int(not np.array_equal(a, b)),
            ]
        )
    return pd.DataFrame(
        records,
        columns=[
            "request_id",
            "user_id",
            "relevant",
            "base",
            "new",
            "old_recall",
            "recall",
            "changed",
        ],
    )


def stats(df):
    return dict(
        bootstrap(df),
        recall100=float(df.recall.mean()),
        old_recall100=float(df.old_recall.mean()),
        changed=int(df.changed.sum()),
    )


def audit(cache, tuning_models, audit_models, old_tune, old_audit):
    data = list(scores(cache, -3, old_tune, tuning_models))
    params = tune(data)
    print("Locked", params, flush=True)
    rep = dict(
        params=params,
        tune=stats(compare_day(data, params)),
        days={},
        rank_grid=RANKING,
        retrieval_grid=RETRIEVAL,
    )
    hold = []
    del data
    for d in [-2, -1]:
        df = compare_day(scores(cache, d, old_audit, audit_models), params)
        assert df.request_id.is_unique and set(df.request_id) == set(
            pd.read_parquet(cache / f"queries{d}.parquet").request_id
        )
        df["day"] = d
        rep["days"][d] = stats(df)
        print(d, rep["days"][d], flush=True)
        hold.append(df)
    both = pd.concat(hold, ignore_index=True)
    rep["hold"] = stats(both)
    if (cache / "v4_holdout.parquet").exists():
        prev = pd.read_parquet(cache / "v4_holdout.parquet")
        z = both.merge(
            prev[["day", "request_id", "ndcg0", "rec0"]],
            on=["day", "request_id"],
            validate="one_to_one",
        )
        assert (
            len(z) == len(both)
            and np.allclose(z.base, z.ndcg0)
            and np.allclose(z.old_recall, z.rec0)
        )
    print("Validation", rep["hold"], flush=True)
    both.to_parquet(cache / "v5_holdout.parquet", index=False)
    (cache / "validation5.json").write_text(json.dumps(rep, indent=2))
    return rep


def write5(data, cache, old, models, params, path):
    ans = {}
    prior = {}
    for q, u, ids, y, r, z in scores(cache, 0, old, models):
        for result, first, w in (
            (ans, params["retrieval"], params["weights"]),
            (prior, OLD_RETRIEVAL, V4),
        ):
            selected = order(ids, z, w, shortlist(ids, z, first))
            result[q] = " ".join(map(str, ids[selected]))
    df = pd.read_parquet(data / "requests.parquet", columns=["request_id"])
    df["item_ids"] = df.request_id.map(ans)
    assert df.item_ids.notna().all() and len(df) == len(ans)
    df.to_csv(path, index=False)
    return prior
