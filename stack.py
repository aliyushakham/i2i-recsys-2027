"""Chronological stacking on out-of-time first-stage predictions."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from rank import IDCG, DISCOUNT, standardized
from rescore import COLUMNS
import time, json


def rows(cache, d, parts=None):
    if parts is None:
        parts = range(96)
    for k in sorted(parts):
        with np.load(cache / f"scores{d}/{k}.npz") as f:
            yield {key: f[key] for key in f.files}


def initial(x):
    return np.nan_to_num(x[:, 3], nan=-5.4) - np.log(12.0)


def sample(cache, days, parts=None):
    rng = np.random.default_rng(413)
    xs = []
    ys = []
    ww = []
    g = []
    for d in days:
        for f in rows(cache, d, parts):
            x = f["X"]
            for r, a, b in zip(f["r"], f["offsets"][:-1], f["offsets"][1:]):
                y = f["y"][a:b]
                if not len(y):
                    continue
                likely = (x[a:b, 7] >= 0.065) | (
                    x[a:b, COLUMNS.index("walk_rank")] >= 0.1
                )
                prob = np.where(likely, 1.0, 0.165)
                keep = y | (rng.random(b - a) < prob)
                if not keep.any():
                    continue
                xs.append(x[a:b][keep])
                ys.append(y[keep])
                ww.append(np.where(y[keep], 1.0, 1.0 / prob[keep]) / IDCG[min(10, r)])
                g.append(keep.sum())
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(ww).astype("float32"),
        np.asarray(g),
    )


def train(cache, days, folder, parts=None):
    x, y, w, g = sample(cache, days, parts)
    folder.mkdir(exist_ok=True, parents=True)
    print(time.ctime(), "fit", days, x.shape, int(y.sum()), flush=True)
    out = []
    for tag in ["adjust", "binary"]:
        residual = tag == "adjust"
        ds = lgb.Dataset(
            x,
            label=y,
            weight=w,
            feature_name=COLUMNS,
            categorical_feature=["category", "region"],
            init_score=initial(x) if residual else None,
        )
        opts = dict(
            objective="binary",
            feature_fraction=0.83,
            learning_rate=0.044,
            verbosity=-1,
            num_leaves=9 if residual else 15,
            lambda_l2=12.0,
            min_data_in_leaf=125,
            max_bin=80,
            num_threads=4,
            deterministic=True,
            force_col_wise=True,
            seed=300 if residual else 109,
        )
        model = lgb.train(opts, ds, num_boost_round=110 if residual else 170)
        model.save_model(str(folder / f"{tag}.txt"))
        out.append(model)
    return out


def load_stack(folder):
    return [
        lgb.Booster(model_file=str(folder / f"{tag}.txt"))
        for tag in ["adjust", "binary"]
    ]


GRID = [
    [1.0, 0.0, 0.0],
    [0.6, 0.4, 0.0],
    [0.35, 0.65, 0.0],
    [0, 1.0, 0.0],
    [0.50, 0.25, 0.25],
    [0.25, 0.5, 0.25],
    [0, 0.6, 0.4],
    [0.5, 0, 0.5],
    [0.25, 0.25, 0.5],
    [0, 0.35, 0.65],
    [0.0, 0.0, 1.0],
]


def predict(f, models):
    x = f["X"]
    adjusted = models[0].predict(x, num_threads=3, raw_score=True) + initial(x)
    binary = models[1].predict(x, num_threads=3, raw_score=True)
    for q, u, a, b, r, n, m, found in zip(
        f["qids"],
        f["user"],
        f["offsets"][:-1],
        f["offsets"][1:],
        f["r"],
        f["n0"],
        f["n1"],
        f["found"],
    ):
        ids = f["items"][a:b]
        y = f["y"][a:b]
        if len(y):
            v = x[a:b, 4].copy()
            v[m:] = np.nanmin(v[:m]) - 1 if m else -5
            z = np.column_stack(
                [standardized(c) for c in [v, adjusted[a:b], binary[a:b]]]
            )
        else:
            z = np.empty((0, 3))
        yield q, u, ids, y, r, n, m, found, z


def selection(ids, z, weight, first=None):
    if first is None:
        subset = np.lexsort((ids, -(z @ weight)))[:100]
        return subset, subset[:10]
    subset = np.lexsort((ids, -(z @ first)))[:100]
    return subset, subset[np.lexsort((ids[subset], -(z[subset] @ weight)))[:10]]


def eval_day(cache, d, models, grid, parts=None, first=None):
    values = []
    for f in rows(cache, d, parts):
        for q, u, ids, y, r, n, m, found, z in predict(f, models):
            orig = np.lexsort((ids[:n], -z[:n, 0]))[:10]
            ideal = IDCG[min(r, 10)]
            row = [
                q,
                u,
                r,
                found / r,
                y[:n].sum() / r,
                y[orig] @ DISCOUNT[: len(orig)] / ideal,
                IDCG[min(int(y[:n].sum()), 10)] / ideal,
            ]
            for w in grid:
                choice, top = selection(ids, z, w, first)
                row.extend(
                    [
                        y[top] @ DISCOUNT[: len(top)] / ideal,
                        y[choice].sum() / r,
                        IDCG[min(int(y[choice].sum()), 10)] / ideal,
                        int((top >= m).sum()),
                        int((top >= n).sum()),
                    ]
                )
            values.append(row)
    df = pd.DataFrame(
        values,
        columns=[
            "request_id",
            "user_id",
            "relevant",
            "expanded_pool",
            "old_recall",
            "v3",
            "old_ceiling",
        ]
        + [
            key + str(j)
            for j in range(len(grid))
            for key in ["ndcg", "rec", "ceiling", "new_walk", "beyond"]
        ],
    )
    if (cache / f"results{d}.parquet").exists():
        prev = pd.read_parquet(cache / f"results{d}.parquet")
        comp = df.merge(
            prev[["request_id", "new", "pool"]], on="request_id", validate="one_to_one"
        )
        assert len(comp)==len(df) and np.array_equal(comp.request_id,df.request_id)
        df["archived"]=comp.new.to_numpy()
        print("Archived comparison",d,len(df),int((~np.isclose(comp.new,comp.v3)).sum()),comp.v3.mean()-comp.new.mean())
        df["old_pool"] = comp.pool.to_numpy()
    if parts is None:
        assert set(df.request_id) == set(
            pd.read_parquet(cache / f"queries{d}.parquet").request_id
        )
    return df


def choose(cache, models, parts=None):
    df = eval_day(cache, -3, models, GRID, parts)
    metrics = [(df[f"ndcg{j}"].mean(), df[f"rec{j}"].mean()) for j in range(len(GRID))]
    first = max(range(len(GRID)), key=lambda j: metrics[j][1])
    reranked = eval_day(cache, -3, models, GRID, parts, GRID[first])
    metrics = [(reranked[f"ndcg{j}"].mean(), metrics[j][1]) for j in range(len(GRID))]
    peak = max(p[0] for p in metrics)
    idx = max(
        [j for j, p in enumerate(metrics) if p[0] >= peak - 0.00012],
        key=lambda j: (metrics[j][1], GRID[j][0]),
    )
    print("tuning", len(df), df.v3.mean(), metrics, idx, flush=True)
    return GRID[idx], GRID[first], metrics


def summarize(df):
    from backtest import bootstrap

    report = bootstrap(df.rename(columns={"ndcg0": "new", "v3": "base"}))
    report.update(
        {
            n: float(df[n].mean())
            for n in (
                "old_recall",
                "rec0",
                "old_ceiling",
                "ceiling0",
                "expanded_pool",
                "new_walk0",
                "beyond0",
            )
        }
    )
    if "old_pool" in df:
        report["old_pool"] = float(df.old_pool.mean())
        report["changed_replay"]=int((~np.isclose(df.archived,df.v3)).sum())
        report["vs_archive"]=bootstrap(df.rename(columns={"ndcg0":"new","archived":"base"}))
    return report


def evaluate(cache, parts=None):
    dest = cache / "stack_models"
    m = train(cache, [-5, -4], dest / "tune", parts)
    w, first, metrics = choose(cache, m, parts)
    print("Locked", w, first, time.ctime(), flush=True)
    m = train(cache, [-5, -4, -3], dest / "audit", parts)
    report = dict(weights=w, retrieval=first, grid=GRID, tuning=metrics, days={})
    pairs = []
    for d in [-2, -1]:
        df = eval_day(cache, d, m, [w], parts, first)
        df["day"] = d
        report["days"][d] = summarize(df)
        print(d, report["days"][d], flush=True)
        pairs.append(df)
    both = pd.concat(pairs, ignore_index=True)
    report["test"] = summarize(both)
    print("HOLDOUT", report["test"], flush=True)
    if parts is None:
        both.to_parquet(cache / "v4_holdout.parquet", index=False)
        (cache / "validation4.json").write_text(json.dumps(report, indent=2))
    return report


def write(data, cache, models, weights, out, first):
    predictions = {}
    for f in rows(cache, 0):
        for q, u, ids, y, r, n, m, found, z in predict(f, models):
            _, top = selection(ids, z, weights, first)
            predictions[q] = " ".join(map(str, ids[top]))
    queries = pd.read_parquet(data / "requests.parquet", columns=["request_id"])
    queries["item_ids"] = queries.request_id.map(predictions)
    assert len(queries) == len(predictions) and queries.item_ids.notna().all()
    queries.to_csv(out, index=False, encoding="utf-8")
