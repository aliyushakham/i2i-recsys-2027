"""Five consecutive 24-hour windows with frozen model fits. Tune first, then evaluate."""

import numpy as np
import pandas as pd
import json
from windows import TRAIN, TEST
from rank import IDCG, DISCOUNT, vocabulary
from upgrade import predictions

BASE = [0.1, 0.4, 0.5, 0.0, 0.0]
# Keep the original three-model proportions; vary the weight and objective of the new branch.
GRID = [BASE] + [
    [0.1 * (1 - a), 0.4 * (1 - a), 0.5 * (1 - a), a * b, a * (1 - b)]
    for a in [0.25, 0.5, 0.75, 1.0]
    for b in [1.0, 0.65, 0.35, 0.0]
]


def bootstrap(df, key="base"):
    delta = df["new"] - df[key]
    byuser = delta.groupby(df.user_id).agg(["sum", "size"])
    val = byuser["sum"].values
    count = byuser["size"].values
    rng = np.random.default_rng(2027)
    boot = []
    for i in range(50):
        ix = rng.integers(len(count), size=(40, len(count)))
        boot.extend(val[ix].sum(axis=1) / count[ix].sum(axis=1))
    return {
        "queries": len(df),
        "buyers": len(byuser),
        "baseline": float(df[key].mean()),
        "ndcg10": float(df.new.mean()),
        "delta": float(delta.mean()),
        "ci95_delta": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def measure(cache, d, v, models, extras, weights):
    rows = []
    for q, u, ids, scores, y, r, hits, visits in predictions(
        cache, d, v, models, extras
    ):
        assert r > 0
        row = [q, u, r, y.sum() / r, hits / r, visits]
        for w in weights:
            top = np.lexsort((ids, -(scores @ w)))[:10]
            row.append(y[top] @ DISCOUNT[: len(top)] / IDCG[min(10, r)])
        rows.append(row)
    result = pd.DataFrame(
        rows,
        columns=["request_id", "user_id", "relevant", "recall100", "pool", "visits"]
        + list(range(len(weights))),
    )
    assert result.request_id.is_unique
    assert set(result.request_id) == set(
        pd.read_parquet(cache / f"queries{d}.parquet").request_id
    )
    return result


def summarize(df):
    return dict(
        bootstrap(df),
        recall100=float(df.recall100.mean()),
        recall_pool=float(df.pool.mean()),
        labels=int(df.relevant.sum()),
    )


def replay(cache, data, models, extras, wait=None):
    v = vocabulary(data)
    tuning = []
    scores = {}
    for d in TEST[:2]:
        if wait:
            wait(d)
        df = measure(cache, d, v, models, extras, GRID)
        tuning.append(df[list(range(len(GRID)))].mean().values)
        print("Tuning", d, tuning[-1], flush=True)
        scores[d] = df
    avg = np.mean(tuning, axis=0)
    # Choose the least departure from the baseline within 0.00015 of the best mean.
    stable = np.flatnonzero(avg >= avg.max() - 0.00015)
    best = int(max(stable, key=lambda i: (GRID[i][0], avg[i])))
    w = GRID[best]
    print("Locked weights", best, w, flush=True)
    (cache / "selected.json").write_text(json.dumps(w))
    summary = {
        "train": TRAIN,
        "tune": TEST[:2],
        "test": TEST[2:],
        "grid": GRID,
        "tune_scores": np.asarray(tuning).tolist(),
        "weights": w,
        "days": {},
    }
    frames = []
    for d in TEST:
        if d in scores:
            df = scores[d]
            df["new"] = df[best]
        else:
            if wait:
                wait(d)
            df = measure(cache, d, v, models, extras, [BASE, w])
            df["new"] = df[1]
        df["base"] = df[0]
        df["day"] = d
        df = df[[c for c in df.columns if isinstance(c, str)]]
        df.to_parquet(cache / f"results{d}.parquet", index=False)
        summary["days"][d] = summarize(df)
        print("Day", d, summary["days"][d], flush=True)
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)
    held = all_rows[all_rows.day.isin(TEST[2:])]
    summary["independent"] = summarize(held)
    summary["all"] = summarize(all_rows)
    summary["visits"] = {
        k: summarize(g)
        for k, g in held.groupby(
            pd.cut(
                held.visits,
                [0, 50, 200, 600, np.inf],
                labels=["1-50", "51-200", "201-600", "601+"],
            ),
            observed=True,
        )
    }
    print("Held out", summary["independent"], flush=True)
    (cache / "validation.json").write_text(json.dumps(summary, indent=2))
    return summary


def calibrate(cache):
    pairs = []
    report = {}
    for d in [-2, -1]:
        a = pd.read_parquet(cache / f"results{d}.parquet")
        b = pd.read_parquet(cache / f"original{d}.parquet")
        matches = a.merge(b, on=["request_id", "relevant"], validate="one_to_one")
        assert len(matches) == len(b)
        pairs.append(matches)
        report[d] = bootstrap(matches, "original")
    combined = pd.concat(pairs, ignore_index=True)
    report["combined"] = bootstrap(combined, "original")
    report["previous_test"] = 0.16086
    report["additive"] = 0.16086 + report["combined"]["delta"]
    report["multiplicative"] = 0.16086 * combined.new.mean() / combined.original.mean()
    report["activity"] = {
        k: bootstrap(g, "original")
        for k, g in combined.groupby(
            pd.cut(
                combined.visits,
                [0, 50, 200, 600, np.inf],
                labels=["1-50", "51-200", "201-600", "601+"],
            ),
            observed=True,
        )
    }
    (cache / "calibration.json").write_text(json.dumps(report, indent=2))
    return report


def simulate(cache, data):
    """What if the public evaluation were a uniform buyer subset of this size?"""
    sample = pd.read_parquet(data / "requests.parquet", columns=["user_id"]).user_id
    all_users = pd.read_parquet(
        data / "requests_extra.parquet", columns=["user_id"]
    ).user_id
    share = sample.nunique() / all_users.nunique()
    report = {
        "buyers": int(sample.nunique()),
        "extra_buyers": int(all_users.nunique()),
        "sample_fraction": share,
        "mean_queries_per_buyer": len(sample) / sample.nunique(),
        "extra_mean_queries_per_buyer": len(all_users) / all_users.nunique(),
    }
    rng = np.random.default_rng(2027)
    values = []
    for day in [-2, -1]:
        a = pd.read_parquet(cache / f"results{day}.parquet")
        b = pd.read_parquet(cache / f"original{day}.parquet")
        df = a.merge(b, on=["request_id", "relevant"], validate="one_to_one")
        counts = df.groupby("user_id").agg(
            original=("original", "sum"), new=("new", "sum"), n=("new", "size")
        )
        # Draw from buyers with positives, with independent inclusion at the observed fraction.
        x = counts.to_numpy()
        batch = []
        for _ in range(100):
            mask = rng.random((100, len(x))) < share
            z = mask @ x
            batch.append(z[:, :2] / z[:, 2:3])
        z = np.vstack(batch)
        values.append(z)
        report[day] = {
            "matched": len(df),
            "estimated_positive_queries": float(len(a) * share),
            "correlation": float(np.corrcoef(z.T)[0, 1]),
        }
    z = np.vstack(values)
    match = np.abs(z[:, 0] - 0.16086) <= 0.002
    near = z[match]
    adjusted = 0.16086 + near[:, 1] - near[:, 0]
    report["scenario"] = {
        "simulations": len(z),
        "retained": int(match.sum()),
        "mean": float(adjusted.mean()),
        "median": float(np.median(adjusted)),
        "p10_p90": np.quantile(adjusted, [0.1, 0.9]).tolist(),
        "p025_p975": np.quantile(adjusted, [0.025, 0.975]).tolist(),
        "fraction_beating_old": float((adjusted > 0.16086).mean()),
    }
    (cache / "scenario.json").write_text(json.dumps(report, indent=2))
    return report


def restore_reference(cache, models):
    """Align the archived per-request NDCG of the original model without using it for training."""
    import hashlib

    for day in [-2, -1]:
        q = pd.read_parquet(cache / f"queries{day}.parquet").sort_values("request_id")
        with np.load(models / f"reference{day}.npz") as f:
            if hashlib.sha256("\n".join(q.request_id).encode()).hexdigest() != str(
                f["checksum"]
            ):
                return False
            q["original"] = f["score"]
        q["relevant"] = q.truth.str.len()
        q.dropna(subset=["original"])[
            ["request_id", "relevant", "original"]
        ].to_parquet(cache / f"original{day}.parquet", index=False)
    return True
