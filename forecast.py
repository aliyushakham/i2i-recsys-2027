"""Simulate paired score changes for a buyer subsample of the observed size."""

import pandas as pd
import numpy as np
import json


def forecast(data, cache, known=0.18128):
    df = pd.read_parquet(cache / "v5_holdout.parquet")
    out = dict(known_v4=known, additive=known + float((df.new - df.base).mean()))
    if (data / "requests_extra.parquet").exists():

        def count_users(file):
            return pd.read_parquet(data / file, columns=["user_id"]).user_id.nunique()

        frac = count_users("requests.parquet") / count_users("requests_extra.parquet")
        rng = np.random.default_rng(128)
        trials = []
        for d in (-2, -1):
            mat = (
                df.loc[df.day == d]
                .groupby("user_id")
                .agg(base=("base", "sum"), delta=("new", "sum"), n=("base", "size"))
                .to_numpy()
            )
            for _ in range(150):
                active = rng.random((100, len(mat))) < frac
                pred = active @ mat
                trials.append(pred[:, :2] / pred[:, 2:3])
        z = np.concatenate(trials)
        sub = z[np.abs(z[:, 0] - known) <= 0.002]
        result = known + sub[:, 1] - sub[:, 0]
        out.update(
            fraction=float(frac),
            total=len(z),
            near=len(sub),
            median=float(np.median(result)),
            p10p90=np.quantile(result, [0.1, 0.9]).tolist(),
            above=float(np.mean(result > known)),
        )
    (cache / "forecast5.json").write_text(json.dumps(out, indent=2))
    return out
