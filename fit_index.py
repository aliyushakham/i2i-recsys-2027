"""Fit compact per-market projection parameters for the serving snapshot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from spectral import fit, group_name, matrix


def part(args):
    cache, k, dest, day = args
    cut = day * 86400
    qs = pd.read_parquet(cache / f"queries{day}.parquet")
    qs = qs[qs.part == k]
    cat = pq.ParquetFile(cache / "cat" / f"part={k}" / "data_0.parquet").read().to_pandas()
    ev = pq.ParquetFile(cache / "events" / f"part={k}" / "data_0.parquet").read().to_pandas()
    cg = cat.groupby(["microcat_id", "region_id"]).indices
    eg = ev.groupby(["microcat_id", "region_id"]).indices
    for group in qs.groupby(["microcat_id", "region_id"]).groups:
        path = dest / group_name(group)
        if path.exists():
            continue
        ids = np.sort(cat.item_id.values[cg[group]])
        h = ev.iloc[eg.get(group, np.array([], dtype=int))]
        h = h[h.t < cut]
        a, active, deg = matrix(
            h.user_id.values,
            np.searchsorted(ids, h.item_id).astype("int32"),
            h.t.values,
            h.kind.values,
            len(ids),
            cut,
        )
        np.savez_compressed(path, **fit(a))
    return k


def main(cache, dest, jobs, day=0):
    dest.mkdir(parents=True, exist_ok=True)
    parts = sorted(int(p.name.split("=")[1]) for p in (cache / "events").glob("part=*"))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(part, [(cache, k, dest, day) for k in parts])):
            if (i + 1) % 24 == 0:
                print("Projection partitions", i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    main(a.cache, a.dest, a.jobs)
