"""Generate query candidates in time-isolated snapshots, one catalogue partition at a time."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from factors import Factors
from retrieval import DAY, NAMES, Snapshot


def get_groups(frame):
    return frame.groupby(["microcat_id", "region_id"], sort=False).indices


def build_part(args):
    cache, part, days = args

    def output_for(day):
        return cache / ("serving_candidates" if day == 0 else f"ranking_qr{day}") / f"{part}.npz"

    if all(output_for(day).is_file() for day in days):
        return part
    cat = pq.ParquetFile(cache / "cat" / f"part={part}" / "data_0.parquet").read().to_pandas()
    ev = pq.ParquetFile(cache / "events" / f"part={part}" / "data_0.parquet").read().to_pandas()
    cg, eg = get_groups(cat), get_groups(ev)
    for day in days:
        out = cache / ("serving_candidates" if day == 0 else f"ranking_qr{day}")
        out.mkdir(exist_ok=True)
        dest = out / f"{part}.npz"
        if dest.exists():
            continue
        requests = pd.read_parquet(cache / f"queries{day}.parquet")
        requests = requests[requests.part == part].sort_values(
            ["microcat_id", "region_id", "request_id"]
        )
        cut = day * DAY
        features = []
        ids = []
        labels = []
        qs = []
        users = []
        rel = []
        offsets = [0]
        for group, query in requests.groupby(["microcat_id", "region_id"], sort=False):
            c = cat.iloc[cg[group]].sort_values("item_id")
            item_ids = c.item_id.values
            hist = ev.iloc[eg.get(group, np.array([], dtype=int))]
            hist = hist[hist.t < cut].sort_values(["user_id", "t", "kind", "item_id"])
            model = Snapshot(
                hist.user_id.values,
                np.searchsorted(item_ids, hist.item_id).astype("int32"),
                hist.t.values,
                hist.kind.values,
                c.location_id.values,
                cut,
            )
            from spectral import group_name

            index = cache / f"index{day}"
            if day == 0 and not index.is_dir():
                index = Path(__file__).resolve().parent / "models" / "index"
            params = index / group_name(group) if index.is_dir() else None
            factor = Factors(model.u, model.i, model.t, model.e, model.loc, cut, params)
            for q in query.itertuples():
                idx, x = model.query(
                    q.user_id, np.searchsorted(item_ids, q.anchor_item_id), q.anchor_t
                )
                idx, latent = factor.query(
                    q.user_id, np.searchsorted(item_ids, q.anchor_item_id), q.anchor_t, idx
                )
                if len(idx) > len(x):
                    x = np.vstack(
                        (x, np.full((len(idx) - len(x), len(NAMES)), np.nan, dtype="float32"))
                    )
                x = np.column_stack((x, latent))
                cand = item_ids[idx]
                features.append(x)
                ids.append(cand)
                labels.append(np.isin(cand, q.truth))
                rel.append(len(q.truth))
                qs.append(q.request_id)
                users.append(q.user_id)
                offsets.append(offsets[-1] + len(cand))
            model.neighbors.cache_clear()
            model.profiles.cache_clear()
            model.local_top.cache_clear()
            factor.own.cache_clear()
            del model, factor
            gc.collect(0)
        if qs:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                X=np.concatenate(features),
                items=np.concatenate(ids),
                y=np.concatenate(labels),
                offsets=np.array(offsets),
                qids=np.array(qs),
                users=np.array(users),
                rel=np.array(rel),
            )
            tmp.replace(dest)
    return part


def main(cache, days, jobs):
    parts = sorted(int(p.name.split("=")[1]) for p in (cache / "events").glob("part=*"))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, part in enumerate(pool.map(build_part, [(cache, k, days) for k in parts])):
            if (i + 1) % 8 == 0:
                print(f"Finished {i + 1}/{len(parts)} partitions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--days", type=int, nargs="+", default=[-7, -4, -2, -1, 0])
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    main(args.cache, args.days, args.jobs)
