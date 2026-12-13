"""Build additional sources of candidates and buyer features by catalogue partition."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from intent import Intent
from retrieval import DAY


def extend(args):
    cache, k, days = args
    if all((cache / f"intent{day}" / f"{k}.npz").exists() for day in days):
        return k
    cat = pq.ParquetFile(cache / "cat" / f"part={k}" / "data_0.parquet").read().to_pandas()
    ev = pq.ParquetFile(cache / "events" / f"part={k}" / "data_0.parquet").read().to_pandas()
    cg = cat.groupby(["microcat_id", "region_id"], sort=False).indices
    eg = ev.groupby(["microcat_id", "region_id"], sort=False).indices
    for day in days:
        base = cache / ("serving_neighbors" if day == 0 else f"neighbors_qr{day}") / f"{k}.npz"
        if not base.exists():
            continue
        out = cache / f"intent{day}"
        out.mkdir(exist_ok=True)
        dest = out / f"{k}.npz"
        if dest.exists():
            continue
        from rank import read_query_table

        with np.load(base) as z:
            qs = z["qids"]
            off = z["offsets"]
            ids = z["items"]
        qtab = read_query_table(cache, day).loc[qs]
        cut = day * DAY
        output = [None] * len(qs)
        features = [None] * len(qs)
        for group, positions in qtab.groupby(
            ["microcat_id", "region_id"], sort=False
        ).indices.items():
            c = cat.iloc[cg[group]].sort_values("item_id")
            item_ids = c.item_id.values
            h = ev.iloc[eg.get(group, np.array([], dtype=int))]
            h = h[h.t < cut].sort_values(["user_id", "t", "kind", "item_id"])
            index = Intent(
                h.user_id.values,
                np.searchsorted(item_ids, h.item_id).astype("int32"),
                h.t.values,
                h.kind.values,
                c.location_id.values,
                cut,
            )
            for j in positions:
                q = qtab.iloc[j]
                existing = np.searchsorted(item_ids, ids[off[j] : off[j + 1]])
                idx, feat = index.query(
                    q.user_id, np.searchsorted(item_ids, q.anchor_item_id), existing
                )
                output[j] = item_ids[idx]
                features[j] = feat
            index.local.cache_clear()
            index.personal.cache_clear()
            del index
        import os

        tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            X=np.concatenate(features),
            items=np.concatenate(output),
            offsets=np.r_[0, np.cumsum([len(x) for x in output])],
            qids=qs,
        )
        tmp.replace(dest)
    return k


def main(cache, days, jobs):
    sizes = {
        k: (cache / "events" / f"part={k}" / "data_0.parquet").stat().st_size for k in range(96)
    }
    parts = sorted(sizes, key=sizes.get, reverse=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(extend, [(cache, k, days) for k in parts])):
            if (i + 1) % 12 == 0:
                print("Intent", i + 1, flush=True)
