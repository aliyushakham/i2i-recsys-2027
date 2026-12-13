"""Retrieve historical contacts and views from similar buyers within each market."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from retrieval import DAY, top, top_positive
from scipy.sparse import csr_matrix

KNN = (
    "buyer_support buyer_contact buyer_view buyer_peak buyer_multimatch buyer_vote_rank "
    "buyer_contact_rank buyer_neighbor_similarity buyer_neighbor_count market_ctr "
    "knn_item_views knn_item_messages knn_item_favs knn_item_recent knn_same_location"
).split()


class BuyerIndex:
    def __init__(self, h, item_ids, locations, cut):
        self.items = item_ids
        self.loc = locations
        n = len(item_ids)
        u, rows = np.unique(h.user_id.values, return_inverse=True)
        self.users = u
        i = np.searchsorted(item_ids, h.item_id.values)
        e = h.kind.values
        val = np.exp((h.t.values - cut) / (12 * DAY))

        def sparse(mask, weights):
            return csr_matrix(
                (weights[mask].astype("float32"), (rows[mask], i[mask])), shape=(len(u), n)
            )

        all_events = np.ones(len(e), dtype=bool)
        self.views = sparse(all_events, val * (1 + 0.7 * (e == 1) + 1.2 * (e == 2)))
        self.views.data = np.log1p(self.views.data)
        self.messages = sparse(e == 2, val)
        self.messages.data = np.minimum(1, self.messages.data)
        count = np.bincount(self.views.indices, minlength=n)
        # Inverse-frequency weighting rewards more distinctive common listings.
        idf = np.log1p(len(u) / (3 + count)) ** 0.65
        z = self.views.multiply(idf).tocsr()
        norm = np.sqrt(np.asarray(z.multiply(z).sum(axis=1)).ravel() + 3)
        self.search = z.multiply(1 / norm[:, None]).tocsr().astype("float32")
        self.inverted = self.search.T.tocsr()
        self.v = np.bincount(i[e == 0], minlength=n)
        self.m = np.bincount(i[e == 2], minlength=n)
        self.f = np.bincount(i[e == 1], minlength=n)
        self.recent = np.bincount(i, weights=val**6, minlength=n)
        self.market_ctr = float((1 + self.m.sum()) / (30 + self.v.sum()))
        self.profile = lru_cache(40)(self._profile)

    def _profile(self, user):
        j = np.searchsorted(self.users, user)
        n = len(self.items)
        values = np.zeros((5, n), dtype="float32")
        if j == len(self.users) or self.users[j] != user:
            return values, 0.0, 0, np.empty(0, dtype=int)
        row = self.search[j]
        blocked = self.messages[j].indices
        match = (row @ self.inverted).tocsr()
        ids = match.indices
        s = match.data
        valid = ids != j
        ids = ids[valid]
        s = s[valid]
        select = top(s, 180)
        ids = ids[select]
        s = s[select]
        if not len(ids):
            return values, 0.0, 0, blocked
        nb = self.views[ids].tocoo()
        nm = self.messages[ids].tocoo()
        ov = (self.views[ids][:, row.indices] != 0).sum(axis=1).A.ravel()
        w = s**2 * np.minimum(1, (0.5 + ov) / 3)
        values[0] = np.bincount(nb.col, weights=w[nb.row], minlength=n)
        values[1] = np.bincount(nm.col, weights=w[nm.row] * nm.data, minlength=n)
        values[2] = np.bincount(nb.col, weights=w[nb.row] * nb.data, minlength=n)
        np.maximum.at(values[3], nb.col, s[nb.row] * nb.data)
        values[4] = np.bincount(nb.col, weights=w[nb.row] * (ov[nb.row] >= 2), minlength=n)
        return values, float(s[0]), len(s), blocked

    def features(self, user, anchor, previous):
        v, best, degree, blocked = self.profile(user)
        mix = (v[2] + 2 * v[1] + 0.5 * v[4]) / (4 + self.v) ** 0.16
        extra = np.unique(np.r_[top_positive(mix, 55), top_positive(v[1], 35)])
        extra = np.setdiff1d(extra, np.r_[previous, blocked, anchor])
        items = np.r_[previous, extra]
        a = mix[items]
        b = v[1, items]

        def rank(x):
            return np.where(x > 0, 1 / (1 + np.searchsorted(np.sort(-x), -x)), 0)

        cols = [
            *v[:, items],
            rank(a),
            rank(b),
            np.full(len(a), best),
            np.full(len(a), degree),
            np.full(len(a), self.market_ctr),
            np.log1p(self.v[items]),
            np.log1p(self.m[items]),
            np.log1p(self.f[items]),
            np.log1p(self.recent[items]),
            self.loc[items] == self.loc[anchor],
        ]
        return items, np.column_stack(cols).astype("float32")


def process(args):
    cache, k, days = args

    def output_for(day):
        return cache / ("serving_neighbors" if day == 0 else f"neighbors_qr{day}") / f"{k}.npz"

    if all(output_for(day).is_file() for day in days):
        return k
    cat = pq.ParquetFile(cache / "cat" / f"part={k}" / "data_0.parquet").read().to_pandas()
    ev = pq.ParquetFile(cache / "events" / f"part={k}" / "data_0.parquet").read().to_pandas()
    cg = cat.groupby(["microcat_id", "region_id"], sort=False).indices
    eg = ev.groupby(["microcat_id", "region_id"], sort=False).indices
    for day in days:
        base = cache / ("serving_candidates" if day == 0 else f"ranking_qr{day}") / f"{k}.npz"
        out = cache / ("serving_neighbors" if day == 0 else f"neighbors_qr{day}")
        out.mkdir(exist_ok=True)
        dest = out / f"{k}.npz"
        if dest.exists() or not base.exists():
            continue
        qtab = pd.read_parquet(cache / f"queries{day}.parquet").set_index("request_id")
        with np.load(base) as z:
            qs = z["qids"]
            off = z["offsets"]
            ids = z["items"]
        qtab = qtab.loc[qs]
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
            index = BuyerIndex(h, item_ids, c.location_id.values, cut)
            for j in positions:
                q = qtab.iloc[j]
                existing = np.searchsorted(item_ids, ids[off[j] : off[j + 1]])
                idx, feat = index.features(
                    q.user_id, np.searchsorted(item_ids, q.anchor_item_id), existing
                )
                output[j] = item_ids[idx]
                features[j] = feat
            index.profile.cache_clear()
        tmp = dest.with_suffix(".tmp.npz")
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
    parts = sorted(int(p.name.split("=")[1]) for p in (cache / "events").glob("part=*"))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(process, [(cache, k, days) for k in parts])):
            if (i + 1) % 16 == 0:
                print("Buyer retrieval partitions", i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--days", type=int, nargs="+", default=[-7, -4, -2, -1, 0])
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    main(a.cache, a.days, a.jobs)
