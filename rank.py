"""Align graph, latent and buyer features for training and serving."""

import numpy as np
import pandas as pd
from buyer_knn import KNN
from factors import EXTRA
from retrieval import NAMES

FEATURES = NAMES + EXTRA + KNN + ["category", "region"]
CHEAP = [
    "retrieval",
    "rank_retrieval",
    "anchor_near",
    "profile_near",
    "profile_contact",
    "two_hop_near",
    "two_hop_contact",
    "latent_anchor",
    "latent_profile",
    "latent_recent",
    "latent_contact",
    "latent_retrieval",
    "latent_rank",
    "personal_dwell_sum",
    "own_frequency",
    "own_fav_count",
    "own_age_hours",
    "own_recent_rank",
    "loc_match",
    "item_contact_prior",
    "item_recent_traffic",
    "item_recent_contacts",
    "activity_hours",
    "buyer_vote_rank",
    "buyer_contact_rank",
    "buyer_support",
    "buyer_contact",
    "buyer_peak",
    "market_ctr",
    "knn_item_recent",
    "knn_same_location",
    "category",
    "region",
]
CI = [FEATURES.index(n) for n in CHEAP]
DISCOUNT = 1 / np.log2(2 + np.arange(10))
IDCG = np.r_[0, np.cumsum(DISCOUNT)]


def read_query_table(cache, day):
    return pd.read_parquet(cache / f"queries{day}.parquet").set_index("request_id")


def vocabulary(data):
    import pyarrow.parquet as pq

    cat = pq.ParquetFile(data / "catalog.parquet")
    return [
        np.unique(cat.read(columns=[name]).column(0).to_numpy())
        for name in ["microcat_id", "region_id"]
    ]


def batches(cache, day, vocab, parts=None):
    query = read_query_table(cache, day)
    root = cache / ("serving_candidates" if day == 0 else f"ranking_qr{day}")
    paths = sorted((p for p in root.glob("*.npz") if p.stem.isdigit()), key=lambda f: int(f.stem))
    for f in paths:
        if parts is not None and int(f.stem) not in parts:
            continue
        with np.load(f) as z:
            qs = z["qids"]
            off = z["offsets"]
            meta = query.loc[qs]
            context = np.column_stack(
                [
                    np.searchsorted(vocab[i], meta[n].values)
                    for i, n in enumerate(["microcat_id", "region_id"])
                ]
            )
            previous = z["X"]
            with np.load(
                cache / ("serving_neighbors" if day == 0 else f"neighbors_qr{day}") / f.name
            ) as extra:
                assert np.array_equal(extra["qids"], qs)
                new_off = extra["offsets"]
                ids = extra["items"]
                lengths = np.diff(new_off)
                x = np.full((len(ids), len(FEATURES)), np.nan, dtype="float32")
                y = np.zeros(len(ids), dtype=bool)
                for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
                    start, stop = new_off[j : j + 2]
                    x[start : start + b - a, : previous.shape[1]] = previous[a:b]
                    y[start:stop] = np.isin(ids[start:stop], meta.truth.iloc[j])
                x[:, previous.shape[1] : -2] = extra["X"]
                x[:, -2:] = np.repeat(context, lengths, axis=0)
            yield qs, new_off, ids, y, z["rel"], x, meta


def standardized(x):
    best = np.sort(x)[-30:]
    return (x - best.mean()) / max(best.std(), 0.05)
