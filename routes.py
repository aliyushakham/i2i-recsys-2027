"""Directed co-view paths that distinguish pre-contact, post-contact and repeats."""

import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from rank import read_query_table
from concurrent.futures import ProcessPoolExecutor
from retrieval import DAY

PATHS = (
    "near forward reverse adjacent quick slow direct via_message own_message own_saved "
    "to_save link_saves last_day last_four peak contact forward_contact fast_contact direct_contact "
    "own_to_contact co_message delayed_contact new_contact next_contact distinct mass distinct_msg "
    "largest largest_msg broad normal intent msg_rate after_rate next_rate views_day views_six "
    "views_hour views_short change peak_hours new_share msg_share anchor_diff anchor_pop_ratio "
    "hist_msg hist_save age_msg age_save since_msg number_msg number_save immediate"
).split()
RANKED = [0, 3, 7, 8, 15, 16, 19, 24, 29, 30, 31, 52]
ROUTES = (
    ["route_" + s for s in PATHS]
    + ["route_order_" + PATHS[j] for j in RANKED]
    + ["route_relative_" + PATHS[j] for j in RANKED]
)
ROOT = Path(__file__).resolve().parent


def compile_lib(cache):
    so = cache / "routes.so"
    src = ROOT / "routes.cpp"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)],
            check=True,
        )
    return so


def build_part(args):
    cache, k, days, so = args
    days = [
        d
        for d in days
        if not (cache / f"routes{d}/{k}.npz").exists()
        and (cache / f"scores{d}/{k}.npz").exists()
    ]
    if not days:
        return
    fun = ct.CDLL(str(so)).traces
    fun.argtypes = [
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
    ]
    fun.restype = ct.c_int
    fn = cache / f"world/part={k}/data_0.parquet"
    h = (
        pq.ParquetFile(fn)
        .read(columns=["user_id", "item_id", "microcat_id", "region_id", "t", "kind"])
        .to_pandas()
    )
    ev = np.ascontiguousarray(h.to_numpy(dtype=np.int32))
    del h
    frames = []
    queries = []
    start = 0
    for d in days:
        with np.load(cache / f"scores{d}/{k}.npz") as f:
            qs = f["qids"]
            ids = f["items"]
            off = f["offsets"]
        meta = read_query_table(cache, d).loc[qs]
        queries.append(
            np.column_stack(
                [
                    meta.user_id,
                    meta.anchor_item_id,
                    np.full(len(qs), d * DAY),
                    start + off[:-1],
                    start + off[1:],
                ]
            )
        )
        frames.append((d, qs, ids, off, start))
        start += len(ids)
    q = np.ascontiguousarray(np.concatenate(queries), dtype=np.int32)
    cand = np.ascontiguousarray(np.concatenate([g[2] for g in frames]), dtype=np.int32)
    x = np.zeros((len(cand), len(PATHS)), dtype=np.float32)
    assert q.shape[1] == 5 and ev.shape[1] == 6 and len(PATHS) == 53
    assert (
        np.all(q[:, 3] >= 0)
        and np.all(q[:, 3] <= q[:, 4])
        and np.all(q[:, 4] <= len(cand))
    )
    code = fun(
        len(ev),
        ev.ctypes.data,
        len(q),
        q.ctypes.data,
        cand.ctypes.data,
        x.ctypes.data,
        len(PATHS),
    )
    if code:
        raise ValueError((k, code))
    del ev
    for d, qs, ids, off, start in frames:
        mat = x[start : start + len(ids)]
        rel = np.empty((len(ids), len(RANKED) * 2), dtype=np.float32)
        for a, b in zip(off[:-1], off[1:]):
            if b <= a:
                continue
            val = mat[a:b, RANKED]
            order = np.argsort(-val, axis=0, kind="stable")
            seq = np.take_along_axis(val, order, axis=0)
            rank = np.maximum.accumulate(
                np.where(
                    np.vstack([np.ones((1, len(RANKED)), bool), seq[1:] != seq[:-1]]),
                    np.arange(1, b - a + 1)[:, None],
                    0,
                ),
                axis=0,
            )
            inv = np.empty_like(val)
            np.put_along_axis(inv, order, 1.0 / rank, axis=0)
            rel[a:b, : len(RANKED)] = np.where(val > 0, inv, 0)
            rel[a:b, len(RANKED) :] = val / np.maximum(1e-10, val.max(axis=0))
        dst = cache / f"routes{d}/{k}.npz"
        dst.parent.mkdir(exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, X=np.column_stack([mat, rel]), items=ids, qids=qs)
        tmp.replace(dst)


def build_routes(cache, days, jobs):
    so = compile_lib(cache)
    parts = sorted(
        [int(p.name.split("=")[1]) for p in (cache / "world").glob("part=*")],
        key=lambda p: -(cache / f"world/part={p}/data_0.parquet").stat().st_size,
    )
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, _ in enumerate(
            pool.map(build_part, [(cache, k, days, so) for k in parts])
        ):
            if (i + 1) % 8 == 0:
                print("routes", i + 1, flush=True)
