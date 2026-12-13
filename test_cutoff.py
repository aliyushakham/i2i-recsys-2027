"""Check candidate eligibility and feature invariance to events at or after the cutoff."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from add_intent import extend
from build import build_part
from buyer_knn import process
from fit_index import part as fit_part
from prepare import prepare
from queries import make_queries
from rank import vocabulary
from context import prepare_global, Context, side
from upgrade import enrich, NAMES
from bridge import make_bridge
from alllog import partition


def run(path, change):
    data = path / "raw"
    cache = path / "cache"
    data.mkdir(parents=True, exist_ok=True)
    ids = np.arange(1, 21, dtype="int32")
    cat = pd.DataFrame(
        dict(
            item_id=ids,
            location_id=ids % 3,
            microcat_id=np.where(ids == 19, 2, 1).astype("int32"),
            region_id=np.where(ids == 20, 2, 1).astype("int32"),
        )
    )
    cat.to_parquet(data / "catalog.parquet", index=False)
    req = pd.DataFrame(
        [("q", 10, 1, -50000000)],
        columns=["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"],
    )
    req.to_parquet(data / "requests.parquet", index=False)
    events = [
        (10, 1, -50, "view"),
        (10, 2, -40, "view"),
        (10, 3, -30, "first_text_message"),
        (11, 1, -9, "view"),
        (11, 4, -8, "first_text_message"),
        (12, 2, -20, "view"),
        (12, 4, -18, "favorite"),
        (10, 21, -48, "view"),
        (11, 21, -32, "view"),
    ]
    if change:
        events.extend(
            [
                (10, 4, 0, "first_text_message"),
                (11, 16, 1, "favorite"),
                (10, 17, 100, "view"),
            ]
        )
    h = pd.DataFrame(
        events, columns=["user_id", "item_id", "event_time_offset_us", "event_type"]
    )
    h.event_time_offset_us *= 1000000
    h.merge(
        pd.concat([cat, pd.DataFrame([[21, 1, 1, 1]], columns=cat.columns)])
    ).to_parquet(data / "history.parquet", index=False)
    prepare(data, cache)
    make_queries(data, cache, [])
    part = int(pd.read_parquet(cache / "queries0.parquet").part.iloc[0])
    dest = cache / "index0"
    dest.mkdir(exist_ok=True)
    fit_part((cache, part, dest, 0))
    build_part((cache, part, [0]))
    process((cache, part, [0]))
    extend((cache, part, [0]))
    prepare_global(data, cache, [0])
    side(cache, 0, part, Context(cache, 0))
    q, off, items, y, r, x, meta = next(enrich(cache, 0, vocabulary(data)))
    assert len(set(NAMES)) == len(NAMES) == x.shape[1]
    assert not {1, 3, 19, 20} & set(items)
    assert 2 in items
    db = duckdb.connect()
    future = db.sql(f"""select item_id from '{data}/history.parquet' where user_id=10
               and event_type='first_text_message' and event_time_offset_us>=0 and event_time_offset_us<86400000000""").fetchall()
    partition(data, cache)
    make_bridge(cache, 0, part)
    with np.load(cache / f"walk0/{part}.npz") as out:
        assert not {1, 3, 19, 20, 21} & set(out["items"])
        assert np.array_equal(items, out["items"][: len(items)])
        x = np.column_stack([x, out["X"][: len(items)]])
    from routes import compile_lib, build_part as trace_part
    from place import prepare_locations, geography

    (cache / "scores0").mkdir()
    np.savez(cache / f"scores0/{part}.npz", qids=q, items=items, offsets=off)
    prepare_locations(data, cache)
    geography(cache, 0, pd.read_parquet(cache / "areas.parquet"), [part])
    trace_part((cache, part, [0], compile_lib(cache)))
    for prefix in ["routes", "areas"]:
        with np.load(cache / f"{prefix}0/{part}.npz") as out:
            assert np.array_equal(items, out["items"])
            assert np.isfinite(out["X"]).all()
            x = np.column_stack([x, out["X"]])
    return items, x, future


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        a, x, old = run(Path(tmp) / "control", False)
        b, y, new = run(Path(tmp) / "changed_future", True)
        assert np.array_equal(a, b) and np.array_equal(x, y, equal_nan=True)
        assert old == [] and new == [(4,)]
        print(
            "Passed cutoff, message exclusion, market, anchor and repeat-view checks."
        )
