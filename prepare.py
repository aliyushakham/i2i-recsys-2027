"""Partition the catalogue and its timestamped event streams for bounded group-wise replay."""

import argparse
from pathlib import Path

import duckdb


def prepare(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET threads=4")
    db.execute("SET memory_limit='3GB'")
    db.execute("SET preserve_insertion_order=false")
    db.execute("SET temp_directory=?", [str(cache / "spill")])
    cat = db.read_parquet(str(data / "catalog.parquet"))
    db.register("catalogue", cat)
    hist = db.read_parquet(str(data / "history.parquet"))
    db.register("events", hist)
    for name, query in [
        ("cat", "select item_id, location_id, microcat_id, region_id from catalogue"),
        (
            "events",
            """select e.user_id, e.item_id, c.microcat_id, c.region_id,
            cast(e.event_time_offset_us // 1000000 as integer) as t,
            cast(case e.event_type when 'view' then 0 when 'favorite' then 1
                 when 'first_text_message' then 2 end as utinyint) as kind
            from events e join catalogue c using (item_id)""",
        ),
    ]:
        dest = cache / name
        if not (cache / (name + ".done")).exists():
            path = str(dest).replace("'", "''")
            db.execute(f"""copy (select *, hash(microcat_id,region_id)%96 as part
                from ({query})) to '{path}' (format parquet, partition_by(part),overwrite_or_ignore)""")
            (cache / (name + ".done")).touch()
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    prepare(args.data, args.cache)
