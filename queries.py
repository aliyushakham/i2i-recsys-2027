"""Generate historical labels and query samples. The graph builder receives only past events."""

from pathlib import Path

import duckdb

DAY = 86400


def make_queries(data, cache, days=(-7, -4, -2, -1)):
    db = duckdb.connect()
    db.execute("set threads=4")
    db.execute("set memory_limit='3GB'")
    db.execute("set temp_directory=?", [str(cache / "spill")])
    files = str(cache / "events" / "*" / "*.parquet")
    db.from_parquet(files).create_view("history")
    db.from_parquet(str(data / "catalog.parquet")).create_view("cat")
    for day in days:
        out = cache / f"queries{day}.parquet"
        if out.exists():
            continue
        cut = day * DAY
        # The target window selects informative training queries. It never enters the features.
        sql = f"""
        with targets as (
           select user_id,item_id,microcat_id,region_id
           from history where kind=2 and t<{cut + DAY}
           group by all having min(t)>={cut}
        ), anchors as (
           select user_id,item_id as anchor_item_id,microcat_id,region_id,max(t) as anchor_t
           from history where kind=0 and t>={cut - 21600} and t<{cut} group by all
        ), labelled as (
           select a.*, list(f.item_id order by f.item_id) as truth
           from anchors a join targets f using (user_id,microcat_id,region_id)
           where f.item_id<>a.anchor_item_id group by all
        )
        select 'v_'||user_id||'_'||anchor_item_id as request_id,*,hash(microcat_id,region_id)%96 as part
        from labelled
        qualify row_number() over(partition by user_id,microcat_id,region_id
                order by hash(anchor_item_id,{day}))<=3
        order by hash(user_id,anchor_item_id,{day}) limit 16000
        """
        db.sql(sql).write_parquet(str(out))
    db.from_parquet(str(data / "requests.parquet")).create_view("req")
    db.sql("""select r.request_id,r.user_id,r.anchor_item_id,c.microcat_id,c.region_id,
           (r.anchor_view_offset_us//1000000)::integer anchor_t,
           []::integer[] truth,hash(c.microcat_id,c.region_id)%96 part
           from req r join cat c on c.item_id=r.anchor_item_id""").write_parquet(
        str(cache / "queries0.parquet")
    )


if __name__ == "__main__":
    import sys

    make_queries(Path(sys.argv[1]), Path(sys.argv[2]))
