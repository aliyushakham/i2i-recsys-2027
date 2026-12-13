"""One query per buyer and market, anchored on the last eligible view."""

import sys
from pathlib import Path

import duckdb

DAY = 86400


def make(cache, days):
    db = duckdb.connect()
    db.execute("set threads=2")
    db.execute("set memory_limit='2GB'")
    db.execute("set temp_directory=?", [str(cache / "last_spill")])
    db.from_parquet(str(cache / "events" / "*" / "*.parquet")).create_view("history")
    for day in days:
        cut = day * DAY
        out = cache / f"latest{day}.parquet"
        if out.exists():
            continue
        db.sql(f"""
        with targets as (
           select user_id,item_id,microcat_id,region_id
           from history where kind=2 and t<{cut + DAY}
           group by all having min(t)>={cut}
        ), anchors as (
           select user_id,item_id as anchor_item_id,microcat_id,region_id,t as anchor_t
           from history where kind=0 and t>={cut - 21600} and t<{cut}
           qualify row_number() over(partition by user_id,microcat_id,region_id order by t desc,item_id)=1
        )
        select 'v_'||a.user_id||'_'||a.anchor_item_id as request_id,a.*,
               list(f.item_id order by f.item_id) as truth,hash(a.microcat_id,a.region_id)%96 as part
        from anchors a join targets f using (user_id,microcat_id,region_id)
        where f.item_id<>a.anchor_item_id group by all order by 1
        """).write_parquet(str(out))
        print(day, db.sql(f"select count(*),sum(len(truth)) from '{out}'").fetchall(), flush=True)


if __name__ == "__main__":
    make(Path(sys.argv[1]), [-7, -4, -2, -1])
