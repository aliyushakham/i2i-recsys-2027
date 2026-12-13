"""Audit the submitted rows directly against the original Parquet files."""

import csv

import duckdb


def validate(data, answer):
    with answer.open(encoding="utf-8", newline="") as stream:
        assert next(csv.reader(stream)) == ["request_id", "item_ids"]
    db = duckdb.connect()
    db.execute("set threads=4")
    for file, name in [("requests", "req"), ("history", "hist"), ("catalog", "cat")]:
        db.from_parquet(str(data / (file + ".parquet"))).create_view(name)
    db.read_csv(str(answer), all_varchar=True).create_view("ans")
    scalar = lambda q: db.execute(q).fetchone()[0]
    db.execute("""create temp table rec as select request_id,
        unnest(string_split(item_ids,' '))::integer as item_id from ans where item_ids is not null""")
    checks = dict(
        requests=scalar("select count(*) from req"),
        rows=scalar("select count(*) from ans"),
        bytes=answer.stat().st_size,
    )
    checks["duplicate_requests"] = scalar("select count(*)-count(distinct request_id) from ans")
    checks["missing"] = scalar("select count(*) from req anti join ans using(request_id)")
    checks["extra"] = scalar("select count(*) from ans anti join req using(request_id)")
    checks["duplicate_items"] = scalar(
        "select count(*)-count(distinct (request_id,item_id)) from rec"
    )
    checks["bad_items"] = scalar("""select count(*) from rec r join req q using(request_id)
        left join cat a on q.anchor_item_id=a.item_id left join cat c on r.item_id=c.item_id
        where c.item_id is null or a.item_id is null or c.item_id=a.item_id
        or c.microcat_id is distinct from a.microcat_id or c.region_id is distinct from a.region_id""")
    db.execute("""create temp table contacts as select distinct user_id,item_id from hist
        where event_type='first_text_message' and event_time_offset_us<0""")
    checks["prior_contacts"] = scalar("""select count(*) from rec join req using(request_id)
        join contacts using(user_id,item_id)""")
    db.execute("""create temp table short as select q.*,coalesce(s.n,0) as n from req q
        left join (select request_id,count(*) n from rec group by 1) s using(request_id)
        where coalesce(s.n,0)<>10""")
    small = db.sql("""select s.request_id,s.n,count(c.item_id) filter (
        where c.item_id<>a.item_id and m.item_id is null) as eligible
        from short s join cat a on s.anchor_item_id=a.item_id
        left join cat c on (c.microcat_id=a.microcat_id and c.region_id=a.region_id)
        left join contacts m on (m.user_id=s.user_id and m.item_id=c.item_id)
        group by 1,2""").fetchall()
    checks["short"] = [{"request_id": q, "length": n, "eligible": m} for q, n, m in small]
    assert all(n == min(10, m) for _, n, m in small), checks
    assert checks["requests"] == checks["rows"] and checks["bytes"] < 5_000_000, checks
    assert not any(
        checks[k]
        for k in [
            "duplicate_requests",
            "missing",
            "extra",
            "duplicate_items",
            "bad_items",
            "prior_contacts",
        ]
    ), checks
    db.close()
    return checks
