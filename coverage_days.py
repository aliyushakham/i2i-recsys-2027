"""Count labelled items with no history at each cutoff, including entirely cold queries."""

import duckdb
import json
from pathlib import Path
from windows import TEST
from rank import IDCG
import numpy as np


def coverage(cache):
    con = duckdb.connect()
    con.execute("set threads=2")
    con.execute("set memory_limit='850MB'")
    con.from_parquet(str(cache / "events/*/*.parquet")).create_view("history")
    tables = " union all ".join(
        f"select {d} as day_id, request_id,unnest(truth) as item_id from '{cache}/queries{d}.parquet'"
        for d in TEST
    )
    con.execute("create temp table targets as " + tables)
    df = con.sql("""with h as (select item_id, min(t) as first_time from history semi join targets using(item_id) group by 1)
    select day_id,request_id,count(*) as n,count(*) filter(first_time < day_id*86400) as hits
    from targets left join h using(item_id) group by 1,2""").df()
    result = {}
    for d, g in df.groupby("day_id"):
        n = g.n.to_numpy()
        hits = g.hits.to_numpy()
        result[int(d)] = {
            "labels": int(n.sum()),
            "unseen": int((n - hits).sum()),
            "all_unseen": int((hits == 0).sum()),
            "max_ndcg_seen_only": float(
                np.mean(IDCG[np.minimum(hits, 10)] / IDCG[np.minimum(n, 10)])
            ),
        }
    con.close()
    (cache / "coverage.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    print(coverage(Path(sys.argv[1])))
