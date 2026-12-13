"""Chronological activity from all markets, including views of delisted items."""

import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from retrieval import DAY


def prepare_global(data, cache, days):
    db = duckdb.connect()
    db.execute("set threads=2")
    db.execute("set memory_limit='1600MB'")
    db.execute("set temp_directory=?", [str(cache / "spill_context")])
    db.from_parquet(str(data / "history.parquet")).create_view("h")
    for day in days:
        dest = cache / f"userlog{day}.parquet"
        if dest.exists():
            continue
        db.from_parquet(str(cache / f"queries{day}.parquet")).create_view(
            "requests", replace=True
        )
        tmp = dest.with_suffix(".tmp.parquet")
        db.sql(f"""select user_id,item_id,location_id,microcat_id,region_id,
         (event_time_offset_us//1000000)::int t,
         (case event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::tinyint kind
         from h semi join requests using(user_id) where event_time_offset_us<{day * DAY * 1000000}
         order by user_id,t,kind,item_id""").write_parquet(str(tmp))
        tmp.replace(dest)
        print(day, db.sql(f"select count(*) from '{dest}'").fetchone(), flush=True)
    db.close()


if __name__ == "__main__":
    import sys
    from windows import TRAIN, TEST

    prepare_global(Path(sys.argv[1]), Path(sys.argv[2]), TRAIN + TEST + [0])

# Distinguish a fast click from a long visit, irrespective of the next category.
PERSONAL = """all_visits all_items all_contact_rate all_save_rate all_days all_contact_days
all_last_age all_contact_age all_share_market all_same_region all_contact_market all_recent
all_gap_avg all_repeat_share contact_after_save contact_after_return contact_after_delay
contact_direct all_anchor_gap all_since_anchor all_since_market
place_share place_recent place_outside place_contacts place_saves place_last place_other_count
same_last_global same_last_msg_global
real_dwell real_peak real_last real_relative real_rank real_after_count real_after_msg
real_after_save real_before_gap real_switch real_session_end real_delayed real_return_age
real_since_save real_session_dwell real_last_session real_time_share""".split()


def match(sorted_keys, values):
    idx = np.searchsorted(sorted_keys, values)
    ok = idx < len(sorted_keys)
    ok[ok] = sorted_keys[idx[ok]] == values[ok]
    return idx, ok


class Context:
    def __init__(self, cache, day):
        h = pd.read_parquet(cache / f"userlog{day}.parquet")
        self.u = h.user_id.to_numpy()
        self.cols = [
            h[n].to_numpy()
            for n in ("item_id", "location_id", "microcat_id", "region_id", "t", "kind")
        ]
        self.cut = day * DAY
        assert np.all(self.u[1:] >= self.u[:-1]) and self.cols[-2].max() < self.cut

    def profile(self, q, ids, loc):
        a, b = np.searchsorted(self.u, [q.user_id, int(q.user_id) + 1])
        i, l, c, r, t, e = [z[a:b] for z in self.cols]
        n = len(i)
        items, j = np.unique(i, return_inverse=True)
        m = len(items)
        positions = np.arange(n)
        first = np.full(m, n)
        last = np.zeros(m, dtype=int)
        np.minimum.at(first, j, positions)
        np.maximum.at(last, j, positions)
        start = np.r_[0, np.diff(t)]
        end = np.r_[np.diff(t), 0]
        msg = e == 2
        fav = e == 1
        view = e == 0
        # A session boundary and the censored last event are separate from observed dwell.
        dt = np.where((end <= 450) & view, end, 0)
        age = (self.cut - t) / 3600
        same = (r == q.region_id) & (c == q.microcat_id)
        now = age < 6

        def agg(w):
            return np.bincount(j, weights=w, minlength=m)

        visits = agg(view)
        saved = agg(fav)
        messages = agg(msg)
        contacted = messages > 0

        def frac(mask):
            return np.count_nonzero(mask & contacted) / (1 + contacted.sum())

        dwell = agg(dt)
        mx = np.zeros(m)
        np.maximum.at(mx, j, dt)
        pref = np.exp(-age / 60) * (1 + fav * 1.5 + msg * 4)
        anch = np.searchsorted(items, q.anchor_item_id)
        typical = dt.sum() / (np.count_nonzero(dt) + 1)
        shared = [
            n,
            m,
            msg.sum() / m,
            fav.sum() / m,
            len(np.unique(t // DAY)),
            len(np.unique(t[msg] // DAY)),
            age[-1],
            age[msg][-1] if msg.any() else 720,
            same.mean(),
            (r == q.region_id).mean(),
            (msg & same).sum() / (1 + msg.sum()),
            now.sum(),
            typical,
            (visits > 1).mean(),
            frac(saved > 0),
            frac(visits > 1),
            frac(t[last] - t[first] > 3600),
            frac(visits == 0),
            dt[last[anch]],
            n - 1 - last[anch],
            n - 1 - positions[same][-1] if same.any() else n,
        ]
        places, z = np.unique(l, return_inverse=True)
        geo = np.zeros((len(ids), 9), dtype="float32")
        jj, ok = match(places, loc)
        for col, w in enumerate([np.ones(n), pref, ~same, msg, fav]):
            geo[ok, col] = np.bincount(z, weights=w, minlength=len(places))[jj[ok]] / (
                0.01 + w.sum()
            )
        latest = np.full(len(places), 720.0)
        np.minimum.at(latest, z, age)
        geo[:, 5] = 720
        geo[ok, 5] = latest[jj[ok]]
        geo[ok, 6] = np.bincount(z, weights=~same, minlength=len(places))[jj[ok]]
        geo[:, 7] = loc == l[-1]
        if msg.any():
            geo[:, 8] = loc == l[msg][-1]
        saved_age = np.full(m, 720.0)
        np.minimum.at(saved_age, j[fav], age[fav])
        real = np.full((len(ids), 17), np.nan, dtype="float32")
        idx, seen = match(items, ids)
        new_session = np.cumsum(start > 1800)
        recent = new_session == new_session[-1]
        values = [
            dwell,
            mx,
            dt[last],
            mx / (1 + typical),
            np.searchsorted(np.sort(-dwell), -dwell),
            n - 1 - last,
            msg.sum() - np.cumsum(msg)[last],
            fav.sum() - np.cumsum(fav)[last],
            start[first],
            np.r_[~same[1:], False][last],
            end[last] > 1800,
            (t[last] - t[first]) > 1800,
            age[first] - age[last],
            saved_age,
            agg(dt * recent),
            recent[last],
            dwell / (1 + dwell.sum()),
        ]
        real[seen] = np.column_stack(values)[idx[seen]]
        result = np.column_stack(
            [np.broadcast_to(shared, (len(ids), len(shared))), geo, real]
        )
        assert result.shape[1] == len(PERSONAL)
        return result


ITEM = """audience_repeats audience_saves audience_delayed audience_returns audience_direct
audience_fast audience_single audience_selective audience_focused audience_repeat_message
traffic_30min traffic_2hr traffic_12hr traffic_last2hr_share contacts_6hr favorites_6hr
view_after_contact fresh_contacts fresh_saves contact_per_active buyer_demand
late_demand retry_demand stable_demand unique_traffic_6hr interest_mix""".split()


def demand(h, items, cut):
    # Unique user-item sessions for lagged conversion and interest estimates.
    i = np.searchsorted(items, h.item_id.values)
    u = h.user_id.values
    t = h.t.values
    e = h.kind.values
    n = len(items)
    ix = np.lexsort((t, u, i))
    i, u, t, e = [v[ix] for v in (i, u, t, e)]
    k = np.flatnonzero(np.r_[True, (i[1:] != i[:-1]) | (u[1:] != u[:-1])])
    end = np.r_[k[1:] - 1, len(i) - 1]
    pair = i[k]
    recent = (cut - t) / 3600
    v = e == 0
    f = e == 1
    m = e == 2

    def tally(x):
        return np.bincount(i, weights=x, minlength=n)

    def count(x):
        return np.bincount(pair, weights=x, minlength=n)

    def pp(x):
        return np.add.reduceat(x, k)

    def last(mask):
        z = np.full(n, cut - 30 * DAY)
        np.maximum.at(z, i[mask], t[mask])
        return z

    views = pp(v)
    saved = pp(f) > 0
    msg = pp(m) > 0
    gap = t[end] - t[k]
    _, buyers = np.unique(u[k], return_inverse=True)
    lengths = np.bincount(buyers)[buyers]
    contacts = np.bincount(buyers, weights=msg)[buyers]
    exposure = count(np.ones(len(pair)))
    d = exposure + 4
    msgs = count(msg)
    unique6 = count(recent[end] < 6)
    d2 = count(recent[end] < 48)
    c2 = count(msg & (recent[end] < 48))
    f2 = count(saved & (recent[end] < 48))
    decay = np.exp(-recent[end] / 72)
    fresh = count(decay)
    audience = count((contacts - msg.astype(float) + 0.3) / (lengths + 5))
    fresh_conv = count(decay * msg)
    fresh_fav = count(decay * saved)
    results = [
        count(views > 1) / d,
        count(saved & (views > 0)) / d,
        count(gap > 1800) / d,
        count(gap > DAY) / d,
        count(msg & (views == 0)) / d,
        count(msg & (gap <= 120)) / d,
        count(lengths == 1) / d,
        count(msg / np.sqrt(contacts + 1)) / d,
        count(1 / np.sqrt(lengths)) / d,
        count(msg & (views > 1)) / d,
        tally(recent < 0.5),
        tally(recent < 2),
        tally(recent < 12),
        (1 + tally(recent < 2)) / (5 + tally(recent < 24)),
        tally((recent < 6) & m),
        tally((recent < 6) & f),
        tally((t > last(m)[i]) & v),
        (c2 + 0.3) / (d2 + 6),
        (f2 + 0.5) / (d2 + 6),
        (msgs + 0.4) / (audience + 0.8),
        audience / d,
        fresh_conv / (fresh + 6),
        count(decay * (views > 1)) / (fresh + 6),
        count(decay**0.5),
        unique6,
        (fresh_conv + 0.35 * fresh_fav + 0.25) / ((fresh + 8) ** 0.65),
    ]
    return np.column_stack(results).astype("float32")


def side(cache, day, part, ctx):
    import pyarrow.parquet as pq
    from rank import read_query_table

    out = cache / f"context{day}" / f"{part}.npz"
    if out.exists():
        return
    out.parent.mkdir(exist_ok=True)
    with np.load(cache / f"intent{day}/{part}.npz") as z:
        ids = z["items"]
        off = z["offsets"]
        qs = z["qids"]
    meta = read_query_table(cache, day).loc[qs]
    cat = (
        pq.ParquetFile(cache / f"cat/part={part}/data_0.parquet")
        .read()
        .to_pandas()
        .sort_values("item_id")
    )
    hist = (
        pq.ParquetFile(cache / f"events/part={part}/data_0.parquet").read().to_pandas()
    )
    hist = hist[hist.t < day * DAY]
    items = cat.item_id.values
    lookup = np.searchsorted(items, ids)
    loc = cat.location_id.values[lookup]
    obs = demand(hist, items, day * DAY)[lookup]
    x = np.empty((len(ids), len(PERSONAL)), dtype="float32")
    for j, q in enumerate(meta.itertuples()):
        a, b = off[j : j + 2]
        x[a:b] = ctx.profile(q, ids[a:b], loc[a:b])
    tmp = out.with_suffix(".extra.tmp.npz")
    np.savez(tmp, X=np.column_stack([x, obs]), items=ids, qids=qs)
    tmp.replace(out)
