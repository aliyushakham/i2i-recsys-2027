"""Location similarity from other buyers' histories, without geographical coordinates."""

import numpy as np
import pandas as pd
import duckdb
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from rank import read_query_table

DAY = 86400
GEO = (
    "area_anchor area_pref area_today area_msg area_saved area_last area_top area_msg_last "
    "area_support area_rate area_rank area_mass area_contact_mass area_focus area_lift "
    "area_act area_outside area_all area_all_messages area_recent area_favorites area_deviation"
).split()


def prepare_locations(data, cache):
    path = cache / "areas.parquet"
    if path.exists():
        return
    db = duckdb.connect()
    db.execute("set memory_limit='2200MB'")
    db.execute("set threads=3")
    db.execute("set temp_directory=?", [str(cache / "geotmp")])
    db.from_parquet(str(data / "history.parquet")).create_view("h")
    # One row per buyer and place. Only events before each requested cutoff enter its summary.
    tmp = path.with_suffix(".tmp.parquet")
    db.sql("""select user_id,location_id,region_id, (floor(event_time_offset_us/86400000000.0))::int as d,
            count(*)::int as n,sum((event_type='first_text_message')::int)::int as m
            from h where event_time_offset_us<0 group by all""").write_parquet(str(tmp))
    tmp.replace(path)
    db.close()


def matrix(frame, places, day):
    h = frame[frame.d < day]
    i = np.searchsorted(places, h.location_id.to_numpy())
    _, u = np.unique(h.user_id.to_numpy(), return_inverse=True)
    age = day - h.d.to_numpy()
    weights = np.exp(-age / 12) * (h.n.to_numpy() + 3 * h.m.to_numpy())
    a = csr_matrix(
        (weights.astype("float32"), (u, i)), shape=(u.max(initial=-1) + 1, len(places))
    )
    a.data = np.log1p(a.data)
    mass = np.bincount(i, weights=h.n.to_numpy(), minlength=len(places))
    messages = np.bincount(i, weights=h.m.to_numpy(), minlength=len(places))
    z = a.multiply(
        (0.5 + np.asarray(a.multiply(a).sum(axis=1)).ravel())[:, None] ** (-0.5)
    )
    g = (z.T @ z).toarray()
    diag = (np.diagonal(g) + 1.0) ** -0.5
    g *= diag[:, None] * diag[None, :]
    np.fill_diagonal(g, 1.0)
    return g, mass, messages


def geography(cache, day, regions, blocks=None):
    q = read_query_table(cache, day)
    hist = pd.read_parquet(cache / f"userlog{day}.parquet")
    hist = hist[hist.t < day * DAY]
    groups = hist.groupby(["user_id", "region_id"], sort=False).indices
    loc = hist.location_id.to_numpy()
    event = hist.kind.to_numpy()
    cat = hist.microcat_id.to_numpy()
    age = (day * DAY - hist.t.to_numpy()) / 3600.0
    models = {}
    for rid, k in regions.groupby("region_id", sort=False).indices.items():
        sub = regions.iloc[k]
        sub = sub[sub.d < day]
        if sub.empty:
            continue
        places = np.unique(sub.location_id)
        models[rid] = (places, *matrix(sub, places, day))
    for p in range(96) if blocks is None else blocks:
        out = cache / f"areas{day}/{p}.npz"
        if out.exists():
            continue
        out.parent.mkdir(exist_ok=True)
        with np.load(cache / f"scores{day}/{p}.npz") as f:
            qs = f["qids"]
            ids = f["items"]
            off = f["offsets"]
        c = (
            pq.ParquetFile(cache / f"cat/part={p}/data_0.parquet")
            .read()
            .to_pandas()
            .set_index("item_id")
            .location_id
        )
        tab = q.loc[qs]
        iloc = c.reindex(ids).to_numpy()
        aloc = c.reindex(tab.anchor_item_id).to_numpy()
        feats = np.zeros((len(ids), len(GEO)), dtype="float32")
        for j, r in enumerate(tab.itertuples()):
            a, b = off[j : j + 2]
            if b == a:
                continue
            k = groups.get((r.user_id, r.region_id))
            if k is None or r.region_id not in models:
                continue
            places, g, mass, msg = models[r.region_id]
            n = len(places)
            pos = np.searchsorted(places, loc[k])
            dest = np.searchsorted(places, iloc[a:b])
            ok = dest < n
            ok[ok] = places[dest[ok]] == iloc[a:b][ok]
            dest = dest[ok]
            if not len(dest):
                continue
            anc = np.searchsorted(places, aloc[j])
            if anc == n or places[anc] != aloc[j]:
                anc = pos[-1]
            m = event[k] == 2
            fav = event[k] == 1
            w = (
                np.exp(-age[k] / 90)
                * (1 + 3 * m + fav)
                * (1 + 2 * (cat[k] == r.microcat_id))
            )
            weights = np.column_stack(
                [w, w * (age[k] < 12), m, fav, np.ones(len(k)), cat[k] != r.microcat_id]
            )
            counts = np.zeros((6, n))
            for z in range(6):
                counts[z] = np.bincount(pos, weights=weights[:, z], minlength=n)
            norm = counts / np.maximum(counts.sum(axis=1, keepdims=True), 0.001)
            pref = norm[:4] @ g
            high = counts[0].argmax()
            last = pos[m][-1] if m.any() else high
            values = pref[0, dest]
            rank = 1 / (1 + np.searchsorted(np.sort(-values), -values))
            common = mass[dest]
            context = [
                np.max(norm[0]),
                np.max(norm[2]),
                np.count_nonzero(counts[0]) / n,
            ]
            feats[a:b][ok] = np.column_stack(
                [
                    g[anc, dest],
                    pref[:, dest].T,
                    g[pos[-1], dest],
                    g[high, dest],
                    g[last, dest],
                    np.log1p(common),
                    (msg[dest] + 1) / (common + 50),
                    rank,
                    np.broadcast_to(context, (len(dest), 3)),
                    values / (common + 6) ** 0.2,
                    counts[0, dest],
                    norm[5, dest],
                    norm[4, dest],
                    norm[2, dest],
                    norm[1, dest],
                    norm[3, dest],
                    values - np.mean(values),
                ]
            )
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, X=feats, items=ids, qids=qs)
        tmp.replace(out)
    print("Geo", day, flush=True)


def build_geo(data, cache, days):
    prepare_locations(data, cache)
    df = pd.read_parquet(cache / "areas.parquet")
    for day in days:
        geography(cache, day, df)
