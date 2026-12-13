"""Item-to-session-to-item and item-to-buyer-to-item walks through the full log."""

import numpy as np
from scipy.sparse import csr_matrix
from retrieval import DAY, top_positive
from intent import inverse_order

BRIDGE = (
    "session_vote session_message session_save session_deep session_anchor session_repeat "
    "visitor_vote visitor_message visitor_save visitor_deep visitor_from_message visitor_from_saved "
    "bridge_mix bridge_mentions bridge_recent bridge_ctr bridge_pop bridge_ratio bridge_age bridge_last "
    "bridge_location bridge_seen bridge_fav bridge_distance bridge_user_count bridge_inactive_share "
    "bridge_message_share bridge_market_size bridge_density bridge_new_pressure "
    "walk_rank contact_walk_rank same_place_rank session_rank visitor_rank vote_rank walk_relative"
).split()


def restrict(weights, owners, queries, limit):
    w = weights.tocsr()
    w.sort_indices()
    for j, u in enumerate(queries):
        a, b = w.indptr[j : j + 2]
        s = w.data[a:b]
        s[owners[w.indices[a:b]] == u] = 0
        if len(s) > limit:
            cut = np.partition(s, -limit)[-limit]
            s[s < cut] = 0
    w.eliminate_zeros()
    return w


def walks(h, cat, queries, existing, cut):
    """Only candidate IDs from cat are eligible. No targets enter the sparse products."""
    assert (h.t < cut).all()
    active = cat.item_id.values
    if not h.attrs.get("ordered"):
        h = h.sort_values(["user_id", "t", "kind", "item_id"])
    keys = np.union1d(active, h.item_id.values)
    indices = np.searchsorted(keys, active)
    n = len(keys)
    i = np.searchsorted(keys, h.item_id.values)
    u, ui = np.unique(h.user_id.values, return_inverse=True)
    t = h.t.values
    e = h.kind.values
    age = (cut - t) / DAY
    loc = np.zeros(n, dtype="int64")
    loc[indices] = cat.location_id.values
    live = np.zeros(n, dtype=bool)
    live[indices] = True
    qidx = np.searchsorted(u, queries.user_id.values)
    assert np.array_equal(u[qidx], queries.user_id.values)
    anchors = np.searchsorted(keys, queries.anchor_item_id.values)
    new = np.r_[True, (ui[1:] != ui[:-1]) | (np.diff(t) > 2400)]
    sess = new.cumsum() - 1
    owners = ui[new]
    rawgap = np.r_[np.diff(t), 0]
    dwell = np.where(np.r_[~new[1:], False] & (e == 0), np.minimum(rawgap, 120), 0)
    strength = 1 + 0.32 * np.log1p(dwell) + 1.5 * (e == 1) + 2.5 * (e == 2)

    def matrix(row, w, mask=None):
        dim = len(owners) if row is sess else len(u)
        if mask is None:
            m = csr_matrix((w.astype("float32"), (row, i)), shape=(dim, n))
        else:
            m = csr_matrix(
                (w[mask].astype("float32"), (row[mask], i[mask])), shape=(dim, n)
            )
        return m

    def profile(row, w):
        m = matrix(row, w)
        m.data = np.log1p(m.data)
        return m

    def scale(m, power=0.5):
        d = (3 + np.asarray(m.multiply(m).sum(axis=1)).ravel()) ** (-power)
        return m.multiply(d[:, None]).tocsr()

    counts = np.bincount(i, minlength=n)
    fresh = np.bincount(i, weights=np.exp(-age / 0.5), minlength=n)
    rec = np.exp(-age / 9)
    messages = matrix(ui, rec, e == 2)
    saves = matrix(ui, rec, e == 1)
    buyers = profile(ui, strength * rec)
    degree = np.bincount(buyers.indices, minlength=n)
    idf = (4.0 + degree) ** (-0.25)
    seeds = profile(ui, strength * np.exp(-age / 2.5))[qidx]
    seeds = scale(seeds.multiply(idf.astype("float32")).tocsr())
    seed_anchor = csr_matrix(
        (np.ones(len(anchors), dtype="float32"), (np.arange(len(anchors)), anchors)),
        shape=(len(anchors), n),
    )
    sessions = scale(profile(sess, strength * np.exp(-age / 16)))
    st = sessions.T.tocsr()
    cm = matrix(sess, rec, e == 2)
    fm = matrix(sess, rec, e == 1)
    source = scale(buyers)
    target = source.T.tocsr()
    people = np.arange(len(u))

    def propagate(seeds, seed_anchor, qidx):
        att = restrict(seeds @ st, owners, qidx, 380)
        exact = restrict(seed_anchor @ st, owners, qidx, 160)
        deep = att.copy()
        deep.data **= 2
        yield att @ sessions
        yield att @ cm
        yield att @ fm
        yield deep @ sessions
        yield exact @ sessions
        yield exact @ cm
        att = restrict(seeds @ target, people, qidx, 550)
        deep = att.copy()
        deep.data **= 2
        yield att @ source
        yield att @ messages
        yield att @ saves
        yield deep @ source
        for signal in [messages, saves]:
            look = restrict(scale(signal[qidx]) @ target, people, qidx, 320)
            yield look @ source

    def tally(x):
        return np.bincount(i, weights=x, minlength=n)

    last = np.full(n, 30.0)
    first = np.zeros(n)
    np.minimum.at(last, i, age)
    np.maximum.at(first, i, age)
    msg = tally(e == 2)
    recent = tally((e == 2) * np.exp(-age / 2))
    pop = tally((1 + 2 * (e == 1) + 7 * (e == 2)) * np.exp(-age / 1.5))
    trend = (0.1 + fresh + 3 * recent) / (5 + counts) ** 0.35
    pressure = np.mean(first[indices] < 1)
    size = 32 if n < 30000 else 8
    for start in range(0, len(qidx), size):
        stop = min(start + size, len(qidx))
        # Query batches cap memory in the largest markets.
        rows = list(
            propagate(seeds[start:stop], seed_anchor[start:stop], qidx[start:stop])
        )
        for j, who in enumerate(qidx[start:stop]):
            anchor = anchors[start + j]
            v = np.zeros((12, n), dtype="float32")
            for z, m in enumerate(rows):
                a, b = m.indptr[j : j + 2]
                v[z, m.indices[a:b]] = m.data[a:b]
            own = buyers[who].indices
            allowed = live.copy()
            allowed[anchor] = False
            allowed[messages[who].indices] = False
            near = (
                v[0]
                + v[6]
                + 0.4 * v[4]
                + 1.7 * v[10]
                + 0.45 * v[11]
                + 0.8 * v[2]
                + 0.5 * v[8]
            )
            contacts = v[1] + 0.5 * v[5] + v[7]
            mixed = (near + 3 * contacts) / (4 + degree) ** 0.22
            local = loc == loc[anchor]
            place_score = trend * local * (0.5 + np.sqrt(fresh))
            take = np.unique(
                np.r_[
                    top_positive(mixed * allowed, 120),
                    top_positive(contacts * allowed, 55),
                    top_positive(place_score * allowed, 35),
                    top_positive(v[10] * allowed, 35),
                ]
            )
            prev = existing[start + j]
            orig = np.searchsorted(keys, prev)
            assert np.all(allowed[orig]) and np.array_equal(keys[orig], prev)
            more = np.setdiff1d(take, orig)
            pool = np.r_[orig, more]
            assert np.all(allowed[pool])
            k = len(pool)
            seen = np.isin(pool, own)
            fav = np.isin(pool, saves[who].indices)
            constant = np.broadcast_to(
                [
                    len(own),
                    np.mean(~live[own]),
                    len(messages[who].indices) / max(1, len(own)),
                    len(active),
                    np.mean(counts[indices] > 0),
                    pressure,
                ],
                (k, 6),
            )
            scores = mixed[pool]
            x = np.column_stack(
                [
                    v[:, pool].T,
                    scores,
                    contacts[pool],
                    fresh[pool],
                    (msg[pool] + 0.3) / (degree[pool] + 7),
                    pop[pool],
                    trend[pool],
                    first[pool],
                    last[pool],
                    local[pool],
                    seen,
                    fav,
                    np.log1p(degree[pool]) - np.log1p(degree[anchor]),
                    constant,
                    *[
                        inverse_order(vec[pool])
                        for vec in (mixed, contacts, place_score, v[0], v[6], near)
                    ],
                    scores / max(1e-8, scores.max(initial=0)),
                ]
            )
            assert x.shape == (k, len(BRIDGE)), x.shape
            yield keys[pool], x.astype("float32")


def make_bridge(cache, d, part, cat=None, world=None):
    import pyarrow.parquet as pq
    from rank import read_query_table

    out = cache / f"walk{d}" / f"{part}.npz"
    if out.exists():
        return
    out.parent.mkdir(exist_ok=True)
    with np.load(cache / f"intent{d}/{part}.npz") as f:
        ids = f["items"]
        off = f["offsets"]
        qs = f["qids"]
    if cat is None:
        cat = (
            pq.ParquetFile(cache / f"cat/part={part}/data_0.parquet").read().to_pandas()
        )
    if world is None:
        world = (
            pq.ParquetFile(cache / f"world/part={part}/data_0.parquet")
            .read()
            .to_pandas()
        )
    query = read_query_table(cache, d).loc[qs]
    cols = ["microcat_id", "region_id"]
    h = world[world.t < d * DAY]
    hg = h.groupby(cols, sort=False).indices
    cg = cat.groupby(cols, sort=False).indices
    items = [None] * len(qs)
    features = [None] * len(qs)
    for key, pos in query.groupby(cols, sort=False).indices.items():
        prev = [ids[off[j] : off[j + 1]] for j in pos]
        g = walks(
            h.iloc[hg[key]],
            cat.iloc[cg[key]].sort_values("item_id"),
            query.iloc[pos],
            prev,
            d * DAY,
        )
        for j, (pool, x) in zip(pos, g):
            items[j] = pool
            features[j] = x
    tmp = out.with_suffix(".b.tmp.npz")
    np.savez(
        tmp,
        items=np.concatenate(items),
        X=np.concatenate(features),
        offsets=np.r_[0, np.cumsum(list(map(len, items)))],
        qids=qs,
    )
    tmp.replace(out)
