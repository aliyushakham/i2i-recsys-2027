"""Time-aware item transitions, personalized two-hop retrieval and ranking features."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

DAY = 86400


def top(values, k):
    if len(values) <= k:
        return np.argsort(-values, kind="stable")
    # Deterministic tie handling at the truncation boundary.
    limit = np.partition(values, -k)[-k]
    subset = np.r_[
        np.flatnonzero(values > limit),
        np.flatnonzero(values == limit)[: k - np.count_nonzero(values > limit)],
    ]
    return subset[np.argsort(-values[subset], kind="stable")]


def top_positive(values, k):
    idx = np.flatnonzero(values > 0)
    return idx[top(values[idx], k)]


def graph(rows, cols, weights, n):
    return csr_matrix((weights.astype("float32"), (rows, cols)), shape=(n, n))


def transitions(u, i, t, e, n, cut):
    near = csr_matrix((n, n), dtype="float32")
    contact = near.copy()
    # Long browsing sessions get diminishing weight for distant positions.
    for lag in (1, 2, 3, 4, 5, 6, 8, 10, 14, 20):
        if len(i) <= lag:
            break
        gap = t[lag:] - t[:-lag]
        keep = (u[lag:] == u[:-lag]) & (gap <= 2 * DAY) & (i[lag:] != i[:-lag])
        left = i[:-lag][keep]
        right = i[lag:][keep]
        g = gap[keep]
        end = t[lag:][keep]
        weight = np.exp((end - cut) / (16 * DAY)) / np.sqrt(lag)
        w = weight * (0.2 + 0.8 * np.exp(-g / 1500))
        near = near + graph(left, right, w, n)
        msg = e[lag:][keep] == 2
        contact = contact + graph(
            left[msg],
            right[msg],
            weight[msg]
            * (0.45 + 0.55 * np.exp(-g[msg] / 10800))
            * (1 + 0.7 * (e[:-lag][keep][msg] == 2)),
            n,
        )
    near = near + 0.8 * near.T
    return near.tocsr(), contact.tocsr()


class Snapshot:
    def __init__(self, users, items, times, kinds, locations, cut):
        self.u, self.i, self.t, self.e = users, items, times, kinds
        self.loc = locations
        self.cut = cut
        n = len(locations)
        self.n = n

        def count(mask=None, weights=None):
            idx = items if mask is None else items[mask]
            return np.bincount(idx, weights=weights, minlength=n).astype("float32")

        age = (cut - times) / DAY
        self.v = count(kinds == 0)
        self.f = count(kinds == 1)
        self.m = count(kinds == 2)
        self.v1 = count((kinds == 0) & (age <= 1))
        self.v6 = count((kinds == 0) & (age <= 0.25))
        self.m1 = count((kinds == 2) & (age <= 1))
        self.f1 = count((kinds == 1) & (age <= 1))
        self.v3 = count((kinds == 0) & (age <= 3))
        self.m3 = count((kinds == 2) & (age <= 3))
        self.pop = count(weights=np.exp(-age / 2) * (1 + 2 * (kinds == 1) + 7 * (kinds == 2)))
        self.last = np.full(n, cut - 29 * DAY, dtype=np.int32)
        self.first = np.full(n, cut, dtype=np.int32)
        np.maximum.at(self.last, items, times)
        np.minimum.at(self.first, items, times)
        self.global_top = top(self.pop, 100)
        self.local_top = lru_cache(None)(self._local_top)
        self.near, self.contact = transitions(users, items, times, kinds, n, cut)
        self.degree = np.asarray(self.near.sum(axis=1)).ravel()
        self.mdegree = np.asarray(self.contact.sum(axis=0)).ravel()
        self.neighbors = lru_cache(14000)(self._neighbors)
        self.profiles = lru_cache(1024)(self._profile)

    def _local_top(self, loc):
        idx = np.flatnonzero(self.loc == loc)
        return idx[top(self.pop[idx], 65)]

    def _neighbors(self, item):
        outputs = []
        for matrix, degree, k in [(self.near, self.degree, 130), (self.contact, self.mdegree, 90)]:
            a, b = matrix.indptr[item : item + 2]
            idx = matrix.indices[a:b]
            raw = matrix.data[a:b]
            score = raw / (3 + degree[idx]) ** 0.47
            ind = top(score, k)
            outputs.append((idx[ind], score[ind], raw[ind]))
        return outputs

    def _profile(self, user):
        a, b = np.searchsorted(self.u, [user, np.int64(user) + 1])
        i, t, e = self.i[a:b], self.t[a:b], self.e[a:b]
        items, inv = np.unique(i, return_inverse=True)
        n = len(items)
        ct = np.zeros((n, 3), dtype="int32")
        np.add.at(ct, (inv, e), 1)
        last = np.full(n, self.cut - 29 * DAY, dtype="int32")
        np.maximum.at(last, inv, t)
        first = np.full(n, self.cut, dtype="int32")
        np.minimum.at(first, inv, t)
        fave = np.full(n, self.cut - 29 * DAY, dtype="int32")
        np.maximum.at(fave, inv[e == 1], t[e == 1])
        weighted = np.bincount(
            inv,
            weights=np.exp((t - self.cut) / (2 * DAY)) * (1 + 1.5 * (e == 1) + 2 * (e == 2)),
            minlength=n,
        )
        return i, t, e, items, ct, last, first, fave, weighted

    def query(self, user, anchor, at):
        i, t, e, own, ct, last, first, fave, weighted = self.profiles(user)
        seeds = top(weighted, 18)
        profile = own[seeds]
        w = np.sqrt(weighted[seeds])
        w = w / max(0.0001, w.sum())
        # Candidate scores retain both a peak affinity and contributions from multiple seeds.
        n = self.n
        s = np.zeros((8, n), dtype="float32")
        for idx, seed in enumerate(np.r_[anchor, profile]):
            for channel, (nei, val, raw) in enumerate(self.neighbors(seed)):
                col = channel * 3
                if idx == 0:
                    s[col, nei] = val
                else:
                    sim = val / max(0.25, val[0] if len(val) else 0.25)
                    s[col + 1, nei] += w[idx - 1] * sim
                    s[col + 2, nei] = np.maximum(s[col + 2, nei], w[idx - 1] ** 0.45 * sim)
        direct = 0.45 * s[0] / max(0.5, s[0].max()) + s[1] + 0.3 * s[4]
        direct[anchor] = 0
        # Expand through a small number of high-confidence intermediate items.
        middle = top_positive(direct, 22)
        for seed in middle:
            for channel, (nei, val, raw) in enumerate(self.neighbors(seed)):
                m = min(65, len(nei))
                if m:
                    s[6 + channel, nei[:m]] += direct[seed] * val[:m] / max(0.25, val[0])
        score = (
            0.8 * s[0] / max(0.5, s[0].max())
            + 1.4 * s[1]
            + 0.35 * s[2]
            + 0.6 * s[3] / max(0.5, s[3].max())
            + 0.85 * s[4]
            + 0.3 * s[5]
            + 0.75 * s[6] / max(0.3, s[6].max())
            + 0.4 * s[7] / max(0.3, s[7].max())
        )
        loc = self.loc[anchor]
        local = self.local_top(loc)
        pool = np.unique(
            np.concatenate(
                [
                    top_positive(score, 190),
                    self.global_top[:60],
                    local[:50],
                    own[top(weighted, 100)],
                    top_positive(s[3], 35),
                    top_positive(s[4], 35),
                    top_positive(s[6], 45),
                    top_positive(s[7], 35),
                ]
            )
        )
        blocked = np.r_[anchor, own[ct[:, 2] > 0]]
        pool = pool[~np.isin(pool, blocked)]
        # Tiny markets may need items with no historical interactions.
        minimum = min(10, n - len(np.unique(blocked)))
        if len(pool) < minimum:
            eligible = np.setdiff1d(np.arange(n), np.r_[pool, blocked])
            pool = np.r_[pool, eligible[: minimum - len(pool)]]
        k = len(pool)
        if k == 0:
            return pool, np.empty((0, len(NAMES)), dtype="float32")
        seen = np.searchsorted(own, pool)
        ok = seen < len(own)
        ok[ok] = own[seen[ok]] == pool[ok]
        z = np.zeros((k, 10), dtype="float32")
        z[:, 3:6] = 29
        if ok.any():
            j = seen[ok]
            z[ok, :3] = np.column_stack(
                [np.log1p(ct[j, 0]), np.log1p(ct[j, 1]), np.log1p(weighted[j])]
            )
            z[ok, 3:6] = np.column_stack(
                [
                    (self.cut - last[j]) / DAY,
                    (self.cut - first[j]) / DAY,
                    (self.cut - fave[j]) / DAY,
                ]
            )
            z[ok, 6] = (last[j] - at) / DAY
            z[ok, 7] = last[j] >= at
            z[ok, 8] = np.log1p(np.maximum(0, (last[j] - first[j]) / 60))
            z[ok, 9] = 1 / (1 + np.searchsorted(np.sort(-last), -last[j]))
        locscore = np.zeros(k)
        if len(profile):
            for seed, wt in zip(profile, w):
                locscore += wt * (self.loc[pool] == self.loc[seed])
        # Counts/ranks before the common cutoff, including contact propensity and item momentum.
        v, f, m = self.v[pool], self.f[pool], self.m[pool]
        v1, v3, m1, m3 = self.v1[pool], self.v3[pool], self.m1[pool], self.m3[pool]
        pop = self.pop[pool]
        feats = [
            *s[:, pool],
            score[pool],
            np.log1p(v),
            np.log1p(f),
            np.log1p(m),
            np.log1p(v1),
            np.log1p(v3),
            np.log1p(self.v6[pool]),
            np.log1p(m1),
            np.log1p(m3),
            np.log1p(self.f1[pool]),
            np.log1p(pop),
            (m + 0.35) / (v + 12),
            (f + 0.8) / (v + 15),
            (m3 + 0.3) / (v3 + 8),
            (v1 + 0.3) / (v3 + 2),
            (v3 + 0.4) / (v + 4),
            (self.cut - self.first[pool]) / DAY,
            (self.cut - self.last[pool]) / DAY,
            self.loc[pool] == loc,
            locscore,
            np.log1p(self.degree[pool]),
            np.log1p(self.mdegree[pool]),
            *z.T,
        ]
        for x in [score[pool], s[0, pool], s[1, pool], s[4, pool], s[6, pool], pop, m3 + v3 * 0.04]:
            feats.append(np.where(x > 0, 1 / (1 + np.searchsorted(np.sort(-x), -x)), 0))
        shared = [
            len(own),
            len(i),
            int(ct[:, 2].sum()),
            int(ct[:, 1].sum()),
            self.v[anchor],
            self.m[anchor],
            n,
            (self.cut - at) / 3600,
        ]
        feats.extend(np.full(k, np.log1p(value)) for value in shared)
        return pool, np.column_stack(feats).astype("float32")


NAMES = (
    "anchor_near profile_near peak_near anchor_contact profile_contact peak_contact "
    "two_hop_near two_hop_contact retrieval views favs messages views1 views3 views6h "
    "messages1 messages3 favs1 pop ctr fav_rate ctr3 trend1 trend3 first_age last_age "
    "same_location location_affinity degree contact_degree own_views own_favorites own_decay "
    "own_age own_first_age own_favorite_age own_anchor_gap own_after_anchor own_span own_rank "
    "rank_retrieval rank_anchor_near rank_profile_near rank_profile_contact rank_two_hop rank_pop "
    "rank_contact_pop group_user_items group_user_events group_user_messages group_user_favorites "
    "anchor_views anchor_messages market_size anchor_age"
).split()
