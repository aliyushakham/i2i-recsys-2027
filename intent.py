"""Buyer intent, propensity and recency at a fixed point in time."""

from functools import lru_cache

import numpy as np
from retrieval import DAY, top, top_positive
from scipy.sparse import csr_matrix

SIGNALS = (
    "profile_votes profile_messages profile_saves profile_fast profile_long "
    "seed_co_contact seed_co_save history_contact_to_view history_save_to_view "
    "cf_priority cf_rank affinity_rank message_rank "
    "voters distinct_contact_rate distinct_fav_rate views_per_buyer short_session_rate "
    "recent_user_rate new_audience recent_fav_rate recent_conversion_rate "
    "recent_velocity recent_decay immediate_activity early_activity median_interest "
    "contact_velocity activity_lifetime time_from_last_contact recent_hour_match "
    "popular_with_messagers avg_buyer_volume relative_activity relative_contacts "
    "trend_score trend_rank local_pop_rank "
    "own_count own_returns own_distinct_days own_first_hr own_last_hr own_interval "
    "own_day_gap own_dwell own_next_gap own_prior_gap own_position own_position_frac "
    "own_contact_position own_save_position own_last_is_save own_priority own_priority_rank "
    "same_as_last_contact loc_history loc_message loc_save loc_recent loc_ever "
    "user_active_days user_last_contact_hr user_last_favorite_hr user_view_rate "
    "user_repeat_rate user_save_rate user_message_rate user_last_session_size "
    "user_seen_share user_active_span user_preference_pop user_preference_fav "
    "user_preference_ctr user_preference_freshness user_recent_ratio "
    "anchor_activity user_anchor_age user_anchor_dwell group_contact_rate"
).split()


def inverse_order(x):
    return np.where(x > 0, 1 / (1 + np.searchsorted(np.sort(-x), -x)), 0)


class Intent:
    def __init__(self, users, i, t, e, loc, cut):
        self.u, self.i, self.t, self.e, self.loc, self.cut = users, i, t, e, loc, cut
        n = len(loc)
        self.n = n
        buyers, r = np.unique(users, return_inverse=True)
        self.buyers = buyers
        nb = len(buyers)
        age = (cut - t) / DAY
        view = e == 0
        fav = e == 1
        msg = e == 2
        self.gap = np.zeros(len(t), dtype=np.int32)
        if len(t) > 1:
            self.gap[:-1] = np.where(users[:-1] == users[1:], np.diff(t), 0)

        def aggregate(mask):
            return np.bincount(i[mask], minlength=n).astype("float32")

        def weighted(w):
            return np.bincount(i, weights=w, minlength=n).astype("float32")

        def last(mask):
            x = np.full(n, cut - 29 * DAY, dtype=np.int32)
            np.maximum.at(x, i[mask], t[mask])
            return (cut - x) / 3600

        def interaction(mask, weights):
            a = csr_matrix((weights[mask].astype("float32"), (r[mask], i[mask])), shape=(nb, n))
            a.data = np.minimum(1.25, a.data)
            return a

        all_events = age > 0
        decay = np.exp(-age / 9)
        self.a = interaction(all_events, decay * (1 + 0.7 * fav + msg))
        self.fm = interaction(fav, decay)
        self.cm = interaction(msg, decay)
        self.fast = interaction(age < 2, np.exp(-age / 1.5))
        self.a_t = self.a.T.tocsr()
        cnt = np.diff(self.a.indptr)
        self.length = cnt
        d = np.diff(self.a_t.indptr).astype("float32")
        self.deg = d
        self.user_scale = (2 + cnt) ** -0.68
        v = aggregate(view)
        f = aggregate(fav)
        m = aggregate(msg)
        fresh = age <= 1
        now = age <= 0.25
        early = np.full(n, cut, np.int32)
        np.minimum.at(early, i, t)
        first = (cut - early) / 3600
        recent = last(all_events)
        v1 = aggregate(view & fresh)
        m1 = aggregate(msg & fresh)
        f1 = aggregate(fav & fresh)
        v6 = aggregate(view & now)
        a1 = interaction(fresh, np.ones(len(e)))
        du = np.asarray((a1 != 0).sum(axis=0)).ravel()
        interest = weighted((self.gap >= 12) & (self.gap < 300) & view)
        total_msg = np.bincount(r[msg], minlength=nb)
        buyer_mass = np.asarray(self.a.T @ (total_msg > 0).astype("float32")).ravel()
        self.market = (m.sum() + 1) / (v.sum() + 30)
        self.response = (m + 0.3) / (v + 10)
        self.save = (f + 0.5) / (v + 10)
        self.pop = weighted(np.exp(-age / 3) * (1 + fav + 5 * msg))
        self.freshness = first
        self.momentum = weighted(np.exp(-age / 0.45) * (1 + 1.6 * fav + 5 * msg))
        self.trend = (
            self.momentum
            * (1 + 4 * (f1 + 0.3) / (v1 + 7) + 6 * (m1 + 0.2) / (v1 + 8))
            / (2 + v) ** 0.23
        )
        self.trending = top_positive(self.trend, 60)
        # Three time scales separate rising demand from sustained popularity.
        self.stats = np.column_stack(
            [
                np.log1p(d),
                (m + 0.2) / (d + 7),
                (f + 0.4) / (d + 8),
                v / (d + 2),
                weighted(view & (self.gap > 0) & (self.gap <= 5)) / (v + 3),
                (du + 0.5) / (d + 3),
                np.log1p(du),
                (f1 + 0.5) / (du + 6),
                (m1 + 0.3) / (du + 6),
                (v6 + 0.5) / (v1 + 2),
                np.log1p(self.momentum),
                np.log1p(aggregate(age <= 1 / 24)),
                np.log1p(aggregate((t - early[i]) < 3600)),
                interest / (v + 4),
                np.log1p(weighted(msg * np.exp(-age / 2))),
                np.log1p(first - recent.clip(max=first)),
                np.log1p(last(msg)),
                weighted((age % 1 < 0.20) * decay) / (v + 3),
                buyer_mass / (d + 4),
                np.asarray(self.a.T @ np.log1p(cnt)).ravel() / (d + 4),
                np.log1p(v1 / (1 + v.mean())),
                np.log1p(m / (0.1 + m.mean())),
                np.log1p(self.trend),
            ]
        ).astype("float32")
        self.local = lru_cache(None)(self._local)
        self.personal = lru_cache(10)(self._personal)

    def _local(self, loc):
        idx = np.flatnonzero(self.loc == loc)
        return idx[top_positive(self.trend[idx], 40)]

    def _personal(self, user):
        j = np.searchsorted(self.buyers, user)
        a, b = np.searchsorted(self.u, [user, np.int64(user) + 1])
        i, t, e, gap = self.i[a:b], self.t[a:b], self.e[a:b], self.gap[a:b]
        items, inv = np.unique(i, return_inverse=True)
        n = len(items)
        ct = np.zeros((n, 3), dtype="int32")
        np.add.at(ct, (inv, e), 1)
        ordinal = np.arange(len(i))
        first = np.full(n, len(i))
        last = np.zeros(n, dtype="int32")
        np.minimum.at(first, inv, ordinal)
        np.maximum.at(last, inv, ordinal)
        dwell = np.zeros(n)
        np.maximum.at(dwell, inv, np.where((gap <= 600) & (e == 0), gap, 0))
        personal_score = np.bincount(
            inv,
            weights=np.exp((t - self.cut) / (2 * DAY)) * (1 + 2 * (e == 1) + 3 * (e == 2)),
            minlength=n,
        )
        # Count distinct browsing days per item, including multiple revisits on a single day once.
        days = np.bincount(np.unique(inv * 64 + (-t) // DAY) // 64, minlength=n)
        prior = np.r_[0, np.diff(t)]
        saved = t[e == 1]
        contact = t[e == 2]
        last_msg = contact[-1] if len(contact) else self.cut - 29 * DAY
        last_fav = saved[-1] if len(saved) else self.cut - 29 * DAY
        first_age = (self.cut - t[first]) / 3600
        last_age = (self.cut - t[last]) / 3600
        own = np.column_stack(
            [
                np.log1p(ct[:, 0]),
                np.log1p(np.maximum(0, ct[:, 0] - 1)),
                days,
                first_age,
                last_age,
                np.log1p(first_age - last_age),
                np.minimum(last_age % 24, 24 - last_age % 24),
                np.log1p(dwell),
                np.log1p(gap[last]),
                np.log1p(prior[first]),
                len(i) - last,
                (len(i) - last) / max(1, len(i)),
                (t[last] - last_msg) / 3600,
                (t[last] - last_fav) / 3600,
                e[last] == 1,
                personal_score,
                inverse_order(personal_score),
            ]
        )
        latest = (self.cut - t) < 21600
        shared = [
            len(np.unique(t // DAY)),
            (self.cut - last_msg) / 3600,
            (self.cut - last_fav) / 3600,
            len(i) / max(1, n),
            np.mean(ct[:, 0] > 1),
            np.mean(ct[:, 1] > 0),
            np.mean(ct[:, 2] > 0),
            np.sum(t >= t[-1] - 1800),
            len(items) / self.n,
            (t[-1] - t[0]) / 3600,
        ]
        recent = np.exp((t - self.cut) / (3 * DAY))
        locs = self.loc[i]
        byloc, li = np.unique(locs, return_inverse=True)
        loc_counts = np.column_stack(
            [
                np.bincount(li, weights=w, minlength=len(byloc)) / (w.sum() + 0.01)
                for w in [np.ones(len(i)), (e == 2).astype(float), (e == 1).astype(float), recent]
            ]
        )
        # Buyer-to-buyer overlap with separate paths for past contacts and favorites.
        selected = top(personal_score, 45)
        seeds = items[selected]
        weights = (np.sqrt(personal_score[selected]) / (4 + self.deg[seeds]) ** 0.42).astype(
            "float32"
        )
        weights /= max(0.0001, weights.sum())
        sub = self.a_t[seeds]

        def to_users(w):
            x = np.asarray(sub.T @ w).ravel()
            x[j] = 0
            return x * self.user_scale

        votes = to_users(weights)
        contact_votes = to_users(weights * (ct[selected, 2] > 0))
        save_votes = to_users(weights * (ct[selected, 1] > 0))

        def spread(matrix, x):
            rows = np.flatnonzero(x)
            if not len(rows):
                return np.zeros(self.n, dtype="float32")
            if len(rows) > 1200:
                rows = rows[top(x[rows], 1200)]
            return np.asarray(matrix[rows].T @ x[rows]).ravel()

        val = spread(self.a, votes)
        msg = spread(self.cm, votes)
        fav = spread(self.fm, votes)
        fast = spread(self.fast, votes)
        deep = spread(self.a, votes**1.65)
        co_msg = spread(self.cm, contact_votes)
        co_fav = spread(self.fm, save_votes)
        from_msg = spread(self.a, contact_votes)
        from_fav = spread(self.a, save_votes)
        cf = (val + 2.2 * msg + fav + 0.65 * fast + 1.3 * from_msg + 0.8 * from_fav) / (
            3 + self.deg
        ) ** 0.26
        features = np.column_stack(
            [val, msg, fav, fast, deep, co_msg, co_fav, from_msg, from_fav, cf]
        ).astype("float32")
        extras = np.unique(
            np.r_[top_positive(cf, 100), top_positive(msg + co_msg, 45), top_positive(fast, 40)]
        )
        vals = [np.log1p(self.pop), self.save, self.response, np.log1p(self.freshness)]
        prefs = [np.average(z[items], weights=personal_score) for z in vals]
        return (
            features,
            extras,
            items,
            own,
            ct,
            byloc,
            loc_counts,
            shared,
            locs[e == 2],
            prefs,
            latest.mean(),
        )

    def query(self, user, anchor, previous):
        cf, extra, items, own, ct, byloc, loc_counts, shared, contacts, prefs, ratio = (
            self.personal(user)
        )
        mix = np.r_[extra, self.trending, self.local(self.loc[anchor]), items]
        more = np.setdiff1d(mix, np.r_[previous, anchor, items[ct[:, 2] > 0]])
        pool = np.r_[previous, more]
        n = len(pool)
        z = np.searchsorted(items, pool)
        seen = z < len(items)
        seen[seen] = items[z[seen]] == pool[seen]
        person = np.full((n, own.shape[1]), np.nan, dtype="float32")
        person[seen] = own[z[seen]]
        iloc = self.loc[pool]
        j = np.searchsorted(byloc, iloc)
        good = j < len(byloc)
        good[good] = byloc[j[good]] == iloc[good]
        geo = np.zeros((n, 4), dtype="float32")
        geo[good] = loc_counts[j[good]]
        coloc = iloc == contacts[-1] if len(contacts) else np.zeros(n)
        vals = [
            np.log1p(self.pop[pool]),
            self.save[pool],
            self.response[pool],
            np.log1p(self.freshness[pool]),
        ]
        personal_match = [abs(z - p) for z, p in zip(vals, prefs)]
        a = np.searchsorted(items, anchor)
        anchor_context = [ratio, np.log1p(self.pop[anchor]), own[a, 4], own[a, 7], self.market]
        s = cf[pool]
        local_rank = inverse_order(self.trend[pool] * (iloc == self.loc[anchor]))
        x = np.column_stack(
            [
                s,
                inverse_order(s[:, 9]),
                inverse_order(s[:, 0]),
                inverse_order(s[:, 1]),
                self.stats[pool],
                inverse_order(self.trend[pool]),
                local_rank,
                person,
                coloc,
                geo,
                good,
                np.broadcast_to(shared, (n, len(shared))),
                *personal_match,
                np.broadcast_to(anchor_context, (n, len(anchor_context))),
            ]
        )
        assert x.shape == (n, len(SIGNALS)), (x.shape, len(SIGNALS))
        return pool, x.astype("float32")
