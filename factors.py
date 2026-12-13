"""Regularized user-item spectral factors and historical dwell-time features."""

from functools import lru_cache

import numpy as np
from retrieval import DAY, top_positive
from scipy.sparse import csr_matrix

EXTRA = (
    "latent_anchor latent_profile latent_recent latent_contact latent_dot latent_retrieval latent_rank "
    "personal_dwell_max personal_dwell_sum personal_long_views personal_last_dwell "
    "item_dwell item_long_fraction item_contact_prior item_favorite_prior item_day_traffic "
    "item_recent_contacts item_recent_traffic item_age_hours activity_hours "
    "loc_match own_frequency own_fav_count own_age_hours own_delay_from_anchor "
    "past_contact_count viewed_before_contact latest_contact_gap own_recent_rank "
    "affinity_previous_item affinity_next_item"
).split()


class Factors:
    def __init__(self, u, i, t, e, loc, cut, parameters=None):
        self.u, self.i, self.t, self.e, self.loc, self.cut = u, i, t, e, loc, cut
        n = len(loc)
        age = (cut - t) / DAY
        if parameters is not None:
            from spectral import apply, matrix

            a, idx, deg = matrix(u, i, t, e, n, cut)
            with np.load(parameters) as saved:
                active_vec = apply(a, saved)
            self.vec = np.zeros((n, active_vec.shape[1]), dtype="float32")
            self.vec[idx] = active_vec
            active = deg >= 2
            self.active = idx
        else:
            users, ui = np.unique(u, return_inverse=True)
            age = (cut - t) / DAY
            val = np.exp(-age / 28) * (1 + 0.9 * (e == 1) + 1.4 * (e == 2))
            mat = csr_matrix((val.astype("float32"), (ui, i)), shape=(len(users), n))
            mat.data = np.log1p(mat.data)
            deg = np.asarray((mat != 0).sum(axis=0)).ravel()
            active = deg >= 2
            a = mat[:, active].tocsr()
            norm_user = np.asarray(a.multiply(a).sum(axis=1)).ravel()
            a = a.multiply((3.0 + norm_user[:, None]) ** -0.46).tocsr()
            a = a.multiply((5.0 + deg[active]) ** -0.37).tocsr().astype("float64")
            d = min(64, int(active.sum()), a.shape[0])
            self.vec = np.zeros((n, d), dtype="float32")
            self.active = np.flatnonzero(active)
            if d:
                # Subspace iteration for the regularized user-item Gram matrix.
                rng = np.random.default_rng(413)
                y = np.linalg.qr(rng.normal(size=(a.shape[1], d)), mode="reduced")[0]
                at = a.T.tocsr()
                for step in range(5):
                    y = np.linalg.qr(at @ (a @ y), mode="reduced")[0]
                proj = a @ y
                values, vectors = np.linalg.eigh(proj.T @ proj)
                y = (y @ vectors) * np.maximum(values, 1.0e-9) ** 0.35
                self.vec[active] = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.0e-7)
        self.strength = (deg / (deg + 4.0)).astype("float32")
        self.live_vec = np.ascontiguousarray(self.vec[active])
        self.v = np.bincount(i[e == 0], minlength=n)
        self.f = np.bincount(i[e == 1], minlength=n)
        self.m = np.bincount(i[e == 2], minlength=n)
        self.v1 = np.bincount(i[(e == 0) & (age <= 1)], minlength=n)
        self.m3 = np.bincount(i[(e == 2) & (age <= 3)], minlength=n)
        self.v3 = np.bincount(i[(e == 0) & (age <= 3)], minlength=n)
        self.last = np.full(n, cut - 29 * DAY, dtype="int32")
        np.maximum.at(self.last, i, t)
        self.first = np.full(n, cut, dtype="int32")
        np.minimum.at(self.first, i, t)
        # Right-censored last event receives no dwell observation.
        self.gap = np.zeros(len(t), dtype="float32")
        if len(t) > 1:
            raw = np.diff(t)
            legal = (u[1:] == u[:-1]) & (raw <= 900) & (raw > 0) & (e[:-1] == 0)
            self.gap[:-1] = np.where(legal, raw, 0)
        self.dwell_sum = np.bincount(i, weights=np.log1p(self.gap), minlength=n)
        self.dwell_long = np.bincount(i[self.gap >= 30], minlength=n)
        self.own = lru_cache(1024)(self._own)

    def _own(self, user):
        a, b = np.searchsorted(self.u, [user, np.int64(user) + 1])
        i, t, e, gap = self.i[a:b], self.t[a:b], self.e[a:b], self.gap[a:b]
        items, inv = np.unique(i, return_inverse=True)
        n = len(items)
        ct = np.zeros((n, 3), dtype="int32")
        np.add.at(ct, (inv, e), 1)
        last = np.full(n, self.cut - 29 * DAY, dtype="int32")
        np.maximum.at(last, inv, t)
        dw = np.zeros(n)
        np.maximum.at(dw, inv, gap)
        total = np.bincount(inv, weights=gap, minlength=n)
        lg = np.bincount(inv, weights=gap >= 30, minlength=n)
        latest = np.zeros(n)
        latest[inv] = gap
        mt = t[e == 2]

        def agg(weight):
            vec = weight @ self.vec[items]
            return vec / max(np.linalg.norm(vec), 1.0e-7)

        if len(i):
            weights = np.bincount(
                inv,
                weights=np.exp((t - self.cut) / (4 * DAY)) * (1 + 1.6 * (e == 1) + 1.9 * (e == 2)),
                minlength=n,
            )
            broad = agg(np.sqrt(weights) * self.strength[items])
            recent = agg(np.exp((last - self.cut) / 18000) * np.minimum(4, 1 + ct[:, 1] + ct[:, 2]))
            contact = agg(
                np.bincount(
                    inv[e == 2], weights=np.exp((t[e == 2] - self.cut) / (5 * DAY)), minlength=n
                )
            )
        else:
            broad = recent = contact = np.zeros(self.vec.shape[1])
        return (
            i,
            t,
            items,
            ct,
            last,
            dw,
            total,
            lg,
            latest,
            mt,
            np.column_stack((broad, recent, contact)).astype("float32"),
        )

    def query(self, user, anchor, at, existing):
        i, t, own, ct, last, dw, total, lg, latest, mt, profile = self.own(user)
        vec = self.vec[anchor]
        q = np.ascontiguousarray(np.column_stack((vec, profile)))
        sim = np.round(self.live_vec @ q, 6)
        idx = self.active
        raw = 0.32 * sim[:, 0] + 0.39 * sim[:, 1] + 0.22 * sim[:, 2] + 0.16 * sim[:, 3]
        weighted = (
            (np.maximum(raw, 0) ** 3)
            * self.strength[idx]
            * (0.5 + np.log1p(self.v3[idx] + 4 * self.m3[idx]) * 0.22)
        )
        extra = np.unique(
            np.r_[
                idx[top_positive(weighted, 80)],
                idx[top_positive(sim[:, 0] * self.strength[idx], 35)],
            ]
        )
        extra = np.setdiff1d(extra, np.r_[existing, anchor, own[ct[:, 2] > 0]])
        pool = np.r_[existing, extra]
        k = len(pool)
        # Matrix-vector product is repeated only on the small candidate pool.
        s = np.round(self.vec[pool] @ q, 6)
        mix = s @ np.array([0.32, 0.39, 0.22, 0.16], dtype="float32")
        ret = (
            np.maximum(mix, 0) ** 3
            * self.strength[pool]
            * (0.5 + np.log1p(self.v3[pool] + 4 * self.m3[pool]) * 0.22)
        )
        personal = np.zeros((k, 10), dtype="float32")
        personal[:, 6] = 29 * 24
        z = np.searchsorted(own, pool)
        ok = z < len(own)
        ok[ok] = own[z[ok]] == pool[ok]
        j = z[ok]
        personal[ok, :] = np.column_stack(
            (
                np.log1p(dw[j]),
                np.log1p(total[j]),
                np.log1p(lg[j]),
                np.log1p(latest[j]),
                np.log1p(ct[j, 0]),
                np.log1p(ct[j, 1]),
                (self.cut - last[j]) / 3600,
                (last[j] - at) / 3600,
                (last[j] < mt[-1]) if len(mt) else np.zeros(len(j)),
                1 / (1 + np.searchsorted(np.sort(-last), -last[j])),
            )
        )
        p = np.searchsorted(t, at)
        prev = i[max(0, p - 1)] if len(i) else anchor
        nxt = i[min(len(i) - 1, np.searchsorted(t, at, side="right"))] if len(i) else anchor
        feats = [
            *s.T,
            mix,
            ret,
            np.where(ret > 0, 1 / (1 + np.searchsorted(np.sort(-ret), -ret)), 0),
            *personal[:, :4].T,
            self.dwell_sum[pool] / (4 + self.v[pool]),
            self.dwell_long[pool] / (4 + self.v[pool]),
            (self.m[pool] + 0.3) / (self.v[pool] + 10),
            (self.f[pool] + 0.5) / (self.v[pool] + 10),
            np.log1p(self.v1[pool]),
            np.log1p(self.m3[pool]),
            np.log1p(self.v3[pool]),
            (self.cut - self.first[pool]) / 3600,
            (self.cut - self.last[pool]) / 3600,
            self.loc[pool] == self.loc[anchor],
            *personal[:, 4:8].T,
            np.full(k, np.log1p(len(mt))),
            personal[:, 8],
            np.full(k, (self.cut - mt[-1]) / 3600 if len(mt) else 29 * 24),
            personal[:, 9],
            self.vec[pool] @ self.vec[prev],
            self.vec[pool] @ self.vec[nxt],
        ]
        return pool, np.column_stack(feats).astype("float32")
