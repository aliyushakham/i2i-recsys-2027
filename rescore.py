"""Reproduce the original top 100, then add strong full-pool and session candidates."""

import numpy as np
from upgrade import enrich, NAMES, ALL, SHORT, load_context
from rerank import load, initial_top
from bridge import BRIDGE

PREVIOUS = [
    "screen_raw",
    "contact_raw",
    "order_raw",
    "global_raw",
    "combined",
    "initial_rank",
    "full_rank",
    "origin_rank",
    "global_z",
    "old_margin",
    "max_origin",
    "model_disagreement",
]
SELECTED = (
    "category region own_priority_rank real_rank real_peak own_last_hr own_day_gap own_distinct_days "
    "own_returns real_after_count real_since_save real_session_end personal_dwell_sum real_time_share "
    "place_outside place_contacts loc_message loc_recent user_message_rate user_repeat_rate "
    "all_contact_rate all_items all_contact_market contact_after_save contact_after_return "
    "contact_direct group_user_items group_user_messages user_anchor_age market_ctr "
    "user_last_contact_hr loc_match time_from_last_contact item_recent_traffic item_age_hours "
    "relative_activity contact_velocity interest_mix contact_per_active messages3 "
    "audience_fast fresh_contacts audience_focused views_per_buyer recent_user_rate "
    "rank_anchor_near rank_profile_contact profile_messages profile_votes seed_co_contact "
    "cf_rank message_rank buyer_vote_rank buyer_contact_rank latent_rank latent_profile "
    "broad_support agreement strength_own_priority trend_rank"
).split()
COLUMNS = PREVIOUS + BRIDGE + SELECTED
SUB = [NAMES.index(v) for v in SELECTED]
assert len(COLUMNS) == len(set(COLUMNS))


def models(folder):
    return load(folder) + load_context(folder, pair=False)


def make_scores(cache, d, v, ensemble, parts=None):
    screen, contact, order, global_m = ensemble
    for qs, off, items, y, r, x, meta in enrich(cache, d, v, parts):
        part = meta.part.iloc[0]
        dest = cache / f"scores{d}/{part}.npz"
        if dest.exists():
            continue
        dest.parent.mkdir(exist_ok=True)
        with np.load(cache / f"walk{d}/{part}.npz") as f:
            assert np.array_equal(qs, f["qids"])
            ids = f["items"]
            ends = f["offsets"]
            bridge = f["X"]
        s = screen.predict(x[:, SHORT], raw_score=True, num_threads=2)
        b = global_m.predict(x, raw_score=True, num_threads=2)
        old = initial_top(items, off, s)
        main = []
        for j, k in enumerate(old):
            a, h = off[j : j + 2]
            extra = a + np.lexsort((items[a:h], -b[a:h]))[:100]
            main.append(np.r_[k, extra[~np.isin(extra, k)][:35]])
        chosen = np.concatenate(main)
        p, o = np.zeros((2, len(items)))
        if len(chosen):
            mat = x[chosen, : len(ALL)]
            p[chosen] = contact.predict(mat, raw_score=True, num_threads=2)
            o[chosen] = order.predict(mat, num_threads=2)
        rows = []
        labels = []
        pool = []
        old_count = []
        full = []
        found = []
        for j, (k, g) in enumerate(zip(old, main)):
            a, h = off[j : j + 2]
            u, z = ends[j : j + 2]
            assert np.array_equal(ids[u : u + h - a], items[a:h])
            score = bridge[u + h - a : z]
            # Reserve slots for both co-contact and general similarity.
            extra = (
                u
                + h
                - a
                + np.argsort(
                    -(score[:, 30] + 0.8 * score[:, 31] + 0.25 * score[:, 32]),
                    kind="stable",
                )[:65]
            )
            keep = np.r_[u + g - a, extra]
            ix = ids[keep]
            mat = np.full((len(ix), len(COLUMNS)), np.nan, dtype="float32")
            mat[:, len(PREVIOUS) : len(PREVIOUS) + len(BRIDGE)] = bridge[keep]
            mat[: len(g), -len(SUB) :] = x[g][:, SUB]
            if len(g):
                mat[len(g) :, -len(SUB) : -len(SUB) + 2] = x[g[0], SUB[:2]]

                def norm(raw):
                    best = np.sort(raw[k])[-30:]
                    return (raw[g] - best.mean()) / max(best.std(), 0.05)

                zscores = np.column_stack([norm(raw) for raw in [s, p, o, b]])
                fused = zscores @ [0.025, 0.10, 0.125, 0.75]
                mat[: len(g), : len(PREVIOUS)] = np.column_stack(
                    [
                        s[g],
                        p[g],
                        o[g],
                        b[g],
                        fused,
                        1 / (1 + np.searchsorted(np.sort(-s[a:h]), -s[g])),
                        1 / (1 + np.searchsorted(np.sort(-b[a:h]), -b[g])),
                        1 / (1 + np.searchsorted(np.sort(-fused), -fused)),
                        zscores[:, 3],
                        fused - fused.max(),
                        np.full(len(g), fused.max()),
                        zscores.std(axis=1),
                    ]
                )
            truth = meta.truth.iloc[j]
            labels.append(np.isin(ix, truth))
            rows.append(mat)
            pool.append(ix)
            old_count.append(len(k))
            full.append(len(g))
            found.append(np.isin(ids[u:z], truth).sum())
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            X=np.concatenate(rows),
            qids=qs,
            user=meta.user_id.to_numpy(),
            items=np.concatenate(pool),
            y=np.concatenate(labels),
            r=r,
            offsets=np.r_[0, np.cumsum(list(map(len, pool)))],
            n0=old_count,
            n1=full,
            found=found,
        )
        tmp.replace(dest)
