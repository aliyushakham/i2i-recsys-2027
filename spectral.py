"""Portable parameters for the spectral item encoder at a fixed catalogue snapshot."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix


def matrix(u, i, t, e, n, cut):
    # Unique buyer-item pairs in canonical order, with explicit CSR row and column maps.
    if not len(u):
        return csr_matrix((0, 0), dtype="float64"), np.empty(0, dtype=int), np.zeros(n, dtype=int)
    order = np.lexsort((e, t, i, u))
    us = u[order]
    it = i[order]
    starts = np.r_[0, np.flatnonzero((us[1:] != us[:-1]) | (it[1:] != it[:-1])) + 1]
    cols = it[starts]
    buyers = us[starts]
    rows = np.r_[0, np.cumsum(buyers[1:] != buyers[:-1])]
    val = np.exp((t[order].astype("float64") - cut) / (28 * 86400)) * (
        1 + 0.9 * (e[order] == 1) + 1.4 * (e[order] == 2)
    )
    weights = np.log1p(np.add.reduceat(val, starts))
    deg = np.bincount(cols, minlength=n)
    active = np.flatnonzero(deg >= 2)
    keep = deg[cols] >= 2
    nr = int(rows[-1]) + 1
    rows = rows[keep]
    cols = cols[keep]
    weights = weights[keep]
    norm = np.bincount(rows, weights=weights**2, minlength=nr)
    weights *= ((3 + norm[rows]) ** -0.46) * ((5 + deg[cols]) ** -0.37)
    indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=nr))]
    a = csr_matrix((weights, np.searchsorted(active, cols), indptr), shape=(nr, len(active)))
    return a, active, deg


def fit(a):
    d = min(64, *a.shape)
    if not d:
        return {"vectors": np.zeros((a.shape[1], d), dtype="float32")}
    rng = np.random.default_rng(413)
    raw = rng.normal(size=(a.shape[1], d))
    y, r = np.linalg.qr(raw, mode="reduced")
    triangular = [r]
    at = a.T.tocsr()
    for _ in range(5):
        y, r = np.linalg.qr(at @ (a @ y), mode="reduced")
        triangular.append(r)
    proj = a @ y
    values, axes = np.linalg.eigh(proj.T @ proj)
    last = axes * np.maximum(values, 1.0e-9) ** 0.35
    vectors = y @ last
    vectors = (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.0e-7)).astype(
        "float32"
    )
    if a.shape[1] < 4 * d or any(np.linalg.cond(r) > 1.0e6 for r in triangular):
        return {"vectors": vectors}
    inverses = [solve_triangular(r, np.eye(d), check_finite=False) for r in triangular]
    # Two powers per block keep the small change-of-basis matrices well conditioned.
    return {
        "first": inverses[0] @ inverses[1] @ inverses[2],
        "second": inverses[3] @ inverses[4],
        "last": inverses[5] @ last,
    }


def apply(a, params):
    if "vectors" in params:
        return params["vectors"]
    raw = np.random.default_rng(413).normal(size=(a.shape[1], params["first"].shape[0]))
    at = a.T.tocsr()

    def power(x):
        return at @ (a @ x)

    y = power(power(raw)) @ params["first"]
    y = power(power(y)) @ params["second"]
    y = power(y) @ params["last"]
    return (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.0e-7)).astype("float32")


def group_name(group):
    return f"{group[0]}_{group[1]}.npz"
