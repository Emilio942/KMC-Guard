"""Kirszbraun-McShane Certificates (KMC), 3-Way Minimax-Regret Gating,
Sequential Target-Switch Auditing, Active Prior Falsification, and
Anisotropic Active-Subspace Certificates.

Conventions match src/gates.py:
- X_ref: (n_ref, d), Y_ref: (n_ref, m), X: (n, d)
- F, S: (n, m) predictions of expert f and static fallback s
- Utility u(e) = exp(-alpha * e), Advantage Delta = E[(u(e) - u(e_s)) * g] - lam * check_rate
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# 1. Data-driven Lipschitz & Noise Estimation (from labelled D_ref ONLY)
# ---------------------------------------------------------------------------

def estimate_lipschitz_ref(
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    mode: str = "max_pair",
    q: float = 0.99,
    k: int = 10,
    inflate: float = 1.0,
    min_dist: float = 1e-6,
    max_pairs: int = 2000,
    seed: int = 0,
) -> float:
    """Estimate target Lipschitz constant L_y strictly from labelled calibration data.

    Modes:
      - 'max_pair': max_{i != j} ||Y_i - Y_j|| / ||X_i - X_j|| (exact lower bound if noiseless)
      - 'knn_quantile': q-quantile of slopes among k nearest neighbours (robust to noise)
      - 'pair_quantile': q-quantile of all pairwise slopes (with min_dist filter)
    """
    X_ref = np.asarray(X_ref, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)
    if Y_ref.ndim == 1:
        Y_ref = Y_ref[:, None]
    n = len(X_ref)
    if n > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, max_pairs, replace=False)
        X_ref, Y_ref = X_ref[idx], Y_ref[idx]
        n = max_pairs

    dx = cdist(X_ref, X_ref, metric="euclidean")
    dy = cdist(Y_ref, Y_ref, metric="euclidean")

    if mode == "max_pair":
        mask = dx > min_dist
        if not np.any(mask):
            return 1.0
        L = float(np.max(dy[mask] / dx[mask]))
        return L * inflate

    if mode == "pair_quantile":
        mask = dx > min_dist
        if not np.any(mask):
            return 1.0
        L = float(np.quantile(dy[mask] / dx[mask], q))
        return L * inflate

    if mode == "knn_quantile":
        np.fill_diagonal(dx, np.inf)
        kk = min(k, n - 1)
        nn_idx = np.argpartition(dx, kk, axis=1)[:, :kk]
        rows = np.arange(n)[:, None]
        d_loc = dx[rows, nn_idx]
        y_loc = dy[rows, nn_idx]
        valid = d_loc > min_dist
        if not np.any(valid):
            return 1.0
        slopes = y_loc[valid] / d_loc[valid]
        L = float(np.quantile(slopes, q))
        return L * inflate

    raise ValueError(f"Unknown mode: {mode}")


def estimate_noise_sigma_ref(
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    k: int = 5,
    max_n: int = 2000,
    seed: int = 0,
) -> float:
    """Estimate additive label noise std from 1-NN / k-NN local residual differences."""
    X_ref = np.asarray(X_ref, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)
    if Y_ref.ndim == 1:
        Y_ref = Y_ref[:, None]
    n = len(X_ref)
    if n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, max_n, replace=False)
        X_ref, Y_ref = X_ref[idx], Y_ref[idx]
        n = max_n
    dx = cdist(X_ref, X_ref, metric="euclidean")
    np.fill_diagonal(dx, np.inf)
    kk = min(k, n - 1)
    nn_idx = np.argpartition(dx, kk, axis=1)[:, :kk]
    # Leave-one-out k-NN prediction error: E[||Y_i - mean(Y_nn)||^2] ~ (1 + 1/k) * m * sigma^2
    Y_hat = Y_ref[nn_idx].mean(axis=1)
    resid = np.linalg.norm(Y_ref - Y_hat, axis=1)
    # Robust MAD-like estimate using median / 0.6745 for 1D, or RMS scaled
    m = Y_ref.shape[1]
    sigma_sq = float(np.median(resid ** 2)) / (max(1.0 + 1.0 / kk, 1.0) * max(m * 0.4549, 1e-6))
    return float(np.sqrt(max(sigma_sq, 0.0)))


def active_subspace_basis(J_ref: np.ndarray, rank: int | None = None, energy: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """Compute orthonormal basis V (d, r) of the expert's active subspace from Jacobians J_ref (n, m, d).

    Returns (V, evals_desc) where columns of V span the top-r eigenvectors of E[J^T J].
    """
    J_ref = np.asarray(J_ref, dtype=float)
    if J_ref.ndim == 2:
        J_ref = J_ref[:, None, :]
    n, m, d = J_ref.shape
    M = np.einsum("nmi,nmj->ij", J_ref, J_ref) / max(n, 1)
    evals, evecs = np.linalg.eigh(M)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    if rank is None:
        tot = float(evals.sum())
        if tot <= 1e-15:
            r = d
        else:
            csum = np.cumsum(evals) / tot
            r = int(np.searchsorted(csum, energy) + 1)
            r = max(1, min(r, d))
    else:
        r = max(1, min(int(rank), d))
    return evecs[:, :r], evals


def pairwise_aniso_radius(
    X: np.ndarray,
    X_ref: np.ndarray,
    L_y: float,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute Lipschitz radius matrix R (n, n_ref) = L_par * ||P_V(x - x_i)|| + L_perp * ||P_{V^perp}(x - x_i)||.

    If V is None, uses isotropic Euclidean R = L_y * ||x - x_i||_2.
    """
    X = np.asarray(X, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    if V is None:
        return L_y * cdist(X, X_ref, metric="euclidean")
    if L_perp is None:
        L_perp = 0.0
    # Project onto active subspace V (d, r) and orthogonal complement
    Xp = X @ V
    Xrp = X_ref @ V
    d_par = cdist(Xp, Xrp, metric="euclidean")
    if L_perp <= 0.0:
        return L_y * d_par
    # Orthogonal component: X_orth = X - Xp @ V.T
    Xo = X - Xp @ V.T
    Xro = X_ref - Xrp @ V.T
    d_perp = cdist(Xo, Xro, metric="euclidean")
    return L_y * d_par + L_perp * d_perp


# ---------------------------------------------------------------------------
# 2. Exact Kirszbraun-McShane Certificates (m = 1 exact, m > 1 multi-ball)
# ---------------------------------------------------------------------------

def kmc_interval_1d(
    X: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact McShane-Whitney feasible target interval [y_lo(x), y_hi(x)] for m=1.

    Chunked over query batches of size `batch_size` so peak RAM is O(batch_size * n_ref)
    instead of O(n * n_ref) — bit-for-bit identical while scaling to n >= 100,000.

    Returns (y_lo, y_hi, inconsistent_mask).
    If L_y is infinite, returns (-inf, +inf, False).
    If noise or underestimated L_y causes y_lo > y_hi at a point, falls back to the
    tightest 1-NN interval at that point and marks inconsistent_mask=True.
    """
    X = np.asarray(X, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    n = len(X)
    if not np.isfinite(L_y):
        return np.full(n, -np.inf), np.full(n, np.inf), np.zeros(n, dtype=bool)
    y_ref = np.asarray(Y_ref, dtype=float).ravel()

    y_lo = np.empty(n, dtype=float)
    y_hi = np.empty(n, dtype=float)
    inconsistent = np.zeros(n, dtype=bool)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        R_b = pairwise_aniso_radius(X[start:end], X_ref, L_y, V=V, L_perp=L_perp) + sigma
        lo_b = np.max(y_ref[None, :] - R_b, axis=1)
        hi_b = np.min(y_ref[None, :] + R_b, axis=1)
        inc_b = lo_b > hi_b
        if np.any(inc_b):
            nn = np.argmin(R_b[inc_b], axis=1)
            r_nn = R_b[inc_b, nn]
            y_nn = y_ref[nn]
            lo_b[inc_b] = y_nn - r_nn
            hi_b[inc_b] = y_nn + r_nn
        y_lo[start:end] = lo_b
        y_hi[start:end] = hi_b
        inconsistent[start:end] = inc_b

    return y_lo, y_hi, inconsistent


def kmc_error_bound_1d(
    F: np.ndarray,
    X: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
) -> np.ndarray:
    """Exact worst-case error KMC(x) = sup_{z in [y_lo, y_hi]} |f(x) - z| for m=1."""
    f = np.asarray(F, dtype=float).ravel()
    y_lo, y_hi, _ = kmc_interval_1d(X, X_ref, Y_ref, L_y, sigma=sigma, V=V, L_perp=L_perp)
    if not np.isfinite(L_y):
        return np.full(len(f), np.inf)
    return np.maximum(np.abs(f - y_lo), np.abs(f - y_hi))


def certificate_hierarchy_1d(
    F: np.ndarray,
    X: np.ndarray,
    X_ref: np.ndarray,
    F_ref: np.ndarray,
    Y_ref: np.ndarray,
    path_sup_fn,
    L_y: float,
) -> dict[str, np.ndarray]:
    """Compute all 4 levels of the provable certificate tightness hierarchy (Theorem 3'):
      KMC(x) <= SecC_all(x) <= SecC_1NN(x) <= SecF_1NN(x) <= LLC(x).
    """
    f = np.asarray(F, dtype=float).ravel()
    f_ref = np.asarray(F_ref, dtype=float).ravel()
    y_ref = np.asarray(Y_ref, dtype=float).ravel()
    e_ref = np.abs(f_ref - y_ref)

    if not np.isfinite(L_y):
        inf = np.full(len(f), np.inf)
        return dict(kmc=inf, sec_all=inf, sec_1nn=inf, sec_f_1nn=inf, llc=inf)

    D = cdist(X, X_ref, metric="euclidean")
    R = L_y * D
    # Level 1: exact KMC
    y_lo = np.max(y_ref[None, :] - R, axis=1)
    y_hi = np.min(y_ref[None, :] + R, axis=1)
    bad = y_lo > y_hi
    if np.any(bad):
        nn_b = np.argmin(D[bad], axis=1)
        y_lo[bad] = y_ref[nn_b] - R[bad, nn_b]
        y_hi[bad] = y_ref[nn_b] + R[bad, nn_b]
    kmc = np.maximum(np.abs(f - y_lo), np.abs(f - y_hi))

    # Level 2: min_i (|f(x) - Y_i| + L_y ||x - X_i||)
    sec_all = np.min(np.abs(f[:, None] - y_ref[None, :]) + R, axis=1)

    # Level 3: 1-NN |f(x) - Y_{i*}| + L_y ||x - X_{i*}||
    nn = np.argmin(D, axis=1)
    d_nn = D[np.arange(len(f)), nn]
    sec_1nn = np.abs(f - y_ref[nn]) + L_y * d_nn

    # Level 4a: e(X_{i*}) + |f(x) - f(X_{i*})| + L_y ||x - X_{i*}||
    sec_f_1nn = e_ref[nn] + np.abs(f - f_ref[nn]) + L_y * d_nn

    # Level 4b: LLC = e(X_{i*}) + (sup_{[X_{i*}, x]} ||grad f|| + L_y) ||x - X_{i*}||
    ksup = path_sup_fn(X, X_ref[nn])
    llc_val = e_ref[nn] + (ksup + L_y) * np.maximum(d_nn, 1e-12)

    return dict(kmc=kmc, sec_all=sec_all, sec_1nn=sec_1nn, sec_f_1nn=sec_f_1nn, llc=llc_val)


# ---------------------------------------------------------------------------
# 3. Exact M+/M- Utility-Advantage Extrema & 3-Way Minimax-Regret Gate
# ---------------------------------------------------------------------------

def advantage_extrema_1d(
    F: np.ndarray,
    S: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact M+(x) = sup_{z in [y_lo, y_hi]} delta(x; z) and M-(x) = inf delta(x; z) for m=1.

    Uses the proved 4-point theorem: extrema of delta(z) = exp(-a|f-z|) - exp(-a|s-z|)
    on [y_lo, y_hi] occur strictly in {y_lo, y_hi} U ({f, s} cap [y_lo, y_hi]).
    """
    f = np.asarray(F, dtype=float).ravel()
    s = np.asarray(S, dtype=float).ravel()
    n = len(f)

    # Handle infinite intervals cleanly: global max is at z=f, global min at z=s
    inf_mask = (~np.isfinite(y_lo)) | (~np.isfinite(y_hi))
    M_plus = np.empty(n, dtype=float)
    M_minus = np.empty(n, dtype=float)

    if np.any(inf_mask):
        diff = np.abs(f[inf_mask] - s[inf_mask])
        gmax = 1.0 - np.exp(-alpha * diff)
        M_plus[inf_mask] = gmax
        M_minus[inf_mask] = -gmax

    fin = ~inf_mask
    if np.any(fin):
        ff, ss, lo, hi = f[fin], s[fin], y_lo[fin], y_hi[fin]
        # Candidate points clamped to [lo, hi]: lo, hi, clip(f, lo, hi), clip(s, lo, hi)
        c0 = lo
        c1 = hi
        c2 = np.clip(ff, lo, hi)
        c3 = np.clip(ss, lo, hi)
        C = np.stack([c0, c1, c2, c3], axis=1)  # (k, 4)
        D = np.exp(-alpha * np.abs(ff[:, None] - C)) - np.exp(-alpha * np.abs(ss[:, None] - C))
        M_plus[fin] = np.max(D, axis=1)
        M_minus[fin] = np.min(D, axis=1)

    return M_plus, M_minus


def _ball_extrema_nd_single(
    F: np.ndarray,
    S: np.ndarray,
    C: np.ndarray,
    R: np.ndarray,
    alpha: float,
    n_angles: int = 144,
    certified_outer: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Certified outer bounds M+(x), M-(x) over balls B(C_j, R_j) in R^m via the 1D-circle reduction theorem.

    Fixes discretization soundness loophole:
      1. Always includes the exact critical angles {0, pi, theta_s, theta_s + pi} in addition
         to the uniform circle grid of spacing dtheta = 2*pi / n_angles.
      2. When certified_outer=True (default), applies the exact chord-distance triangle-inequality
         margin delta_arc = 2 * R * sin(dtheta / 4): every point z on the circle lies within
         distance <= delta_arc of a grid point z_k, so:
           M+ <= max_k [exp(-alpha * max(d_{f,k} - delta_arc, 0)) - exp(-alpha * (d_{s,k} + delta_arc))]
           M- >= min_k [exp(-alpha * (d_{f,k} + delta_arc)) - exp(-alpha * max(d_{s,k} - delta_arc, 0))]
         guaranteeing 100% sound outer bounds for ALL m >= 2 and ALL alpha * R > 0!

    F, S, C: (n, m); R: (n,).
    """
    n, m = F.shape
    M_plus = np.empty(n, dtype=float)
    M_minus = np.empty(n, dtype=float)

    inf_mask = ~np.isfinite(R)
    if np.any(inf_mask):
        diff = np.linalg.norm(F[inf_mask] - S[inf_mask], axis=1)
        gmax = 1.0 - np.exp(-alpha * diff)
        M_plus[inf_mask] = gmax
        M_minus[inf_mask] = -gmax

    fin = ~inf_mask
    if not np.any(fin):
        return M_plus, M_minus

    ff, ss, cc, rr = F[fin], S[fin], C[fin], np.maximum(R[fin], 0.0)
    nf = len(ff)
    v1 = ff - cc
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    e0 = np.zeros((1, m)); e0[0, 0] = 1.0
    u1 = np.where(n1 > 1e-12, v1 / np.maximum(n1, 1e-12), e0)

    v2 = (ss - cc) - np.sum((ss - cc) * u1, axis=1, keepdims=True) * u1
    n2 = np.linalg.norm(v2, axis=1, keepdims=True)
    u2 = np.where(n2 > 1e-12, v2 / np.maximum(n2, 1e-12), 0.0)

    # Uniform grid on [0, 2*pi)
    dtheta = 2.0 * np.pi / max(int(n_angles), 8)
    th_grid = np.linspace(0.0, 2.0 * np.pi, max(int(n_angles), 8), endpoint=False)
    cos_g = np.cos(th_grid)[None, :, None]  # (1, A, 1)
    sin_g = np.sin(th_grid)[None, :, None]

    circ = cc[:, None, :] + rr[:, None, None] * (cos_g * u1[:, None, :] + sin_g * u2[:, None, :])
    df = np.linalg.norm(ff[:, None, :] - circ, axis=-1)  # (nf, A)
    ds = np.linalg.norm(ss[:, None, :] - circ, axis=-1)

    if certified_outer:
        # Exact chord half-width to nearest uniform grid point on circle of radius R
        delta_arc = (2.0 * rr * np.sin(dtheta / 4.0))[:, None]  # (nf, 1)
        mp_grid = np.max(
            np.exp(-alpha * np.maximum(df - delta_arc, 0.0)) - np.exp(-alpha * (ds + delta_arc)),
            axis=1,
        )
        mm_grid = np.min(
            np.exp(-alpha * (df + delta_arc)) - np.exp(-alpha * np.maximum(ds - delta_arc, 0.0)),
            axis=1,
        )
        # Clamp by universal global bounds +-(1 - exp(-alpha*||f-s||))
        d_fs_all = np.linalg.norm(ff - ss, axis=1)
        g_lim = 1.0 - np.exp(-alpha * d_fs_all)
        mp = np.minimum(mp_grid, g_lim)
        mm = np.maximum(mm_grid, -g_lim)
    else:
        vals = np.exp(-alpha * df) - np.exp(-alpha * ds)
        mp = np.max(vals, axis=1)
        mm = np.min(vals, axis=1)

    # Also evaluate exact critical angles theta_s and theta_s + pi (direction of s - c)
    s_u1 = np.sum((ss - cc) * u1, axis=1)
    s_u2 = np.sum((ss - cc) * u2, axis=1)
    th_s = np.arctan2(s_u2, s_u1)
    for ang in (th_s, th_s + np.pi):
        z_pt = cc + rr[:, None] * (np.cos(ang)[:, None] * u1 + np.sin(ang)[:, None] * u2)
        v_pt = np.exp(-alpha * np.linalg.norm(ff - z_pt, axis=1)) - np.exp(-alpha * np.linalg.norm(ss - z_pt, axis=1))
        mp = np.maximum(mp, v_pt)
        mm = np.minimum(mm, v_pt)

    # Interior cusps z = f (if in ball) and z = s (if in ball)
    f_in = n1.ravel() <= rr + 1e-12
    if np.any(f_in):
        d_fs = np.linalg.norm(ff[f_in] - ss[f_in], axis=1)
        mp[f_in] = np.maximum(mp[f_in], 1.0 - np.exp(-alpha * d_fs))
    s_in = np.linalg.norm(ss - cc, axis=1) <= rr + 1e-12
    if np.any(s_in):
        d_fs = np.linalg.norm(ff[s_in] - ss[s_in], axis=1)
        mm[s_in] = np.minimum(mm[s_in], np.exp(-alpha * d_fs) - 1.0)

    M_plus[fin] = mp
    M_minus[fin] = mm
    return M_plus, M_minus


def advantage_extrema_nd(
    F: np.ndarray,
    S: np.ndarray,
    X: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    alpha: float,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    top_k: int = 8,
    n_angles: int = 144,
    batch_size: int = 1024,
    certified_outer: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Guaranteed outer-bound M+(x), M-(x) over Y(x) = cap_i B(Y_i, sigma + R_i) for m >= 1.

    Memory-safe & fast:
      - For m == 1: chunked exact McShane-Whitney interval + 4-point formula (O(batch_size * n_ref) RAM).
      - For m > 1 with pure Euclidean or active-subspace (L_perp == 0): uses cKDTree to find
        the exact top_k smallest-radius balls in O(n log n_ref) time & O(n * k) RAM!
      - For m > 1 with general anisotropic (L_perp > 0): chunked over query batches of size `batch_size`.
    """
    F = np.asarray(F, dtype=float)
    S = np.asarray(S, dtype=float)
    X = np.asarray(X, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)
    if F.ndim == 1: F = F[:, None]
    if S.ndim == 1: S = S[:, None]
    if Y_ref.ndim == 1: Y_ref = Y_ref[:, None]

    m = F.shape[1]
    if m == 1:
        y_lo, y_hi, _ = kmc_interval_1d(X, X_ref, Y_ref, L_y, sigma=sigma, V=V, L_perp=L_perp, batch_size=batch_size)
        return advantage_extrema_1d(F, S, y_lo, y_hi, alpha)

    n = len(X)
    if not np.isfinite(L_y):
        diff = np.linalg.norm(F - S, axis=1)
        gmax = 1.0 - np.exp(-alpha * diff)
        return gmax, -gmax

    kk = min(top_k, len(X_ref))
    use_kdtree = (V is None) or (L_perp is None or L_perp <= 0.0)

    M_plus = np.full(n, np.inf)
    M_minus = np.full(n, -np.inf)

    if use_kdtree:
        from scipy.spatial import cKDTree
        Xq = X if V is None else (X @ V)
        Xr = X_ref if V is None else (X_ref @ V)
        tree = cKDTree(Xr)
        dists_k, nn_idx = tree.query(Xq, k=kk)
        if kk == 1:
            dists_k = dists_k[:, None]
            nn_idx = nn_idx[:, None]
        R_k = L_y * dists_k + sigma  # (n, kk)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            mp_b = np.full(end - start, np.inf)
            mm_b = np.full(end - start, -np.inf)
            for j in range(kk):
                ij = nn_idx[start:end, j]
                mp_j, mm_j = _ball_extrema_nd_single(
                    F[start:end], S[start:end], Y_ref[ij], R_k[start:end, j],
                    alpha, n_angles=n_angles, certified_outer=certified_outer,
                )
                mp_b = np.minimum(mp_b, mp_j)
                mm_b = np.maximum(mm_b, mm_j)
            inv = mm_b > mp_b
            if np.any(inv):
                # Fallback to single tightest ball (index 0 in cKDTree sorted output!)
                bi = nn_idx[start:end, 0][inv]
                mp_0, mm_0 = _ball_extrema_nd_single(
                    F[start:end][inv], S[start:end][inv], Y_ref[bi], R_k[start:end, 0][inv],
                    alpha, n_angles=n_angles, certified_outer=certified_outer,
                )
                mp_b[inv], mm_b[inv] = mp_0, mm_0
            M_plus[start:end] = mp_b
            M_minus[start:end] = mm_b
        return M_plus, M_minus

    # General anisotropic L_perp > 0: chunked exact O(batch_size * n_ref) RAM!
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        R_b = pairwise_aniso_radius(X[start:end], X_ref, L_y, V=V, L_perp=L_perp) + sigma
        nn_idx = np.argpartition(R_b, kk - 1, axis=1)[:, :kk]
        rows_b = np.arange(end - start)
        mp_b = np.full(end - start, np.inf)
        mm_b = np.full(end - start, -np.inf)
        for j in range(kk):
            ij = nn_idx[:, j]
            mp_j, mm_j = _ball_extrema_nd_single(
                F[start:end], S[start:end], Y_ref[ij], R_b[rows_b, ij],
                alpha, n_angles=n_angles, certified_outer=certified_outer,
            )
            mp_b = np.minimum(mp_b, mp_j)
            mm_b = np.maximum(mm_b, mm_j)
        inv = mm_b > mp_b
        if np.any(inv):
            bi = np.argmin(R_b[inv], axis=1)
            mp_0, mm_0 = _ball_extrema_nd_single(
                F[start:end][inv], S[start:end][inv], Y_ref[bi], R_b[inv, bi],
                alpha, n_angles=n_angles, certified_outer=certified_outer,
            )
            mp_b[inv], mm_b[inv] = mp_0, mm_0
        M_plus[start:end] = mp_b
        M_minus[start:end] = mm_b
    return M_plus, M_minus


def gate_kmc_3way(
    F: np.ndarray,
    S: np.ndarray,
    X: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    alpha: float,
    lam: float,
    check_pass: np.ndarray,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    allow_reject: bool = True,
    lam_eff: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3-Way Minimax-Regret Kirszbraun-McShane Gate (zero test-sweep tuning!).

    At each sample x:
      regret_f   = max(-M^-(x), 0)   (action 1: accept expert f without checking)
      regret_s   = max( M^+(x), 0)   (action 0: reject to fallback s without checking)
      regret_chk = lam_eff           (action 2: query check, pay lam, follow check_pass)

    If allow_reject=False, ablates to 2-Way KMC (only accept f or check).

    Returns (g, checked, actions, M_plus, M_minus) where actions in {0=s, 1=f, 2=check}.
    """
    M_plus, M_minus = advantage_extrema_nd(
        F, S, X, X_ref, Y_ref, L_y, alpha, sigma=sigma, V=V, L_perp=L_perp
    )
    reg_f = np.maximum(-M_minus, 0.0)
    reg_s = np.maximum(M_plus, 0.0) if allow_reject else np.full_like(reg_f, np.inf)
    l_eff = lam if lam_eff is None else lam_eff
    reg_c = np.full_like(reg_f, float(l_eff))

    # Stack [reg_s, reg_f, reg_c] -> argmin gives 0 (use s), 1 (use f), 2 (check)
    # Tie-break preference: accept f if reg_f == 0, else reject s if reg_s == 0, else smallest regret
    # Order [reg_f, reg_s, reg_c] for clean tie-breaking (prefer free action over check)
    stack = np.stack([reg_f, reg_s, reg_c], axis=1)
    best = np.argmin(stack, axis=1)  # 0->f, 1->s, 2->check
    actions = np.where(best == 0, 1, np.where(best == 1, 0, 2))

    checked = actions == 2
    g = (actions == 1) | (checked & np.asarray(check_pass, dtype=bool))
    return g, checked, actions, M_plus, M_minus


# ---------------------------------------------------------------------------
# 4. Sequential Empirical-Bernstein Stream Audit & Active Prior Falsification
# ---------------------------------------------------------------------------

def gate_sequential_audit(
    e: np.ndarray,
    e_s: np.ndarray,
    alpha: float,
    lam: float,
    check_pass: np.ndarray | None = None,
    delta: float = 0.02,
    m_min: int = 8,
    m_max: int = 200,
    seed: int = 0,
    pre_probed_idx: np.ndarray | None = None,
    reuse_probe_in_martingale: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Anytime-valid Ville Betting E-Process stream audit for target-side switches (Theorem 8).

    Let Z_t = u(e_t) - u(e_{s,t}) in [-1, 1]. For predictable Kelly-shrunk bets
    lam_pos_t, lam_neg_t in [0, 0.75]:
      K_t^+ = prod_{s=1}^t (1 + lam_pos_s * Z_s)  (supermartingale under E[Z] <= 0)
      K_t^- = prod_{s=1}^t (1 - lam_neg_s * Z_s)  (supermartingale under E[Z] >= 0)
    By Ville's inequality, P(exists t >= 1: K_t^+ >= 2/delta) <= delta/2 under E[Z] <= 0
    (and symmetrically for K_t^- under E[Z] >= 0).

    Post-selection safety (Theorem 10):
      When called AFTER inspecting `pre_probed_idx` (e.g. after active prior falsification or
      heterogeneity routing), conditioning on `pre_probed_idx` breaks the supermartingale property
      if those same samples are reused inside K_t^+/- under noise. Setting
      `reuse_probe_in_martingale=False` (default) preserves exact checked decisions on
      `pre_probed_idx` while running K_t^+/- strictly on fresh unconditioned samples.
    """
    if alpha <= 0 or not np.isfinite(alpha):
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    e = np.asarray(e, dtype=np.float64)
    e_s = np.asarray(e_s, dtype=np.float64)
    if np.any(e < 0) or np.any(e_s < 0) or not (np.all(np.isfinite(e)) and np.all(np.isfinite(e_s))):
        raise ValueError("Errors e and e_s must be finite and non-negative.")

    n = len(e)
    u_diff = np.exp(-alpha * e) - np.exp(-alpha * e_s)  # strictly in [-1, 1]
    if check_pass is None:
        check_pass = e <= e_s
    else:
        check_pass = np.asarray(check_pass, dtype=bool)

    rng = np.random.default_rng(seed)
    checked = np.zeros(n, dtype=bool)
    if pre_probed_idx is not None and len(pre_probed_idx) > 0:
        # Deduplicate while preserving order to prevent martingale double-counting!
        _, uniq_pos = np.unique(np.asarray(pre_probed_idx, dtype=int), return_index=True)
        pre = np.asarray(pre_probed_idx, dtype=int)[np.sort(uniq_pos)]
        mask = np.ones(n, dtype=bool)
        mask[pre] = False
        rest = np.where(mask)[0]
        rng.shuffle(rest)
        if reuse_probe_in_martingale:
            order = np.concatenate([pre, rest])
            start_t = len(pre)
            cap = min(len(order), m_max)
        else:
            # Mark pre-probed points checked, run fresh unconditioned martingale on `rest`!
            checked[pre] = True
            order = rest
            start_t = 0
            cap = min(len(order), max(0, m_max - len(pre)))
    else:
        pre = np.empty(0, dtype=int)
        order = rng.permutation(n)
        start_t = 0
        cap = min(n, m_max)

    decision = None
    m_used = 0
    log_K_pos = 0.0
    log_K_neg = 0.0
    thresh = np.log(2.0 / delta)
    s1 = 0.0
    s2 = 0.0

    for t in range(1, cap + 1):
        idx = order[t - 1]
        checked[idx] = True
        z = float(u_diff[idx])
        # Predictable bets using ONLY observations 1..t-1
        mu_prev = s1 / (t - 1 + 1.0)
        sq_prev = (s2 + 0.25) / (t - 1 + 1.0)
        lam_pos = float(np.clip(mu_prev / max(sq_prev, 1e-6), 0.0, 0.75))
        lam_neg = float(np.clip(-mu_prev / max(sq_prev, 1e-6), 0.0, 0.75))
        log_K_pos += np.log1p(lam_pos * z)
        log_K_neg += np.log1p(-lam_neg * z)
        s1 += z
        s2 += z * z
        m_used = t
        if t < max(m_min, start_t):
            continue
        if log_K_pos >= thresh:
            decision = True
            break
        if log_K_neg >= thresh:
            decision = False
            break

    if decision is None:
        if m_used > 0:
            decision = bool((s1 / m_used) >= 0.0)
        elif len(pre) > 0:
            decision = bool(float(np.mean(u_diff[pre])) >= 0.0)
        else:
            decision = True

    g = np.full(n, decision, dtype=bool)
    g[checked] = check_pass[checked]
    total_checked = int(np.sum(checked))
    info = dict(
        m_used=total_checked,
        m_martingale=m_used,
        decision=int(decision),
        mean_hat=s1 / max(m_used, 1) if m_used > 0 else (float(np.mean(u_diff[pre])) if len(pre) > 0 else 0.0),
        stopped_by_ville=(decision is not None and (log_K_pos >= thresh or log_K_neg >= thresh)),
    )
    return g, checked, info


def _check_prior_violation(
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    tol_slack: float = 1e-6,
    batch_size: int = 512,
) -> np.ndarray:
    """Return per-probe violation magnitude max(0, dist(Y_probe, Y(x)) - tol_slack).

    Chunked over X_probe in batches of size `batch_size` for bounded memory.
    """
    X_probe = np.asarray(X_probe, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    Y_probe = np.asarray(Y_probe, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)
    if Y_probe.ndim == 1: Y_probe = Y_probe[:, None]
    if Y_ref.ndim == 1: Y_ref = Y_ref[:, None]

    if not np.isfinite(L_y):
        return np.full(len(X_probe), np.inf)

    n_p = len(X_probe)
    out = np.empty(n_p, dtype=float)
    for start in range(0, n_p, batch_size):
        end = min(start + batch_size, n_p)
        R_b = pairwise_aniso_radius(X_probe[start:end], X_ref, L_y, V=V, L_perp=L_perp) + sigma
        dy_b = cdist(Y_probe[start:end], Y_ref, metric="euclidean")
        excess = np.max(dy_b - R_b, axis=1)
        out[start:end] = np.maximum(0.0, excess - tol_slack)
    return out


def gate_audited_kmc_3way(
    F: np.ndarray,
    S: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    e: np.ndarray,
    e_s: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    alpha: float,
    lam: float,
    check_pass: np.ndarray | None = None,
    m_probe: int = 16,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    viol_frac_thresh: float = 0.0,
    tol_slack: float = 1e-4,
    delta_audit: float = 0.02,
    m_max_audit: int = 160,
    reanchor: bool = True,
    seed: int = 0,
    lam_eff: float | None = None,
    reuse_probe_in_martingale: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Dual-Channel Audited KMC-3Way Gate:
      1. Probe m_probe random samples from the stream (revealing y(x)).
      2. Test Active Prior Falsification: does y(x_t) lie outside the Kirszbraun-McShane
         feasible set Y(x_t) (i.e. max_i (||y(x_t) - Y_i|| - R_i) > tol_slack)?
      3a. If falsified (or L_y == inf): declare target-side switch / misalignment, and run
          Sequential Empirical-Bernstein Stream Audit (reusing the m_probe labels for free!).
      3b. If NOT falsified: optionally re-anchor D_ref <- D_ref U probe, and run exact
          zero-tuning KMC-3Way on the remaining n - m_probe samples!
    """
    n = len(X)
    if check_pass is None:
        check_pass = e <= e_s
    else:
        check_pass = np.asarray(check_pass, dtype=bool)

    m0 = min(n, m_probe)
    rng = np.random.default_rng(seed)
    probe_idx = rng.choice(n, m0, replace=False)

    # Check prior falsification on probe
    if not np.isfinite(L_y):
        falsified = True
        n_viol = m0
    else:
        viols = _check_prior_violation(
            X[probe_idx], Y[probe_idx], X_ref, Y_ref, L_y,
            sigma=sigma, V=V, L_perp=L_perp, tol_slack=tol_slack,
        )
        n_viol = int(np.sum(viols > 0.0))
        min_viols = max(1, int(np.ceil(viol_frac_thresh * m0)))
        falsified = n_viol >= min_viols

    if falsified:
        g, checked, ainfo = gate_sequential_audit(
            e, e_s, alpha, lam, check_pass=check_pass, delta=delta_audit,
            m_min=max(8, m0) if reuse_probe_in_martingale else 8,
            m_max=m_max_audit, seed=seed + 17,
            pre_probed_idx=probe_idx,
            reuse_probe_in_martingale=reuse_probe_in_martingale,
        )
        ainfo.update(falsified=True, n_viol=n_viol, m_probe=m0)
        return g, checked, ainfo

    # Prior NOT falsified -> run KMC-3Way on remaining samples (optionally re-anchored!)
    rest_mask = np.ones(n, dtype=bool)
    rest_mask[probe_idx] = False
    rest_idx = np.where(rest_mask)[0]

    if reanchor and m0 > 0:
        Y_ref_2d = Y_ref[:, None] if Y_ref.ndim == 1 else Y_ref
        Y_2d = Y[:, None] if Y.ndim == 1 else Y
        X_ref_use = np.vstack([X_ref, X[probe_idx]])
        Y_ref_use = np.vstack([Y_ref_2d, Y_2d[probe_idx]])
    else:
        X_ref_use, Y_ref_use = X_ref, Y_ref

    g = np.zeros(n, dtype=bool)
    checked = np.zeros(n, dtype=bool)
    checked[probe_idx] = True
    g[probe_idx] = check_pass[probe_idx]

    if len(rest_idx) > 0:
        g_r, chk_r, act_r, _, _ = gate_kmc_3way(
            F[rest_idx], S[rest_idx], X[rest_idx], X_ref_use, Y_ref_use,
            L_y, alpha, lam, check_pass[rest_idx], sigma=sigma, V=V, L_perp=L_perp,
            allow_reject=True, lam_eff=lam_eff,
        )
        g[rest_idx] = g_r
        checked[rest_idx] = chk_r
        frac_cert_reject = float(np.mean(act_r == 0))
        frac_cert_accept = float(np.mean(act_r == 1))
    else:
        frac_cert_reject = frac_cert_accept = 0.0

    info = dict(
        falsified=False, n_viol=n_viol, m_probe=m0,
        frac_cert_reject=frac_cert_reject, frac_cert_accept=frac_cert_accept,
    )
    return g, checked, info


def loo_kmc_check_rate(
    F_ref: np.ndarray,
    S_ref: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    alpha: float,
    lam: float,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    n_eval: int = 120,
    seed: int = 0,
) -> float:
    """Strictly calibration-only Leave-One-Out diagnostic of the packing-radius barrier (Theorem 9).

    Measures the fraction of IN-DISTRIBUTION calibration points that KMC-3Way is forced to check
    when holding out each point from D_ref. If this fraction is high (e.g. > 0.35), pointwise
    Lipschitz certificates have hit the intrinsic-dimension packing barrier n_ref^{-1/r} and
    cannot certify even in-distribution samples without excessive check cost.
    """
    if not np.isfinite(L_y):
        return 1.0
    n = len(X_ref)
    rng = np.random.default_rng(seed)
    eval_idx = rng.choice(n, min(n, n_eval), replace=False)
    F_ref = np.asarray(F_ref, dtype=float)
    S_ref = np.asarray(S_ref, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)
    if F_ref.ndim == 1: F_ref = F_ref[:, None]
    if S_ref.ndim == 1: S_ref = S_ref[:, None]
    if Y_ref.ndim == 1: Y_ref = Y_ref[:, None]

    # Compute full radius matrix between eval_idx and all X_ref, mask self-diagonal to +inf
    R = pairwise_aniso_radius(X_ref[eval_idx], X_ref, L_y, V=V, L_perp=L_perp) + sigma
    R[np.arange(len(eval_idx)), eval_idx] = np.inf

    m = F_ref.shape[1]
    if m == 1:
        y_r = Y_ref.ravel()
        y_lo = np.max(y_r[None, :] - R, axis=1)
        y_hi = np.min(y_r[None, :] + R, axis=1)
        bad = y_lo > y_hi
        if np.any(bad):
            nn = np.argmin(R[bad], axis=1)
            y_lo[bad] = y_r[nn] - R[bad, nn]
            y_hi[bad] = y_r[nn] + R[bad, nn]
        Mp, Mm = advantage_extrema_1d(F_ref[eval_idx], S_ref[eval_idx], y_lo, y_hi, alpha)
    else:
        kk = min(8, n - 1)
        nn_idx = np.argpartition(R, kk - 1, axis=1)[:, :kk]
        rows = np.arange(len(eval_idx))
        Mp = np.full(len(eval_idx), np.inf)
        Mm = np.full(len(eval_idx), -np.inf)
        for j in range(kk):
            ij = nn_idx[:, j]
            mp_j, mm_j = _ball_extrema_nd_single(F_ref[eval_idx], S_ref[eval_idx], Y_ref[ij], R[rows, ij], alpha)
            Mp = np.minimum(Mp, mp_j)
            Mm = np.maximum(Mm, mm_j)
        inv = Mm > Mp
        if np.any(inv):
            bi = np.argmin(R[inv], axis=1)
            mp_b, mm_b = _ball_extrema_nd_single(F_ref[eval_idx][inv], S_ref[eval_idx][inv], Y_ref[bi], R[inv, bi], alpha)
            Mp[inv], Mm[inv] = mp_b, mm_b

    reg_f = np.maximum(-Mm, 0.0)
    reg_s = np.maximum(Mp, 0.0)
    chk = (lam < reg_f) & (lam < reg_s)
    return float(np.mean(chk))


def gate_auto_audited_kmc(
    F: np.ndarray,
    S: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    e: np.ndarray,
    e_s: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    F_ref: np.ndarray,
    S_ref: np.ndarray,
    L_y: float,
    alpha: float,
    lam: float,
    check_pass: np.ndarray | None = None,
    m_probe: int = 16,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    loo_thresh: float = 0.35,
    viol_frac_thresh: float = 0.10,
    tol_slack: float = 0.05,
    delta_audit: float = 0.02,
    m_max_audit: int = 160,
    seed: int = 0,
    loo_rate_cached: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Self-Diagnosing Regime-Adaptive Gate (Theorem 9 + Theorem 6 + Theorem 8).

    Strictly from D_ref alone (zero test peeking!), diagnoses whether pointwise Lipschitz
    geometry has hit the intrinsic-dimension packing barrier via LOO check rate p_loo:
      - If p_loo <= loo_thresh: geometry is sharp -> deploy Audited-KMC-3Way (per-sample
        minimax-regret gating + re-anchoring + active prior falsification).
      - If p_loo > loo_thresh: packing barrier hit -> deploy dimension-free Ville Betting
        E-Process (SeqAudit).
    """
    p_loo = (
        loo_kmc_check_rate(F_ref, S_ref, X_ref, Y_ref, L_y, alpha, lam, sigma=sigma, V=V, L_perp=L_perp, seed=seed)
        if loo_rate_cached is None
        else float(loo_rate_cached)
    )
    if p_loo > loo_thresh:
        g, chk, info = gate_sequential_audit(
            e, e_s, alpha, lam, check_pass=check_pass, delta=delta_audit,
            m_max=m_max_audit, seed=seed,
        )
        info.update(mode="SeqAudit(LOO-routed)", p_loo=p_loo, falsified=False)
        return g, chk, info

    g, chk, info = gate_audited_kmc_3way(
        F, S, X, Y, e, e_s, X_ref, Y_ref, L_y, alpha, lam,
        check_pass=check_pass, m_probe=m_probe, sigma=sigma, V=V, L_perp=L_perp,
        viol_frac_thresh=viol_frac_thresh, tol_slack=tol_slack,
        delta_audit=delta_audit, m_max_audit=m_max_audit, reanchor=True, seed=seed,
    )
    info.update(mode="Audited-KMC", p_loo=p_loo)
    return g, chk, info


# ---------------------------------------------------------------------------
# 5. Strict Calibration-Only (No Test-Sweep Peeking!) Reference Thresholds
# ---------------------------------------------------------------------------

def calibrate_ref_thresholds(
    X_ref: np.ndarray,
    F_ref: np.ndarray,
    e_ref: np.ndarray,
    eps: float,
    K_ref: float,
    L_y: float,
    n_boot: int = 12,
    q: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Calibrate Euclid tau_W, Sens tau_c, Hybrid K*, LLC tol STRICTLY from D_ref.

    - tau_W_null: q-quantile of split-half W1 on mu_ref + eps / max(K_ref + L_y, 1e-6)
    - tau_c_null: q-quantile of split-half W1(f#mu_ref_a, f#mu_ref_b) + eps
    - K_star_ref: max ||grad f|| on X_ref (Theorem 3's K*_th)
    - llc_tol_ref: mean(e_ref) + eps (Theorem 3(i) theoretical threshold)
    """
    from src.gates import w1_nd
    rng = np.random.default_rng(seed)
    n = len(X_ref)
    half = min(n // 2, 300)
    w1_nulls, wc_nulls = [], []
    for _ in range(n_boot):
        perm = rng.permutation(n)
        a, b = perm[:half], perm[half:2 * half]
        w1_nulls.append(w1_nd(X_ref[a], X_ref[b]))
        wc_nulls.append(w1_nd(F_ref[a], F_ref[b]))
    w1_floor = float(np.quantile(w1_nulls, q))
    wc_floor = float(np.quantile(wc_nulls, q))
    K_tot = (K_ref + L_y) if np.isfinite(L_y) else max(K_ref, 1.0)
    return dict(
        tau_W_cal=w1_floor + eps / max(K_tot, 1e-6),
        tau_c_cal=wc_floor + eps,
        K_star_cal=float(K_ref),
        llc_tol_cal=float(np.mean(e_ref) + eps),
        w1_floor=w1_floor,
        wc_floor=wc_floor,
    )


def gate_auto_audited_kmc_v2(
    F: np.ndarray,
    S: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    e: np.ndarray,
    e_s: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    L_y: float,
    alpha: float,
    lam: float,
    check_pass: np.ndarray | None = None,
    m_probe: int = 20,
    sigma: float = 0.0,
    V: np.ndarray | None = None,
    L_perp: float | None = None,
    viol_frac_thresh: float = 0.15,
    tol_slack: float = 0.05,
    hetero_mult: float = 1.25,
    delta_audit: float = 0.02,
    m_max_audit: int = 120,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Phase 4 Upgrade: Heterogeneity-Aware Auto-Audited-KMC v2 (zero test peeking).

    Reuses the m_probe active-falsification labels to estimate BOTH:
      1. Prior falsification fraction (detecting target-side shifts), AND
      2. Empirical heterogeneity value H_hat = mean(max(Z, 0)) - max(mean(Z), 0)
         on the probe set (estimating the per-sample Oracle gap above the best fixed decision).
    If the prior is NOT falsified AND H_hat > hetero_mult * lam, deploys re-anchored
    per-sample KMC-3Way; otherwise deploys dimension-free Ville Betting SeqAudit (reusing probes).
    """
    n = len(X)
    if check_pass is None:
        check_pass = e <= e_s
    else:
        check_pass = np.asarray(check_pass, dtype=bool)

    m0 = min(n, m_probe)
    rng = np.random.default_rng(seed)
    probe_idx = rng.choice(n, m0, replace=False)

    viols = _check_prior_violation(
        X[probe_idx], Y[probe_idx], X_ref, Y_ref, L_y,
        sigma=sigma, V=V, L_perp=L_perp, tol_slack=tol_slack,
    )
    viol_frac = float(np.mean(viols > 0.0))
    prior_falsified = (viol_frac > viol_frac_thresh) or (not np.isfinite(L_y))

    z_probe = np.exp(-alpha * e[probe_idx]) - np.exp(-alpha * e_s[probe_idx])
    h_hat = float(np.mean(np.maximum(z_probe, 0.0)) - max(float(np.mean(z_probe)), 0.0))

    if (not prior_falsified) and (h_hat > hetero_mult * lam):
        mask_rest = np.ones(n, dtype=bool)
        mask_rest[probe_idx] = False
        Y_ref_2d = Y_ref[:, None] if np.asarray(Y_ref).ndim == 1 else np.asarray(Y_ref)
        Y_2d = Y[:, None] if np.asarray(Y).ndim == 1 else np.asarray(Y)
        X_aug = np.vstack([X_ref, X[probe_idx]])
        Y_aug = np.vstack([Y_ref_2d, Y_2d[probe_idx]])
        g = np.zeros(n, dtype=bool)
        chk = np.zeros(n, dtype=bool)
        chk[probe_idx] = True
        g[probe_idx] = check_pass[probe_idx]
        if np.any(mask_rest):
            g_r, chk_r, _, _, _ = gate_kmc_3way(
                F[mask_rest], S[mask_rest], X[mask_rest], X_aug, Y_aug,
                L_y=L_y, alpha=alpha, lam=lam, check_pass=check_pass[mask_rest],
                sigma=sigma, V=V, L_perp=L_perp,
            )
            g[mask_rest] = g_r
            chk[mask_rest] = chk_r
        return g, chk, dict(mode="Hetero-KMC-3Way", h_hat=h_hat, viol_frac=viol_frac, falsified=False)

    g, chk, info = gate_sequential_audit(
        e, e_s, alpha=alpha, lam=lam, check_pass=check_pass,
        delta=delta_audit, m_min=min(10, max(1, n - m0)), m_max=min(m_max_audit, n),
        seed=seed, pre_probed_idx=probe_idx,
        reuse_probe_in_martingale=False,
    )
    info.update(mode="Homo/Falsified-SeqAudit", h_hat=h_hat, viol_frac=viol_frac, falsified=bool(prior_falsified))
    return g, chk, info


# ---------------------------------------------------------------------------
# 6. Production-Ready Bounded-Memory SilentErrorGuard Class
# ---------------------------------------------------------------------------

class SilentErrorGuard:
    """Drop-in, bounded-memory Silent-Error Guard combining:
      - Calibration-only active subspace extraction V_act & Lipschitz/noise estimation (zero test peeking)
      - Certified Kirszbraun-McShane 3-Way minimax gating (exact 1D / certified outer-bound m > 1)
      - Active Prior Falsification + Heterogeneity-Aware Routing (Auto-Audited-KMC v2)
      - Post-selection-safe anytime-valid Ville Betting E-Process (Theorem 8 + Theorem 10)

    Bounded memory: chunked query batching (O(batch_size * n_ref) RAM) + cKDTree acceleration.
    """

    def __init__(
        self,
        alpha: float = 2.0,
        lam: float = 0.05,
        delta_audit: float = 0.02,
        m_probe: int = 20,
        m_max_audit: int = 120,
        ly_mode: str = "knn_quantile",
        ly_q: float = 0.98,
        ly_inflate: float = 1.15,
        sigma_mult: float = 1.5,
        active_energy: float = 0.98,
        max_ref_anchors: int = 4000,
        batch_size: int = 1024,
        seed: int = 0,
    ):
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if lam < 0:
            raise ValueError(f"lam must be >= 0, got {lam}")
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.delta_audit = float(delta_audit)
        self.m_probe = int(m_probe)
        self.m_max_audit = int(m_max_audit)
        self.ly_mode = ly_mode
        self.ly_q = float(ly_q)
        self.ly_inflate = float(ly_inflate)
        self.sigma_mult = float(sigma_mult)
        self.active_energy = float(active_energy)
        self.max_ref_anchors = int(max_ref_anchors)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.fitted_ = False

    def fit(
        self,
        X_ref: np.ndarray,
        Y_ref: np.ndarray,
        F_ref: np.ndarray,
        S_ref: np.ndarray,
        J_ref: np.ndarray | None = None,
        L_y_override: float | None = None,
        sigma_override: float | None = None,
    ) -> "SilentErrorGuard":
        """Calibrate strictly from labelled in-distribution reference data D_ref."""
        X_ref = np.asarray(X_ref, dtype=np.float64)
        Y_ref = np.asarray(Y_ref, dtype=np.float64)
        F_ref = np.asarray(F_ref, dtype=np.float64)
        S_ref = np.asarray(S_ref, dtype=np.float64)
        if Y_ref.ndim == 1: Y_ref = Y_ref[:, None]
        if F_ref.ndim == 1: F_ref = F_ref[:, None]
        if S_ref.ndim == 1: S_ref = S_ref[:, None]

        rng = np.random.default_rng(self.seed)
        if len(X_ref) > self.max_ref_anchors:
            idx = rng.choice(len(X_ref), self.max_ref_anchors, replace=False)
            X_ref, Y_ref, F_ref, S_ref = X_ref[idx], Y_ref[idx], F_ref[idx], S_ref[idx]
            if J_ref is not None:
                J_ref = np.asarray(J_ref, dtype=np.float64)[idx]

        self.X_ref_ = X_ref
        self.Y_ref_ = Y_ref
        self.F_ref_ = F_ref
        self.S_ref_ = S_ref
        self.d_ = X_ref.shape[1]
        self.m_ = Y_ref.shape[1]

        if J_ref is not None:
            self.V_, self.evals_ = active_subspace_basis(J_ref, energy=self.active_energy)
            X_proj = X_ref @ self.V_
        else:
            self.V_, self.evals_ = None, None
            X_proj = X_ref

        self.L_y_ = (
            float(L_y_override)
            if L_y_override is not None
            else estimate_lipschitz_ref(X_proj, Y_ref, mode=self.ly_mode, q=self.ly_q, inflate=self.ly_inflate, seed=self.seed)
        )
        sig_est = (
            float(sigma_override)
            if sigma_override is not None
            else estimate_noise_sigma_ref(X_proj, Y_ref, k=6, seed=self.seed)
        )
        self.sigma_ = self.sigma_mult * sig_est if sigma_override is None else sig_est
        self.p_loo_ = loo_kmc_check_rate(
            F_ref, S_ref, X_ref, Y_ref, self.L_y_, self.alpha, self.lam,
            sigma=self.sigma_, V=self.V_, L_perp=0.0, seed=self.seed,
        )
        self.fitted_ = True
        return self

    def gate_stream(
        self,
        X: np.ndarray,
        F: np.ndarray,
        S: np.ndarray,
        oracle_fn,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Gate an unlabelled test stream X using specialist F and fallback S.

        `oracle_fn(idx)` is called ONLY on probed/checked indices and returns ground-truth
        labels Y_sub for those indices (true zero-leakage streaming oracle interface!).

        Returns (predictions, use_expert_mask, checked_mask, audit_info).
        """
        if not self.fitted_:
            raise RuntimeError("SilentErrorGuard must be fitted on D_ref before calling gate_stream.")
        X = np.asarray(X, dtype=np.float64)
        F = np.asarray(F, dtype=np.float64)
        S = np.asarray(S, dtype=np.float64)
        was_1d = (F.ndim == 1)
        if F.ndim == 1: F = F[:, None]
        if S.ndim == 1: S = S[:, None]
        n = len(X)
        s_run = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(s_run)

        # Step 1: Query m_probe points ONLY via oracle_fn (never peeking at unqueried labels!)
        m0 = min(n, self.m_probe)
        probe_idx = rng.choice(n, m0, replace=False)
        Y_probe = np.asarray(oracle_fn(probe_idx), dtype=np.float64)
        if Y_probe.ndim == 1: Y_probe = Y_probe[:, None]

        e_p = np.linalg.norm(F[probe_idx] - Y_probe, axis=1)
        es_p = np.linalg.norm(S[probe_idx] - Y_probe, axis=1)
        cp_p = e_p <= es_p
        z_p = np.exp(-self.alpha * e_p) - np.exp(-self.alpha * es_p)

        viols = _check_prior_violation(
            X[probe_idx], Y_probe, self.X_ref_, self.Y_ref_, self.L_y_,
            sigma=self.sigma_, V=self.V_, L_perp=0.0, tol_slack=0.05,
        )
        viol_frac = float(np.mean(viols > 0.0))
        prior_falsified = (viol_frac > 0.15) or (not np.isfinite(self.L_y_))
        h_hat = float(np.mean(np.maximum(z_p, 0.0)) - max(float(np.mean(z_p)), 0.0))

        g = np.zeros(n, dtype=bool)
        checked = np.zeros(n, dtype=bool)
        checked[probe_idx] = True
        g[probe_idx] = cp_p

        mask_rest = np.ones(n, dtype=bool)
        mask_rest[probe_idx] = False
        rest_idx = np.where(mask_rest)[0]

        if (not prior_falsified) and (h_hat > 1.25 * self.lam) and len(rest_idx) > 0:
            X_aug = np.vstack([self.X_ref_, X[probe_idx]])
            Y_aug = np.vstack([self.Y_ref_, Y_probe])
            Mp, Mm = advantage_extrema_nd(
                F[rest_idx], S[rest_idx], X[rest_idx], X_aug, Y_aug,
                L_y=self.L_y_, alpha=self.alpha, sigma=self.sigma_,
                V=self.V_, L_perp=0.0, batch_size=self.batch_size, certified_outer=True,
            )
            reg_f = np.maximum(-Mm, 0.0)
            reg_s = np.maximum(Mp, 0.0)
            reg_c = np.full_like(reg_f, self.lam)
            best = np.argmin(np.stack([reg_f, reg_s, reg_c], axis=1), axis=1)
            act = np.where(best == 0, 1, np.where(best == 1, 0, 2))
            g_r = (act == 1)
            chk_r = (act == 2)
            if np.any(chk_r):
                chk_global = rest_idx[chk_r]
                Y_chk = np.asarray(oracle_fn(chk_global), dtype=np.float64)
                if Y_chk.ndim == 1: Y_chk = Y_chk[:, None]
                e_c = np.linalg.norm(F[chk_global] - Y_chk, axis=1)
                es_c = np.linalg.norm(S[chk_global] - Y_chk, axis=1)
                g_r[chk_r] = (e_c <= es_c)
            g[rest_idx] = g_r
            checked[rest_idx] = chk_r
            info = dict(
                mode="Hetero-KMC-3Way", falsified=False, viol_frac=viol_frac, h_hat=h_hat,
                n_checked=int(np.sum(checked)), check_rate=float(np.mean(checked)),
                frac_cert_accept=float(np.mean(act == 1)), frac_cert_reject=float(np.mean(act == 0)),
            )
        else:
            # Post-selection-safe fresh Ville betting martingale strictly on unseen `rest_idx`!
            rng.shuffle(rest_idx)
            cap = min(len(rest_idx), max(0, self.m_max_audit - m0))
            log_Kp = 0.0
            log_Kn = 0.0
            thresh = np.log(2.0 / self.delta_audit)
            s1 = s2 = 0.0
            decision = None
            m_mart = 0
            for t in range(1, cap + 1):
                ix = rest_idx[t - 1]
                yi = np.asarray(oracle_fn(np.array([ix])), dtype=np.float64).reshape(1, -1)
                ei = float(np.linalg.norm(F[ix:ix + 1] - yi))
                esi = float(np.linalg.norm(S[ix:ix + 1] - yi))
                zi = float(np.exp(-self.alpha * ei) - np.exp(-self.alpha * esi))
                checked[ix] = True
                g[ix] = (ei <= esi)
                mu_prev = s1 / float(t)
                sq_prev = (s2 + 0.25) / float(t)
                lp = float(np.clip(mu_prev / max(sq_prev, 1e-6), 0.0, 0.75))
                ln = float(np.clip(-mu_prev / max(sq_prev, 1e-6), 0.0, 0.75))
                log_Kp += np.log1p(lp * zi)
                log_Kn += np.log1p(-ln * zi)
                s1 += zi
                s2 += zi * zi
                m_mart = t
                if t >= 8:
                    if log_Kp >= thresh:
                        decision = True
                        break
                    if log_Kn >= thresh:
                        decision = False
                        break
            if decision is None:
                decision = bool((s1 / m_mart) >= 0.0) if m_mart > 0 else bool(float(np.mean(z_p)) >= 0.0)
            unq = ~checked
            g[unq] = decision
            info = dict(
                mode="Homo/Falsified-SeqAudit", falsified=bool(prior_falsified),
                viol_frac=viol_frac, h_hat=h_hat,
                n_checked=int(np.sum(checked)), check_rate=float(np.mean(checked)),
                m_martingale=m_mart, stream_decision=int(decision),
            )

        preds = np.where(g[:, None], F, S)
        if was_1d:
            preds = preds.ravel()
        return preds, g, checked, info
