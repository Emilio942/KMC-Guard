"""Core library: Wasserstein distances, gating policies, certificates, metrics.

Conventions
-----------
* Samples are rows: X_ref (n_ref, d), X (n, d).
* Errors are 1-D arrays e, e_s (per sample).
* A gate g is a {0,1} array of length n (per-sample) or a scalar (per-stream).
* Utility u(e) = exp(-alpha e). Advantage Delta = E[(u(e)-u(e_s)) g].
"""
from __future__ import annotations

import numpy as np
import ot  # POT
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------

def w1_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Exact W1 between empirical measures in 1D (equal weights, any sample sizes)."""
    from scipy.stats import wasserstein_distance
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) == 0 or len(b) == 0:
        raise ValueError("w1_1d received an empty sample array.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("w1_1d received NaN or Inf values.")
    if len(a) == len(b):
        return float(np.mean(np.abs(np.sort(a) - np.sort(b))))
    return float(wasserstein_distance(a, b))


def w1_nd(A: np.ndarray, B: np.ndarray, exact: bool = True) -> float:
    """W1 with Euclidean ground cost between empirical measures (equal weights)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim == 1 or (A.ndim == 2 and A.shape[1] == 1):
        return w1_1d(A, B)
    if len(A) == 0 or len(B) == 0:
        raise ValueError("w1_nd received an empty sample array.")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("w1_nd received NaN or Inf values.")
    M = ot.dist(A, B, metric="euclidean")
    wa = np.full(len(A), 1.0 / len(A))
    wb = np.full(len(B), 1.0 / len(B))
    if exact:
        return float(ot.emd2(wa, wb, M, numItermax=5_000_000))
    return float(ot.sinkhorn2(wa, wb, M, reg=1e-2, numItermax=20_000))


def w1_cost(C: np.ndarray, exact: bool = True) -> float:
    """OT cost with an arbitrary (possibly asymmetric) cost matrix C (n_a x n_b)."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] == 0 or C.shape[1] == 0:
        raise ValueError("w1_cost requires a non-empty 2D cost matrix.")
    if not np.all(np.isfinite(C)):
        raise ValueError("w1_cost received NaN or Inf values.")
    wa = np.full(C.shape[0], 1.0 / C.shape[0])
    wb = np.full(C.shape[1], 1.0 / C.shape[1])
    if exact:
        return float(ot.emd2(wa, wb, C, numItermax=5_000_000))
    return float(ot.sinkhorn2(wa, wb, C, reg=1e-2, numItermax=20_000))


def cost_secant(Fa: np.ndarray, Fb: np.ndarray) -> np.ndarray:
    """c_sec(x,x') = ||f(x) - f(x')||."""
    Fa = np.asarray(Fa, dtype=np.float64)
    Fb = np.asarray(Fb, dtype=np.float64)
    if Fa.ndim == 1: Fa = Fa[:, None]
    if Fb.ndim == 1: Fb = Fb[:, None]
    return ot.dist(Fa, Fb, metric="euclidean")


def cost_local(Ja: np.ndarray, Xa: np.ndarray, Xb: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """c_loc(x,x') = ||J(x)(x - x')|| with J evaluated at the *source* points Xa.

    Uses identity J(x_a)(x_a - x_b) = J(x_a)x_a - J(x_a)x_b in chunks over Xa to avoid
    allocating the O(na * nb * d) 3D difference tensor.
    Ja: (na, m, d) Jacobians at Xa.  Returns (na, nb) cost matrix.
    """
    Ja = np.asarray(Ja, dtype=np.float64)
    Xa = np.asarray(Xa, dtype=np.float64)
    Xb = np.asarray(Xb, dtype=np.float64)
    if Ja.ndim == 2:
        Ja = Ja[:, None, :]
    na, nb = len(Xa), len(Xb)
    C = np.empty((na, nb), dtype=np.float64)
    Xb_T = Xb.T  # (d, nb)
    for start in range(0, na, batch_size):
        end = min(start + batch_size, na)
        Jb = Ja[start:end]                          # (bs, m, d)
        Jxa = np.einsum("bmd,bd->bm", Jb, Xa[start:end])  # (bs, m)
        # J(x_a) x_b via tensordot/matmul: (bs, m, d) @ (d, nb) -> (bs, m, nb)
        Jxb = np.matmul(Jb, Xb_T)                   # (bs, m, nb)
        diff = Jxa[:, :, None] - Jxb                # (bs, m, nb)
        C[start:end] = np.linalg.norm(diff, axis=1)
    return C


# ----------------------------------------------------------------------------
# Gates (per-sample g in {0,1}^n)
# ----------------------------------------------------------------------------

def gate_stream(D: int, n: int) -> np.ndarray:
    return np.full(n, D, dtype=bool)


def gate_euclid(w1: float, tau_W: float, n: int) -> np.ndarray:
    return gate_stream(int(w1 <= tau_W), n)


def gate_sens(w1c: float, tau_c: float, n: int) -> np.ndarray:
    return gate_stream(int(w1c <= tau_c), n)


def gate_hybrid(pre: np.ndarray, trig: np.ndarray, check_pass: np.ndarray):
    """Hybrid: W1 pre-filter (pre), per-sample trigger (trig), functional check on triggered
    samples.  A check is a label query: it reveals y(x), so on triggered samples the gate
    takes the better of {f(x), s(x)} (= oracle decision `check_pass`).  Untriggered samples
    are kept (default = use expert).  Returns (g, checked)."""
    checked = pre & trig
    g = pre & ((~trig) | check_pass)
    return g, checked


def gate_oracle(e: np.ndarray, e_s: np.ndarray) -> np.ndarray:
    return e <= e_s


# ----------------------------------------------------------------------------
# Local Lipschitz Certificate
# ----------------------------------------------------------------------------

def llc(X: np.ndarray, X_ref: np.ndarray, e_ref: np.ndarray,
        jac_norm_path, L_y: float) -> np.ndarray:
    """LLC(x) = e(X_i*) + (sup_{z in [X_i*, x]} ||grad f(z)|| + L_y) ||x - X_i*||.

    jac_norm_path(xs, xts) -> sup of ||J|| along segments, vectorised over rows.
    (Implemented by the caller because it depends on how f is represented.)
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(X_ref)
    d, idx = tree.query(X)
    d = np.maximum(d, 1e-12)
    ksup = jac_norm_path(X, X_ref[idx])
    return e_ref[idx] + (ksup + L_y) * d


def path_sup_from_fn(f_gradnorm, a: np.ndarray, b: np.ndarray, n_grid: int = 25) -> np.ndarray:
    """Sup of ||grad f|| on segments a->b via a grid (fallback for arbitrary f)."""
    t = np.linspace(0.0, 1.0, n_grid)[None, :, None]
    seg = a[:, None, :] + t * (b - a)[:, None, :]          # (n, n_grid, d)
    vals = f_gradnorm(seg.reshape(-1, seg.shape[-1])).reshape(seg.shape[0], n_grid)
    return vals.max(axis=1)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

@dataclass
class GateEval:
    name: str
    delta: float
    coverage: float
    e_active: float
    e_static: float
    e_mean_active: float
    fn_rate: float            # fraction of covered samples with e > tol
    check_rate: float = 0.0
    gap: float = 0.0
    fn_mass: float = 0.0      # fraction of ALL samples that are covered and incompetent
    fp_mass: float = 0.0      # fraction of ALL samples that are rejected but competent
    extra: dict = field(default_factory=dict)


def evaluate(name: str, g: np.ndarray, e: np.ndarray, e_s: np.ndarray, alpha: float,
             tol: float | None = None, checked: np.ndarray | None = None,
             lambda_check: float = 0.0, delta_star: float | None = None) -> GateEval:
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    g = np.asarray(g, dtype=bool)
    e = np.asarray(e, dtype=np.float64)
    e_s = np.asarray(e_s, dtype=np.float64)
    if np.any(e < 0) or np.any(e_s < 0) or not (np.all(np.isfinite(e)) and np.all(np.isfinite(e_s))):
        raise ValueError("Errors e and e_s must be finite and non-negative.")
    u, us = np.exp(-alpha * e), np.exp(-alpha * e_s)
    delta = float(np.mean((u - us) * g)) - lambda_check * (float(np.mean(checked)) if checked is not None else 0.0)
    cov = float(np.mean(g))
    if cov > 0:
        u_act = float(np.mean(u[g]))
        e_active = -np.log(max(u_act, 1e-300)) / alpha
        e_static = -np.log(max(float(np.mean(us[g])), 1e-300)) / alpha
        e_mean = float(np.mean(e[g]))
    else:
        e_active = e_static = e_mean = float("nan")
    fn = float(np.mean(e[g] > tol)) if (tol is not None and cov > 0) else 0.0
    cr = float(np.mean(checked)) if checked is not None else 0.0
    if delta_star is None:
        delta_star = float(np.mean(np.maximum(u - us, 0.0)))
    if tol is not None:
        fn_mass = float(np.mean(g & (e > tol)))
        fp_mass = float(np.mean((~g) & (e <= tol)))
    else:
        fn_mass = fp_mass = 0.0
    return GateEval(name, delta, cov, e_active, e_static, e_mean, fn, cr, delta_star - delta,
                    fn_mass, fp_mass)


def oracle_delta(e: np.ndarray, e_s: np.ndarray, alpha: float) -> float:
    u, us = np.exp(-alpha * e), np.exp(-alpha * e_s)
    return float(np.mean(np.maximum(u - us, 0.0)))


def auc_score(score: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC of `score` for the binary indicator `pos` (NaN if degenerate)."""
    from scipy.stats import rankdata
    score = np.asarray(score, dtype=np.float64)
    pos = np.asarray(pos, dtype=bool)
    valid = np.isfinite(score)
    if not np.all(valid):
        score, pos = score[valid], pos[valid]
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
