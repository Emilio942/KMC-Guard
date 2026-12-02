"""Synthetic benchmark scenarios for the geometry-vs-competence study.

Each scenario exposes:
    d, m, L_y
    f(X), jac(X), y(X, kappa), s(X)
    sample_ref(n, rng), sample_stream(rho, kappa, n, rng)
    w1_true(rho, kappa)  (analytic where available, else None)
    gradnorm(X)          vectorised ||grad f|| at rows of X
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _dsmoothstep(t):
    inside = (t > 0) & (t < 1)
    return np.where(inside, 6 * t * (1 - t), 0.0)


class Scenario:
    d: int = 1
    m: int = 1
    L_y: float = 2.0
    name: str = "base"

    # --- to be overridden ---
    def f(self, X): raise NotImplementedError
    def jac(self, X): raise NotImplementedError
    def y(self, X, kappa=0.0): raise NotImplementedError
    def s(self, X): raise NotImplementedError
    def sample_ref(self, n, rng): raise NotImplementedError
    def sample_stream(self, rho, kappa, n, rng): raise NotImplementedError
    def w1_true(self, rho, kappa): return None
    def gradnorm(self, X):
        J = self.jac(X)                         # (n, m, d)
        return np.linalg.norm(J, ord=2, axis=(1, 2)) if J.ndim == 3 else np.abs(J)

    def path_sup(self, a, b, n_grid=64):
        """sup ||grad f|| on segments [a_i, b_i] (works for arbitrary dimension d >= 1)."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if a.ndim == 1: a = a[:, None]
        if b.ndim == 1: b = b[:, None]
        n, d = a.shape
        t = np.linspace(0.0, 1.0, n_grid)[None, :, None]
        seg = a[:, None, :] + t * (b - a)[:, None, :]   # (n, n_grid, d)
        vals = self.gradnorm(seg.reshape(-1, d)).reshape(n, n_grid)
        return vals.max(axis=1)

    def e(self, X, kappa=0.0):
        return np.linalg.norm(self.f(X) - self.y(X, kappa), axis=-1)

    def e_s(self, X, kappa=0.0):
        return np.linalg.norm(self.s(X) - self.y(X, kappa), axis=-1)

    def e_ref(self, n=200_000, seed=0):
        rng = np.random.default_rng(seed)
        return float(np.mean(self.e(self.sample_ref(n, rng), getattr(self, "kappa_calib", 0.0))))


# ----------------------------------------------------------------------------
# E1/E2/E3 : linear expert with a nullspace (d=4, m=2)
# ----------------------------------------------------------------------------

class LinearNullspace(Scenario):
    """E1/E2/E3 : linear specialist with a nullspace (d=4, m=2).

    A = diag(3, 1, 0, 0)  (rank 2), ker A = span(e3, e4).
    Target   y(x) = A x + beta*g(x1)*e1 + kappa * x3 * e2 ,   g = sigmoid "regime indicator" (x1 > gamma).
    Expert   f(x) = A x                       (specialist: ignores x3, wrong near the bump)
    Static   s(x) = A x + beta*g(x1)*e1 + kappa*x3*e2 + b*e1  (generalist: knows bump & x3, has bias b)
    Calibration x ~ N(0, diag(1,1,s3^2,1)) with s3 small ("x3 was nearly constant in training").
    Stream: shift by rho*(cos(theta) e1 + sin(theta) e3).
      theta = 90deg : pure nullspace drift.   kappa=0 -> aligned (E1);  kappa>0 -> misaligned (E2)
      theta in {0,30,60,90} with kappa=0 -> mixed drift (E3): only the e1 component matters.
    """
    d, m = 4, 2

    def __init__(self, beta=3.0, gamma=1.5, w=0.3, b=0.5, s3=0.3, mixed_angle=None, kappa_calib=0.0):
        self.beta, self.gamma, self.w, self.b, self.s3 = beta, gamma, w, b, s3
        self.kappa_calib = kappa_calib
        self.A = np.array([[3.0, 0, 0, 0], [0, 1.0, 0, 0.0]])
        self.cov = np.array([1.0, 1.0, s3 ** 2, 1.0])
        self.mixed_angle = mixed_angle
        self.v_par = np.array([1.0, 0, 0, 0])
        self.v_perp = np.array([0, 0, 1.0, 0])
        # Exact Euclidean operator norm sup_x ||J_y(x)||_2 = max(3 + beta/(4w), sqrt(1 + kappa^2))
        # (Fixes Phase 1 bug where 3 + 0.6*beta = 4.8 underestimated the true L_y = 5.5!)
        self.L_y = float(max(3.0 + beta / (4.0 * w), np.sqrt(1.0 + kappa_calib ** 2)))

    def _g(self, x1): return 1.0 / (1.0 + np.exp(-(x1 - self.gamma) / self.w))   # regime indicator
    def f(self, X): return X @ self.A.T
    def jac(self, X): return np.broadcast_to(self.A, (len(X),) + self.A.shape)
    def y(self, X, kappa=0.0):
        out = (X @ self.A.T).copy()
        out[:, 0] += self.beta * self._g(X[:, 0])
        out[:, 1] += kappa * X[:, 2]
        return out
    def s(self, X):
        out = (X @ self.A.T).copy()
        out[:, 0] += self.beta * self._g(X[:, 0]) + self.b
        out[:, 1] += self.kappa_calib * X[:, 2]
        return out
    def sample_ref(self, n, rng): return rng.standard_normal((n, self.d)) * np.sqrt(self.cov)[None, :]
    def sample_stream(self, rho, kappa, n, rng):
        v = self.v_perp if self.mixed_angle is None else (
            np.cos(self.mixed_angle) * self.v_par + np.sin(self.mixed_angle) * self.v_perp)
        return self.sample_ref(n, rng) + rho * v[None, :]
    def w1_true(self, rho, kappa):
        v = self.v_perp if self.mixed_angle is None else (
            np.cos(self.mixed_angle) * self.v_par + np.sin(self.mixed_angle) * self.v_perp)
        return float(abs(rho) * np.linalg.norm(v))


# ----------------------------------------------------------------------------
# E4 : extrapolation (support escape), 1-D polynomial expert
# ----------------------------------------------------------------------------

class Extrapolation(Scenario):
    """mu_ref = U[-1,1], y = sin(2x).  Expert = piecewise-linear (ReLU-network analogue)
    interpolant of y at K knots on [-1,1] with LINEAR extrapolation outside.  This is what
    ReLU experts do: outside the training support the gradient is constant, so the error
    grows linearly in the escape distance while ||grad f|| does NOT change (blind spot B2).
    Stream = U[-1, 1+rho].  Parametrised by rho (escape mass).
    """
    d, m = 1, 1
    L_y = 2.0
    name = "E4-extrapolation(relu)"

    def __init__(self, n_knots=21, freq=3.0):
        self.freq = freq
        self.L_y = float(freq)
        self.knots = np.linspace(-1, 1, n_knots)
        self.vals = np.sin(freq * self.knots)
        self.slopes = np.diff(self.vals) / np.diff(self.knots)

    def _seg(self, x):
        i = np.clip(np.searchsorted(self.knots, x, side="right") - 1, 0, len(self.slopes) - 1)
        return i
    def f(self, X):
        x = np.asarray(X).ravel(); i = self._seg(x)
        return (self.vals[i] + self.slopes[i] * (x - self.knots[i]))[:, None]
    def jac(self, X):
        x = np.asarray(X).ravel(); i = self._seg(x)
        return self.slopes[i][:, None, None]
    def y(self, X, kappa=0.0): return np.sin(self.freq * np.asarray(X).ravel())[:, None]
    def s(self, X): return np.zeros((len(X), 1))
    def sample_ref(self, n, rng): return rng.uniform(-1, 1, (n, 1))
    def sample_stream(self, rho, kappa, n, rng): return rng.uniform(-1, 1 + rho, (n, 1))
    def w1_true(self, rho, kappa): return float(rho / 2)


# ----------------------------------------------------------------------------
# E5 : offset switch (expert-side, disconnected region), 1-D
# ----------------------------------------------------------------------------

class OffsetSwitch(Scenario):
    """mu_ref = U[-1,1], y = sin(2x).  f = y + 5*S((x-1)/2)  (S = smoothstep), so f = y
    on the reference support and f = y + 5 on [3, inf).  The connector [1,3] has a large
    gradient but is NOT sampled by the stream.  Stream = mixture (1-w) U[-1,1] + w U[3,4].
    Parametrised by rho := w (weight of the offset region).
    """
    d, m = 1, 1
    L_y = 2.0
    name = "E5-offset"

    def __init__(self, offset=5.0): self.offset = offset
    def f(self, X):
        x = np.asarray(X).ravel()
        return (np.sin(2 * x) + self.offset * _smoothstep((x - 1) / 2))[:, None]
    def jac(self, X):
        x = np.asarray(X).ravel()
        # Chain rule: d/dx [offset * S((x-1)/2)] = offset * 0.5 * S'((x-1)/2)
        # (Fixes Phase 1 3x chain-rule bug where 1.5 was used instead of 0.5!)
        return (2 * np.cos(2 * x) + self.offset * 0.5 * _dsmoothstep((x - 1) / 2))[:, None, None]
    def y(self, X, kappa=0.0): return np.sin(2 * np.asarray(X).ravel())[:, None]
    def s(self, X): return np.zeros((len(X), 1))
    def sample_ref(self, n, rng): return rng.uniform(-1, 1, (n, 1))
    def sample_stream(self, rho, kappa, n, rng):
        w = rho
        k = rng.binomial(n, w)
        X = np.empty((n, 1))
        X[:k] = rng.uniform(3, 4, (k, 1))
        X[k:] = rng.uniform(-1, 1, (n - k, 1))
        return X
    def w1_true(self, rho, kappa): return None  # computed numerically


# ----------------------------------------------------------------------------
# E6 : pitchfork bifurcation (target-side switch), 1-D
# ----------------------------------------------------------------------------

class Pitchfork(Scenario):
    """dz/dt = kappa z - z^3 ; target y(x;kappa) = equilibrium reached from x:
        y = 0                 (kappa <= 0)
        y = sign(x) sqrt(kappa) (kappa > 0)
    Expert trained at kappa_ref = -1: f = 0.  Static generalist: s = tanh(2x)/3.
    Stream inputs ~ U[-2,2] + rho (same as reference when rho = 0)  => W1 = |rho|,
    f#mu unchanged => W_{1,c} = 0.  kappa is the bifurcation parameter.
    """
    d, m = 1, 1
    L_y = float("inf")   # target is discontinuous in x at kappa>0 (sign) and switches in kappa
    name = "E6-pitchfork"

    def f(self, X): return np.zeros((len(X), 1))
    def jac(self, X): return np.zeros((len(X), 1, 1))
    def y(self, X, kappa=0.0):
        x = np.asarray(X).ravel()
        amp = np.sqrt(max(kappa, 0.0))
        return (amp * np.sign(x))[:, None]
    def s(self, X): return (np.tanh(2 * np.asarray(X).ravel()) / 3)[:, None]
    def sample_ref(self, n, rng): return rng.uniform(-2, 2, (n, 1))
    def sample_stream(self, rho, kappa, n, rng): return rng.uniform(-2, 2, (n, 1)) + rho
    def w1_true(self, rho, kappa): return float(abs(rho))


# ----------------------------------------------------------------------------
# E7 : expert-side kink (ReLU-type error), 1-D
# ----------------------------------------------------------------------------

class Kink(Scenario):
    """E7: expert-side kink (a 'wrong activation') inside the reference support.

    y = sin(3x) on [-1,1].  Static baseline s = piecewise-linear interpolant of y at 21
    knots (correct).  Expert f = the same interpolant but with the knot at gamma=0.3
    displaced by -kappa  =>  V-shaped error e = kappa * Lambda(x) on the band [0.2,0.4]
    (zero at the band edges), with ||grad f|| spiking to ~10*kappa there.  Outside the
    band f == s, so the overturn set {e > e_s} is exactly the band.
    Stream = (1-w) U[-1,1] + w U[0.2,0.4]   (rho := w = mass concentrated on the band).
    """
    d, m = 1, 1
    L_y = 3.0
    name = "E7-kink"

    def __init__(self, kappa=1.0, gamma=0.3, n_knots=21, n_knots_s=5):
        self.kappa_calib = kappa
        self.knots = np.linspace(-1, 1, n_knots)
        self.vals_s = np.sin(3 * self.knots)
        self.j = int(np.argmin(np.abs(self.knots - gamma)))
        self.vals_f = self.vals_s.copy(); self.vals_f[self.j] -= kappa
        self.sl_s = np.diff(self.vals_s) / np.diff(self.knots)
        self.sl_f = np.diff(self.vals_f) / np.diff(self.knots)
        self.band = (self.knots[self.j - 1], self.knots[self.j + 1])
        # crude generalist baseline: coarse piecewise-linear fit (no spike, but biased)
        self.knots_b = np.linspace(-1, 1, n_knots_s)
        self.vals_b = np.sin(3 * self.knots_b)
        self.sl_b = np.diff(self.vals_b) / np.diff(self.knots_b)

    def _pl(self, x, knots, vals, sl):
        i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(sl) - 1)
        return vals[i] + sl[i] * (x - knots[i]), i
    def f(self, X):
        x = np.asarray(X).ravel(); v, _ = self._pl(x, self.knots, self.vals_f, self.sl_f); return v[:, None]
    def jac(self, X):
        x = np.asarray(X).ravel(); _, i = self._pl(x, self.knots, self.vals_f, self.sl_f); return self.sl_f[i][:, None, None]
    def s(self, X):
        x = np.asarray(X).ravel(); v, _ = self._pl(x, self.knots_b, self.vals_b, self.sl_b); return v[:, None]
    def y(self, X, kappa=0.0): return np.sin(3 * np.asarray(X).ravel())[:, None]
    def sample_ref(self, n, rng): return rng.uniform(-1, 1, (n, 1))
    def sample_stream(self, rho, kappa, n, rng):
        w = rho; k = rng.binomial(n, w)
        X = np.empty((n, 1)); a, b = self.band
        X[:k] = rng.uniform(a, b, (k, 1)); X[k:] = rng.uniform(-1, 1, (n - k, 1))
        return X
    def w1_true(self, rho, kappa): return None


SCENARIOS = {
    "E1": lambda: LinearNullspace(kappa_calib=0.0),
    "E2": None,  # LinearNullspace with kappa != 0 handled at call time
    "E3": None,  # LinearNullspace(mixed_angle=a)
    "E4": Extrapolation,
    "E5": OffsetSwitch,
    "E6": Pitchfork,
    "E7": Kink,
}
