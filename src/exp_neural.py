"""N1: learned ReLU-MLP expert (GPU).  Verifies the pushforward identity, the flat-gradient
blind spot B2 on a real network, and compares all gates under the global-threshold protocol.

Target   y(x; kappa) = psi(A x) + kappa_switch * sign(u1) * sqrt(max(kappa,0)),  u = A x
         with psi(u) = sin(u1) cos(u2) + 0.5 u3^2 - 0.3 u4,  A in R^{4x16} orthonormal rows.
Expert   MLP(16-128-128-1, ReLU) trained at kappa_ref = -1 on mu_ref = N(0, I).
Static   MLP(16-32-32-1, tanh) trained on mixed kappa in [-1,1] with weight decay (generalist).
Streams  (rho = magnitude)
  S1 nullspace-aligned : shift along the expert's bottom-Jacobian direction, kappa = -1
  S2 nullspace+switch  : same shift, kappa = +0.6 (target now depends on the latent u1 sign)
  S3 extrapolation     : x -> (1+rho) x  (support escape, kappa = -1)
  S4 pitchfork         : same inputs, kappa = rho in [-1, 1]   (target-side switch, W1 = 0)
"""
from __future__ import annotations
import os, sys, time, copy
import numpy as np, pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.benchmarks import Scenario
from src.exp_synthetic import eval_stream
from src.gates import w1_nd, w1_cost, cost_local, cost_secant

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "neural")
os.makedirs(OUT, exist_ok=True)
torch.set_default_dtype(torch.float64)


# ----------------------------------------------------------------------------- target
def make_A(d, r, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q[:, :r].T.copy()          # (r, d), orthonormal rows


def psi(u):
    """Bounded target on the 4-D core subspace (so a saturating static can track it under
    extrapolation while the ReLU expert cannot)."""
    return np.sin(u[:, 0]) * np.cos(u[:, 1]) + 0.5 * np.sin(2 * u[:, 2]) - 0.3 * np.tanh(u[:, 3])


def y_true(X, A, kappa):
    u = X @ A.T
    base = psi(u)
    amp = np.sqrt(max(kappa, 0.0))
    return (base + amp * np.sign(u[:, 0]))[:, None]


def y_jac_norm_bound(X, A):
    """||grad y|| at X for kappa<=0 (bound used as L_y prior)."""
    u = X @ A.T
    g_u = np.stack([np.cos(u[:, 0]) * np.cos(u[:, 1]), -np.sin(u[:, 0]) * np.sin(u[:, 1]), np.cos(2 * u[:, 2]), -0.3 / np.cosh(u[:, 3]) ** 2], 1)
    G = g_u @ A
    return np.linalg.norm(G, axis=1)


# ----------------------------------------------------------------------------- models
def mlp(din, hidden, act):
    layers, last = [], din
    for h in hidden:
        layers += [torch.nn.Linear(last, h), act()]
        last = h
    layers += [torch.nn.Linear(last, 1)]
    return torch.nn.Sequential(*layers)


def train(model, X, Y, epochs=3000, lr=1e-3, wd=0.0, bs=512, seed=0):
    torch.manual_seed(seed)
    X, Y = torch.tensor(X, device=DEV), torch.tensor(Y, device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for ep in range(epochs):
        idx = torch.randperm(len(X), generator=g)[:bs]
        opt.zero_grad(); loss = ((model(X[idx]) - Y[idx]) ** 2).mean(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X):
    return model(torch.tensor(X, device=DEV)).cpu().numpy()


def grad(model, X):
    """(n, d) Jacobian of the scalar output."""
    Xt = torch.tensor(X, device=DEV).clone().requires_grad_(True)
    out = model(Xt).sum()
    g, = torch.autograd.grad(out, Xt)
    return g.detach().cpu().numpy()


def grad_norm_t(model, Xt):
    Xt = Xt.clone().requires_grad_(True)
    out = model(Xt).sum()
    g, = torch.autograd.grad(out, Xt)
    return g.norm(dim=1).detach()


def path_sup(model, a, b, n_grid=32):
    """sup ||grad f|| on segments a->b (rows)."""
    a, b = torch.tensor(a, device=DEV), torch.tensor(b, device=DEV)
    t = torch.linspace(0, 1, n_grid, device=DEV)[None, :, None]
    seg = (a[:, None, :] + t * (b - a)[:, None, :]).reshape(-1, a.shape[1])
    vals = torch.cat([grad_norm_t(model, seg[i:i + 4096]) for i in range(0, len(seg), 4096)]).reshape(a.shape[0], n_grid)
    return vals.max(dim=1).values.cpu().numpy()


# ----------------------------------------------------------------------------- scenario adapter
class NeuralScenario(Scenario):
    d, m = 16, 1
    name = "N1"

    def __init__(self, expert, static, A, v_null, L_y, mode, kappa_calib=-1.0, kappa_m=0.0, static_m=None):
        self.expert, self.static, self.A, self.v_null, self.L_y, self.mode = expert, static, A, v_null, L_y, mode
        self.kappa_calib = kappa_calib
        self.use_path_llc = True
        self.kappa_m = kappa_m                      # misalignment strength (target depends on v_null)
        self.static_m = static_m

    def is_escape(self, X, X_ref):
        return np.linalg.norm(X, axis=1) > np.linalg.norm(X_ref, axis=1).max()
    def f(self, X): return predict(self.expert, X)
    def s(self, X): return predict(self.static_m if self.static_m is not None else self.static, X)
    def y(self, X, kappa=0.0):
        out = y_true(X, self.A, kappa)
        if self.kappa_m != 0.0:
            out = out + self.kappa_m * (X @ self.v_null)[:, None]
        return out
    def jac(self, X): return grad(self.expert, X)[:, None, :]
    def gradnorm(self, X):
        Xt = torch.tensor(np.asarray(X).reshape(-1, self.d), device=DEV)
        return torch.cat([grad_norm_t(self.expert, Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)]).cpu().numpy()
    def path_sup(self, a, b, n_grid=32): return path_sup(self.expert, a, b, n_grid)
    def sample_ref(self, n, rng): return rng.standard_normal((n, self.d))
    def sample_stream(self, rho, kappa, n, rng):
        X = self.sample_ref(n, rng)
        if self.mode == "nullspace":
            return X + rho * self.v_null[None, :]
        if self.mode == "scale":
            return (1 + rho) * X
        if self.mode == "pitchfork":
            return X
        raise ValueError(self.mode)


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    d, r = 16, 4
    A = make_A(d, r, rng)
    # --- reference data & expert ---
    Xtr = rng.standard_normal((20000, d)); Ytr = y_true(Xtr, A, -1.0)
    expert = mlp(d, [128, 128], torch.nn.ReLU).to(DEV)
    train(expert, Xtr, Ytr, epochs=2500, lr=1e-3, wd=0.0)
    mse = float(np.mean((predict(expert, Xtr) - Ytr) ** 2))
    print(f"[N1] expert train MSE {mse:.2e}  ({time.time()-t0:.0f}s)", flush=True)
    # --- generalist static: mixed kappa, small tanh net, weight decay ---
    Xg = rng.standard_normal((20000, d)); kg = rng.uniform(-1, 1, 20000); Yg = y_true(Xg, A, kg)[:, 0] if False else y_true(Xg, A, 0.0)[:, 0] * 0
    # mixed-kappa labels need per-sample kappa:
    u = Xg @ A.T; Yg = psi(u) + np.sqrt(np.maximum(kg, 0)) * np.sign(u[:, 0])
    static = mlp(d, [32, 32], torch.nn.Tanh).to(DEV)
    train(static, Xg, Yg[:, None], epochs=2500, lr=1e-3, wd=1e-3)
    # --- expert's near-nullspace direction (bottom eigenvector of E[J^T J] on mu_ref) ---
    Xr = rng.standard_normal((4000, d)); G = grad(expert, Xr)
    evals, evecs = np.linalg.eigh(G.T @ G / len(G))
    v_null = evecs[:, 0]
    print(f"[N1] J^T J eigenvalues (smallest 6): {np.round(evals[:6], 4)}  | largest {evals[-1]:.3f}", flush=True)
    L_y = float(np.quantile(y_jac_norm_bound(rng.standard_normal((20000, d)), A), 0.999))
    print(f"[N1] L_y prior (99.9% quantile of ||grad y||) = {L_y:.3f}", flush=True)

    # dedicated static for the misaligned scenario: generalist that learned the weak feature
    kappa_m = 0.4
    Xm = rng.standard_normal((20000, d)); Ym = y_true(Xm, A, -1.0)[:, 0] + kappa_m * (Xm @ v_null) + 0.5   # generalist has bias 0.5
    static_m = mlp(d, [32, 32], torch.nn.Tanh).to(DEV)
    train(static_m, Xm, Ym[:, None], epochs=2500, lr=1e-3, wd=1e-3)

    eps = 0.15
    alpha = 2.0
    n_ref, n_stream = 500, 2000
    modes = {
        "S1-nullspace-aligned": ("nullspace", -1.0, np.linspace(0, 4, 9), {}),
        "S2-nullspace-misaligned": ("nullspace", -1.0, np.linspace(0, 4, 9), dict(kappa_m=kappa_m, static_m=static_m)),
        "S3-extrapolation": ("scale", -1.0, np.linspace(0, 1.0, 11), {}),
        "S4-pitchfork": ("pitchfork", None, np.linspace(-1, 1, 21), {}),   # kappa := rho
    }
    rows_all, info_all = [], []
    for name, (mode, kappa_fixed, rhos, kw) in modes.items():
        sc = NeuralScenario(expert, static, A, v_null, L_y, mode, **kw)
        e_ref_mean = float(np.mean(np.linalg.norm(sc.f(Xr) - sc.y(Xr, -1.0), axis=1)))
        es_ref = float(np.mean(np.linalg.norm(sc.s(Xr) - sc.y(Xr, -1.0), axis=1)))
        print(f"[N1] {name}: e_ref={e_ref_mean:.4f}  e_static(ref)={es_ref:.4f}", flush=True)
        for rep in range(3):
            rng2 = np.random.default_rng(100 + rep)
            X_ref = sc.sample_ref(n_ref, rng2); e_ref = np.linalg.norm(sc.f(X_ref) - sc.y(X_ref, -1.0), axis=1)
            for rho in rhos:
                kappa = kappa_fixed if kappa_fixed is not None else float(rho)
                rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, kappa, eps, alpha=alpha, seed=rep,
                                         n_stream=n_stream, L_y_llc=L_y)
                info.update(scenario=name, rep=rep, eps=eps, K_star_theory=float(sc.gradnorm(Xr).max()))
                for r_ in rows: r_.update(scenario=name, rep=rep, rho=rho, kappa=kappa, eps=eps)
                rows_all += rows; info_all.append(info)
            print(f"[N1]   {name} rep {rep} done  t={time.time()-t0:.0f}s", flush=True)
    # --- pushforward identity check + c_loc vs c_sec ---
    sc = NeuralScenario(expert, static, A, v_null, L_y, "scale")
    Xa = sc.sample_ref(400, np.random.default_rng(5)); Xb = (1.5) * sc.sample_ref(400, np.random.default_rng(6))
    w_lp = w1_cost(cost_secant(sc.f(Xa), sc.f(Xb)))
    w_sorted = w1_nd(sc.f(Xa).ravel(), sc.f(Xb).ravel())
    c_loc = cost_local(sc.jac(Xa), Xa, Xb); c_sec = cost_secant(sc.f(Xa), sc.f(Xb))
    checks = dict(w_sec_lp=float(w_lp), w_sec_sorted=float(w_sorted), w_loc=float(w1_cost(c_loc)),
                  w_euclid=float(w1_nd(Xa, Xb)),
                  corr_loc_sec=float(np.corrcoef(c_loc.ravel(), c_sec.ravel())[0, 1]),
                  ratio_loc_sec_median=float(np.median(c_loc.ravel() / np.maximum(c_sec.ravel(), 1e-12))))
    pd.DataFrame([checks]).to_csv(os.path.join(OUT, "identity_checks.csv"), index=False)
    print("[N1] identity checks:", {k: round(v, 4) for k, v in checks.items()}, flush=True)
    # gradient statistics on reference vs escape (B2)
    Xe = 1.6 * sc.sample_ref(2000, np.random.default_rng(7))
    gstats = dict(grad_ref_q=[float(q) for q in np.quantile(sc.gradnorm(Xr), [0.5, 0.9, 0.99, 1.0])],
                  grad_escape_q=[float(q) for q in np.quantile(sc.gradnorm(Xe), [0.5, 0.9, 0.99, 1.0])])
    pd.DataFrame([gstats]).to_csv(os.path.join(OUT, "grad_stats.csv"), index=False)
    print("[N1] grad stats:", gstats, flush=True)
    pd.DataFrame(rows_all).to_csv(os.path.join(OUT, "raw_neural.csv"), index=False)
    pd.DataFrame(info_all).to_csv(os.path.join(OUT, "info_neural.csv"), index=False)
    torch.save({"expert": expert.state_dict(), "static": static.state_dict(), "A": A, "v_null": v_null}, os.path.join(OUT, "models.pt"))
    print(f"[N1] done, {len(rows_all)} rows, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
