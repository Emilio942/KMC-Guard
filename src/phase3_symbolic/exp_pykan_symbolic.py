"""Phase 3 (Tool 6: pykan — Kolmogorov-Arnold Networks) —
1D-Spline Decomposition, Automated Symbolic Formula Extraction, and
Out-of-Distribution Extrapolation Benchmark (vs. ReLU MLP) on E4, N1, and Scaling Laws.

Tasks:
  K1a (E4 1D Extrapolation, y = sin(3x) on [-1,1], extrapolate to [1, 2.5]):
      Compare ReLU MLP vs Spline-KAN vs Symbolic-KAN (after auto_symbolic) across noise sigma in {0, 0.05, 0.15}.
  K1b (N1 4D Active-Subspace Target, psi(u) = sin(u1)*cos(u2) + 0.5*sin(2*u3) - 0.3*tanh(u4)):
      Compare ReLU MLP vs Additive KAN vs MultKAN (with multiplicative nodes) + auto_symbolic on
      in-distribution and S3 scale extrapolation (1+rho)*u!
  K2  (Head-to-Head Scaling-Law Benchmark against SymRegg & PhySO):
      Train KAN + auto_symbolic on the EXACT SAME train/test splits of F1-CritRadius and F2-VilleStop!

Outputs:
  results/phase3_symbolic/pykan_extrapolation.csv
  results/phase3_symbolic/pykan_formulas.json & .md
"""
from __future__ import annotations

import json, os, sys, time, warnings
import numpy as np
import pandas as pd
import sympy as sp
import torch
from kan import KAN

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float32)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "phase3_symbolic")
os.makedirs(OUT, exist_ok=True)
CKPT_DIR = os.path.join(OUT, "_kan_tmp")
os.makedirs(CKPT_DIR, exist_ok=True)


def r2_score(yt, yp):
    yt, yp = np.asarray(yt).ravel(), np.asarray(yp).ravel()
    return float(1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - np.mean(yt)) ** 2), 1e-12))


def train_relu_mlp(X_tr, y_tr, hidden=(64, 64), epochs=1200, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    layers, last = [], X_tr.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(last, h), torch.nn.ReLU()]
        last = h
    layers += [torch.nn.Linear(last, 1)]
    mod = torch.nn.Sequential(*layers)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    Yt = torch.tensor(y_tr.reshape(-1, 1), dtype=torch.float32)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    mod.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((mod(Xt) - Yt) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
    mod.eval()
    return mod


def eval_sympy_expr(expr, var_names: list[str], X: np.ndarray) -> np.ndarray:
    syms = [sp.Symbol(nm) for nm in var_names]
    # pykan uses x_1, x_2, ... as default symbol names
    kan_syms = [sp.Symbol(f"x_{i + 1}") for i in range(X.shape[1])]
    try:
        fn = sp.lambdify(kan_syms, expr, modules=["numpy"])
        args = [X[:, j] for j in range(X.shape[1])]
        out = fn(*args)
        out = np.broadcast_to(np.asarray(out, dtype=float), (len(X),)).copy()
        return np.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
    except Exception:
        return np.zeros(len(X))


# ===========================================================================
# K1a: E4 1-D Extrapolation Benchmark (y = sin(3x), noise sweep)
# ===========================================================================
def run_k1a_e4_extrapolation():
    t0 = time.time()
    rng = np.random.default_rng(0)
    X_in = np.linspace(-1.0, 1.0, 300)[:, None]
    X_ood = np.linspace(1.0, 2.5, 200)[:, None]
    y_in_clean = np.sin(3.0 * X_in[:, 0])
    y_ood_clean = np.sin(3.0 * X_ood[:, 0])

    rows = []
    formulas = []
    lib = ["x", "x^2", "x^3", "sin", "cos", "exp", "tanh"]

    for sig in [0.0, 0.05, 0.15]:
        y_tr = y_in_clean + rng.normal(0.0, sig, size=len(X_in))

        # 1. ReLU MLP baseline
        mlp = train_relu_mlp(X_in, y_tr, hidden=(64, 64), epochs=1000, seed=0)
        with torch.no_grad():
            p_in_mlp = mlp(torch.tensor(X_in, dtype=torch.float32)).numpy().ravel()
            p_ood_mlp = mlp(torch.tensor(X_ood, dtype=torch.float32)).numpy().ravel()
        rows.append(dict(
            task="K1a-E4-1D", noise=sig, model="ReLU-MLP",
            rmse_in=float(np.sqrt(np.mean((p_in_mlp - y_in_clean) ** 2))),
            rmse_ood=float(np.sqrt(np.mean((p_ood_mlp - y_ood_clean) ** 2))),
            r2_in=r2_score(y_in_clean, p_in_mlp),
            r2_ood=r2_score(y_ood_clean, p_ood_mlp),
        ))

        # 2. Spline-KAN (width=[1, 1], direct 1D spline!)
        ds = dict(
            train_input=torch.tensor(X_in, dtype=torch.float32),
            train_label=torch.tensor(y_tr[:, None], dtype=torch.float32),
            test_input=torch.tensor(X_ood, dtype=torch.float32),
            test_label=torch.tensor(y_ood_clean[:, None], dtype=torch.float32),
        )
        model = KAN(width=[1, 1], grid=8, k=3, seed=0, auto_save=False, ckpt_path=CKPT_DIR)
        model.fit(ds, opt="LBFGS", steps=40, lamb=0.001, log=-1)
        with torch.no_grad():
            p_in_sp = model(ds["train_input"]).numpy().ravel()
            p_ood_sp = model(ds["test_input"]).numpy().ravel()
        rows.append(dict(
            task="K1a-E4-1D", noise=sig, model="Spline-KAN",
            rmse_in=float(np.sqrt(np.mean((p_in_sp - y_in_clean) ** 2))),
            rmse_ood=float(np.sqrt(np.mean((p_ood_sp - y_ood_clean) ** 2))),
            r2_in=r2_score(y_in_clean, p_in_sp),
            r2_ood=r2_score(y_ood_clean, p_ood_sp),
        ))

        # 3. Symbolic-KAN (auto_symbolic + refine affine parameters!)
        model.auto_symbolic(lib=lib, verbose=0)
        model.fit(ds, opt="LBFGS", steps=30, lamb=0.0, log=-1)
        sym_f = model.symbolic_formula()[0][0]
        with torch.no_grad():
            p_in_sym = model(ds["train_input"]).numpy().ravel()
            p_ood_sym = model(ds["test_input"]).numpy().ravel()
        rows.append(dict(
            task="K1a-E4-1D", noise=sig, model="Symbolic-KAN",
            rmse_in=float(np.sqrt(np.mean((p_in_sym - y_in_clean) ** 2))),
            rmse_ood=float(np.sqrt(np.mean((p_ood_sym - y_ood_clean) ** 2))),
            r2_in=r2_score(y_in_clean, p_in_sym),
            r2_ood=r2_score(y_ood_clean, p_ood_sym),
        ))
        formulas.append(dict(
            task=f"K1a-E4(noise={sig})",
            true="sin(3*x_1)",
            formula=str(sym_f),
            rmse_in=float(np.sqrt(np.mean((p_in_sym - y_in_clean) ** 2))),
            rmse_ood=float(np.sqrt(np.mean((p_ood_sym - y_ood_clean) ** 2))),
            r2_ood=r2_score(y_ood_clean, p_ood_sym),
        ))
        print(f"[K1a E4 noise={sig}] ReLU OOD RMSE={rows[-3]['rmse_ood']:.4f} | Spline-KAN OOD={rows[-2]['rmse_ood']:.4f} | Symbolic-KAN OOD={rows[-1]['rmse_ood']:.5f} | formula={sym_f}")

    print(f"  [K1a done in {time.time() - t0:.1f}s]")
    return rows, formulas


# ===========================================================================
# K1b: N1 4-D Active-Subspace Target (Additive KAN vs MultKAN vs ReLU MLP)
# ===========================================================================
def run_k1b_n1_4d():
    t0 = time.time()
    rng = np.random.default_rng(1)
    def psi(U):
        return np.sin(U[:, 0]) * np.cos(U[:, 1]) + 0.5 * np.sin(2.0 * U[:, 2]) - 0.3 * np.tanh(U[:, 3])

    X_tr = rng.uniform(-1.5, 1.5, size=(1200, 4))
    y_tr = psi(X_tr)
    X_in = rng.uniform(-1.5, 1.5, size=(500, 4))
    y_in = psi(X_in)
    # OOD extrapolation: 1.7x radial scale outside [-1.5, 1.5]^4!
    X_ood = rng.standard_normal((500, 4)) * 2.2
    y_ood = psi(X_ood)

    rows, formulas = [], []

    # 1. ReLU MLP baseline
    mlp = train_relu_mlp(X_tr, y_tr, hidden=(128, 128), epochs=1200, lr=2e-3, seed=0)
    with torch.no_grad():
        p_in = mlp(torch.tensor(X_in, dtype=torch.float32)).numpy().ravel()
        p_ood = mlp(torch.tensor(X_ood, dtype=torch.float32)).numpy().ravel()
    rows.append(dict(
        task="K1b-N1-4D", noise=0.0, model="ReLU-MLP",
        rmse_in=float(np.sqrt(np.mean((p_in - y_in) ** 2))),
        rmse_ood=float(np.sqrt(np.mean((p_ood - y_ood) ** 2))),
        r2_in=r2_score(y_in, p_in), r2_ood=r2_score(y_ood, p_ood),
    ))

    ds = dict(
        train_input=torch.tensor(X_tr, dtype=torch.float32),
        train_label=torch.tensor(y_tr[:, None], dtype=torch.float32),
        test_input=torch.tensor(X_in, dtype=torch.float32),
        test_label=torch.tensor(y_in[:, None], dtype=torch.float32),
    )
    X_ood_t = torch.tensor(X_ood, dtype=torch.float32)

    # 2. MultKAN (width=[4, [2, 1], 1]: 2 additive + 1 multiplicative node -> matches sin(u1)*cos(u2) + additive!)
    for m_name, width in [("Additive-KAN([4,4,1])", [4, 4, 1]), ("MultKAN([4,[2,1],1])", [4, [2, 1], 1])]:
        try:
            kan_m = KAN(width=width, grid=6, k=3, seed=0, auto_save=False, ckpt_path=CKPT_DIR)
            kan_m.fit(ds, opt="LBFGS", steps=40, lamb=0.002, lamb_entropy=2.0, log=-1)
            with torch.no_grad():
                pin_s = kan_m(ds["test_input"]).numpy().ravel()
                pood_s = kan_m(X_ood_t).numpy().ravel()
            rows.append(dict(
                task="K1b-N1-4D", noise=0.0, model=f"{m_name}-Spline",
                rmse_in=float(np.sqrt(np.mean((pin_s - y_in) ** 2))),
                rmse_ood=float(np.sqrt(np.mean((pood_s - y_ood) ** 2))),
                r2_in=r2_score(y_in, pin_s), r2_ood=r2_score(y_ood, pood_s),
            ))
            kan_m = kan_m.prune(node_th=0.03, edge_th=0.03)
            kan_m.auto_symbolic(lib=["x", "x^2", "sin", "cos", "tanh"], verbose=0)
            kan_m.fit(ds, opt="LBFGS", steps=30, lamb=0.0, log=-1)
            sym_f = kan_m.symbolic_formula()[0][0]
            with torch.no_grad():
                pin_y = kan_m(ds["test_input"]).numpy().ravel()
                pood_y = kan_m(X_ood_t).numpy().ravel()
            rows.append(dict(
                task="K1b-N1-4D", noise=0.0, model=f"{m_name}-Symbolic",
                rmse_in=float(np.sqrt(np.mean((pin_y - y_in) ** 2))),
                rmse_ood=float(np.sqrt(np.mean((pood_y - y_ood) ** 2))),
                r2_in=r2_score(y_in, pin_y), r2_ood=r2_score(y_ood, pood_y),
            ))
            formulas.append(dict(
                task=f"K1b-N1-4D({m_name})",
                true="sin(x_1)*cos(x_2) + 0.5*sin(2*x_3) - 0.3*tanh(x_4)",
                formula=str(sym_f),
                rmse_in=float(np.sqrt(np.mean((pin_y - y_in) ** 2))),
                rmse_ood=float(np.sqrt(np.mean((pood_y - y_ood) ** 2))),
                r2_ood=r2_score(y_ood, pood_y),
            ))
            print(f"[K1b {m_name}] Spline in/OOD={rows[-2]['rmse_in']:.4f}/{rows[-2]['rmse_ood']:.4f} | Sym in/OOD={rows[-1]['rmse_in']:.4f}/{rows[-1]['rmse_ood']:.4f} | R2_ood={rows[-1]['r2_ood']:.4f}")
            print(f"    formula: {str(sym_f)[:160]}")
        except Exception as exc:
            print(f"[K1b {m_name}] FAILED: {exc}")
            formulas.append(dict(task=f"K1b-N1-4D({m_name})", error=str(exc)))

    print(f"  [K1b done in {time.time() - t0:.1f}s]")
    return rows, formulas


# ===========================================================================
# K2: Head-to-Head Scaling-Law Benchmark vs SymRegg & PhySO (F1 & F2!)
# ===========================================================================
def run_k2_scaling_laws():
    t0 = time.time()
    formulas = []
    # Load the exact same datasets generated by exp_scaling_laws.py (wait if needed or build inline)
    f1_path = os.path.join(OUT, "scaling_dataset_f1_crit_radius.csv")
    f2_path = os.path.join(OUT, "scaling_dataset_f2_ville.csv")
    if not (os.path.exists(f1_path) and os.path.exists(f2_path)):
        print("[K2] scaling datasets not found yet; skipping K2")
        return formulas

    df1 = pd.read_csv(f1_path)
    X1 = df1[["L_y", "Ds", "alpha", "lam"]].values
    y1 = df1["rho0_crit"].values
    X1_tr, y1_tr, X1_te, y1_te = X1[:110], y1[:110], X1[110:], y1[110:]

    df2 = pd.read_csv(f2_path)
    rng_sp = np.random.default_rng(7)
    perm2 = rng_sp.permutation(len(df2))
    n2_tr = int(0.70 * len(df2))
    X2 = df2[["gamma", "sig", "Ldel"]].values
    y2 = df2["E_tau"].values
    X2_tr, y2_tr = X2[perm2[:n2_tr]], y2[perm2[:n2_tr]]
    X2_te, y2_te = X2[perm2[n2_tr:]], y2[perm2[n2_tr:]]

    for task, Xtr, ytr, Xte, yte, width, vnames in [
        ("F1-CritRadius", X1_tr, y1_tr, X1_te, y1_te, [4, [2, 1], 1], ["L_y", "Ds", "alpha", "lam"]),
        ("F2-VilleStop", X2_tr, y2_tr, X2_te, y2_te, [3, [2, 1], 1], ["gamma", "sig", "Ldel"]),
    ]:
        t1 = time.time()
        # Standardize y slightly for stable LBFGS? Keep raw for clean direct symbolic formula (or log-space for multiplicative!)
        ds = dict(
            train_input=torch.tensor(Xtr, dtype=torch.float32),
            train_label=torch.tensor(ytr[:, None], dtype=torch.float32),
            test_input=torch.tensor(Xte, dtype=torch.float32),
            test_label=torch.tensor(yte[:, None], dtype=torch.float32),
        )
        try:
            km = KAN(width=width, grid=5, k=3, seed=0, auto_save=False, ckpt_path=CKPT_DIR)
            km.fit(ds, opt="LBFGS", steps=40, lamb=0.002, log=-1)
            with torch.no_grad():
                p_tr_sp = km(ds["train_input"]).numpy().ravel()
                p_te_sp = km(ds["test_input"]).numpy().ravel()
            r2_sp_te = r2_score(yte, p_te_sp)

            km.auto_symbolic(lib=["x", "x^2", "1/x", "1/x^2", "sqrt", "exp", "log"], verbose=0)
            km.fit(ds, opt="LBFGS", steps=30, lamb=0.0, log=-1)
            sym_f = km.symbolic_formula()[0][0]
            with torch.no_grad():
                p_tr_sy = km(ds["train_input"]).numpy().ravel()
                p_te_sy = km(ds["test_input"]).numpy().ravel()
            r2_tr_sy = r2_score(ytr, p_tr_sy)
            r2_te_sy = r2_score(yte, p_te_sy)
            rmse_te_sy = float(np.sqrt(np.mean((p_te_sy - yte) ** 2)))

            # Rename x_1..x_k -> variable names
            f_str = str(sym_f)
            for idx in range(len(vnames), 0, -1):
                f_str = f_str.replace(f"x_{idx}", vnames[idx - 1])

            entry = dict(
                tool="pykan", task=task, spline_r2_test=r2_sp_te,
                r2_train=r2_tr_sy, r2_test=r2_te_sy, rmse_test=rmse_te_sy,
                time_s=round(time.time() - t1, 2), formula=f_str,
            )
            formulas.append(entry)
            print(f"[pykan | {task}] Spline R2_te={r2_sp_te:.4f} | Symbolic R2_tr={r2_tr_sy:.4f}, R2_te={r2_te_sy:.4f}, RMSE_te={rmse_te_sy:.4f}")
            print(f"    formula: {f_str[:160]}")
        except Exception as exc:
            print(f"[pykan | {task}] FAILED: {exc}")
            formulas.append(dict(tool="pykan", task=task, error=str(exc)))

    print(f"  [K2 done in {time.time() - t0:.1f}s]")
    return formulas


def main():
    r1, f1 = run_k1a_e4_extrapolation()
    r2, f2 = run_k1b_n1_4d()
    f3 = run_k2_scaling_laws()

    pd.DataFrame(r1 + r2).to_csv(os.path.join(OUT, "pykan_extrapolation.csv"), index=False)
    all_f = f1 + f2 + f3
    with open(os.path.join(OUT, "pykan_formulas.json"), "w") as fp:
        json.dump(all_f, fp, indent=2)
    with open(os.path.join(OUT, "pykan_formulas.md"), "w") as fp:
        fp.write("# Phase 3 (Tool 6: pykan) — Symbolic Extraction & Extrapolation\n\n")
        for item in all_f:
            fp.write(f"- **{item.get('task')}**: `{item.get('formula', item.get('error'))}` "
                     f"(OOD/test $R^2$={item.get('r2_ood', item.get('r2_test', 'N/A'))})\n")
    print("\n=== PYKAN EXTRAPOLATION SUMMARY ===")
    print(pd.DataFrame(r1 + r2).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
