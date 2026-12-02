"""Fair, Bug-Fixed High-Budget Evaluation of SymRegg 1.0.4 across F1, F2, F3.

Workaround for two upstream bugs discovered in symregg 1.0.4:
  1. SymRegg.predict() calls evaluate_best_model() which blindly picks results.iloc[-1]
     (largest expression) even when optimization diverges (e.g. R2 = -21313!).
     Fix: select best_idx = results['loss_train'].idxmin() and call evaluate_model(best_idx, X).
  2. SymRegg.get_model() raises NameError ('string' not imported).
     Fix: parse results.loc[best_idx, ['Expression', 'theta']] directly.

Runs 3 independent trials x gen=2000 per target (takes ~10s total) on the exact same
train/test splits as PhySO and pykan, and reports BOTH the best-by-loss model and
the compact Pareto model (size <= 10).
"""
from __future__ import annotations

import json, os, sys, time
import numpy as np
import pandas as pd
from symregg import SymRegg

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "phase3_symbolic")


def r2_score(yt, yp):
    yt, yp = np.asarray(yt).ravel(), np.asarray(yp).ravel()
    if not np.all(np.isfinite(yp)):
        return float("-inf")
    return float(1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - np.mean(yt)) ** 2), 1e-12))


def format_expr(expr_str: str, theta_str: str, var_names: list[str]) -> str:
    s = str(expr_str)
    thetas = []
    if isinstance(theta_str, str) and theta_str.strip():
        for tok in theta_str.replace("[", "").replace("]", "").replace(";", " ").split():
            try:
                thetas.append(float(tok))
            except ValueError:
                pass
    for i in range(len(var_names) - 1, -1, -1):
        s = s.replace(f"x{i}", var_names[i])
    for i in range(len(thetas) - 1, -1, -1):
        s = s.replace(f"t{i}", f"{thetas[i]:.4g}")
    return s


def eval_row(sr: SymRegg, row_idx: int, X: np.ndarray) -> np.ndarray:
    try:
        y = sr.evaluate_model(row_idx, X)
        y = np.broadcast_to(np.asarray(y, dtype=float), (len(X),)).copy()
        return y
    except Exception:
        return np.full(len(X), np.nan)


def fit_best_symregg(name: str, Xtr, ytr, Xte, yte, var_names: list[str],
                     nonterminals: str, max_size: int = 16, gen: int = 2000, n_restarts: int = 3) -> dict:
    t0 = time.time()
    best_overall = None
    best_compact = None

    for restart in range(n_restarts):
        sr = SymRegg(gen=gen, alg="BestFirst", maxSize=max_size, nonterminals=nonterminals,
                     loss="MSE", optIter=80, optRepeat=2, simplify=False)
        sr.fit(Xtr, ytr)
        df = sr.results.copy()
        # Filter finite training losses
        df_ok = df[np.isfinite(df["loss_train"]) & (df["loss_train"] < 1e8)]
        if len(df_ok) == 0:
            continue

        # 1. Best overall by loss_train
        idx_b = int(df_ok["loss_train"].idxmin())
        yp_tr = eval_row(sr, idx_b, Xtr)
        yp_te = eval_row(sr, idx_b, Xte)
        cand = dict(
            restart=restart, size=int(df.loc[idx_b, "size"]),
            r2_train=r2_score(ytr, yp_tr), r2_test=r2_score(yte, yp_te),
            rmse_test=float(np.sqrt(np.mean((yte - yp_te) ** 2))) if np.all(np.isfinite(yp_te)) else float("inf"),
            loss_train=float(df.loc[idx_b, "loss_train"]),
            formula=format_expr(df.loc[idx_b, "Expression"], df.loc[idx_b, "theta"], var_names),
            raw_numpy=str(df.loc[idx_b, "Numpy"]),
            theta=str(df.loc[idx_b, "theta"]),
            # Also record what broken sr.predict() would have given!
            broken_predict_r2_test=r2_score(yte, sr.predict(Xte)),
        )
        if best_overall is None or cand["loss_train"] < best_overall["loss_train"]:
            best_overall = cand

        # 2. Best compact (size <= 10)
        df_sm = df_ok[df_ok["size"] <= 10]
        if len(df_sm) > 0:
            idx_s = int(df_sm["loss_train"].idxmin())
            yp_tr_s = eval_row(sr, idx_s, Xtr)
            yp_te_s = eval_row(sr, idx_s, Xte)
            cand_s = dict(
                size=int(df.loc[idx_s, "size"]),
                r2_train=r2_score(ytr, yp_tr_s), r2_test=r2_score(yte, yp_te_s),
                rmse_test=float(np.sqrt(np.mean((yte - yp_te_s) ** 2))) if np.all(np.isfinite(yp_te_s)) else float("inf"),
                loss_train=float(df.loc[idx_s, "loss_train"]),
                formula=format_expr(df.loc[idx_s, "Expression"], df.loc[idx_s, "theta"], var_names),
            )
            if best_compact is None or cand_s["loss_train"] < best_compact["loss_train"]:
                best_compact = cand_s

    dt = time.time() - t0
    print(f"[SymRegg-Fair | {name}] t={dt:.1f}s | Best: R2_tr={best_overall['r2_train']:.5f}, R2_te={best_overall['r2_test']:.5f}, size={best_overall['size']}")
    print(f"    Best formula   : {best_overall['formula']}")
    if best_compact:
        print(f"    Compact (<=10) : R2_te={best_compact['r2_test']:.5f}, size={best_compact['size']} -> {best_compact['formula']}")
    return dict(task=name, time_s=round(dt, 2), best=best_overall, compact=best_compact)


def main():
    df1 = pd.read_csv(os.path.join(OUT, "scaling_dataset_f1_crit_radius.csv"))
    X1, y1 = df1[["L_y", "Ds", "alpha", "lam"]].values, df1["rho0_crit"].values

    df2 = pd.read_csv(os.path.join(OUT, "scaling_dataset_f2_ville.csv"))
    rng_sp = np.random.default_rng(7)
    perm2 = rng_sp.permutation(len(df2)); n2_tr = int(0.70 * len(df2))
    X2, y2 = df2[["gamma", "sig", "Ldel"]].values, df2["E_tau"].values

    df3 = pd.read_csv(os.path.join(OUT, "scaling_dataset_f3_collapse.csv"))
    perm3 = rng_sp.permutation(len(df3)); n3_tr = int(0.70 * len(df3))
    X3, y3 = df3[["m", "r", "sigma"]].values, df3["collapse"].values

    out = [
        fit_best_symregg("F1-CritRadius", X1[:110], y1[:110], X1[110:], y1[110:],
                         ["L_y", "Ds", "alpha", "lam"], "add,sub,mul,div,exp,log,sqrt", max_size=18, gen=2000),
        fit_best_symregg("F2-VilleStop", X2[perm2[:n2_tr]], y2[perm2[:n2_tr]], X2[perm2[n2_tr:]], y2[perm2[n2_tr:]],
                         ["gamma", "sig", "Ldel"], "add,sub,mul,div,sqrt,log", max_size=16, gen=2000),
        fit_best_symregg("F3-Collapse", X3[perm3[:n3_tr]], y3[perm3[:n3_tr]], X3[perm3[n3_tr:]], y3[perm3[n3_tr:]],
                         ["m", "r", "sigma"], "add,sub,mul,div,exp,log,sqrt,power", max_size=16, gen=2000),
    ]
    with open(os.path.join(OUT, "symregg_fair.json"), "w") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()
