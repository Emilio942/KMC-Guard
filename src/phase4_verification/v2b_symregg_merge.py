"""Run 60 clean SymRegg restarts (15 x 4 tasks) with the correct SymRegg(gen=1500) API,
merge seamlessly with the existing 28 PhySO + 40 pykan runs in v2_sr_multiseed_raw.json,
and recompute v2_sr_multiseed_summary.csv & v2_sr_multiseed_meta.json (with exact p-values).
"""
from __future__ import annotations

import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase4_verification")

from src.phase4_verification.v2_sr_multiseed_and_hard_f1 import (
    build_f1_dataset, build_f2_ville_hq, load_f3_collapse,
    run_symregg_seed, bootstrap_ci,
)


def main():
    t0 = time.perf_counter()
    raw_path = os.path.join(OUT, "v2_sr_multiseed_raw.json")
    meta_path = os.path.join(OUT, "v2_sr_multiseed_meta.json")
    existing = json.load(open(raw_path))
    meta_old = json.load(open(meta_path))

    # Keep all PhySO (28) and pykan (40) records untouched!
    kept = [r for r in existing if r["tool"] != "SymRegg"]
    print(f"Kept {len(kept)} existing PhySO + pykan records; running 60 SymRegg runs...", flush=True)

    tasks = [
        ("F1-Standard", build_f1_dataset(False), ["L_y", "Ds", "alpha", "lam"]),
        ("F1-HardNonlinear", build_f1_dataset(True), ["L_y", "Ds", "alpha", "lam"]),
        ("F2-VilleStop-HQ", build_f2_ville_hq(), ["gam", "sig", "Ldel"]),
        ("F3-Collapse", load_f3_collapse(), ["m", "r", "sigma"]),
    ]

    sr_records = []
    for tname, (X_tr, y_tr, X_te, y_te), X_names in tasks:
        print(f"\n--- SymRegg 15 independent subsampled seeds: {tname} ---", flush=True)
        for s in range(15):
            if s == 0:
                Xs, ys = X_tr, y_tr
            else:
                rng_s = np.random.default_rng(7000 + s * 31)
                idx_s = rng_s.choice(len(X_tr), int(0.90 * len(X_tr)), replace=False)
                Xs, ys = X_tr[idx_s], y_tr[idx_s]
            rec = run_symregg_seed(tname, s, Xs, ys, X_te, y_te, X_names)
            sr_records.append(rec)
            ood_m = rec.get("ood_rescaling", {}).get("min_r2_across_400x", float("nan"))
            z3_ok = rec.get("z3_audit", {}).get("passed_all", None)
            print(f"  [SymRegg | {tname:16s} | s={s:2d}] R2_te={rec['r2_test']:+.4f} | 400x_min={ood_m:+.3f} | "
                  f"Z3={z3_ok} | broken_pred={rec.get('broken_predict_r2', float('nan')):+.3f} | {rec.get('formula','')[:65]}", flush=True)

    all_records = kept + sr_records
    with open(raw_path, "w") as fp:
        json.dump(all_records, fp, indent=2)

    # Recompute full summary table & Mann-Whitney U p-values
    summary_rows = []
    for tname, _, _ in tasks:
        for tool in ["PhySO", "SymRegg", "pykan"]:
            sub = [r for r in all_records if r["task"] == tname and r["tool"] == tool]
            n_tot = len(sub)
            n_ok = sum(1 for r in sub if r["status"] == "ok" and np.isfinite(r["r2_test"]))
            crash_rate = 1.0 - n_ok / max(n_tot, 1)
            r2s = [r["r2_test"] for r in sub if r["status"] == "ok" and np.isfinite(r["r2_test"])]
            mean_r2, ci_lo, ci_hi = bootstrap_ci(r2s)
            med_r2 = float(np.median(r2s)) if r2s else float("nan")
            best_r2 = float(np.max(r2s)) if r2s else float("nan")
            best_f = max([r for r in sub if r["status"] == "ok" and np.isfinite(r["r2_test"])],
                         key=lambda x: x["r2_test"], default={}).get("formula", "")

            ood_mins = [r["ood_rescaling"]["min_r2_across_400x"] for r in sub
                        if "ood_rescaling" in r and np.isfinite(r["ood_rescaling"]["min_r2_across_400x"])]
            ood_pass_frac = float(np.mean([v >= 0.90 for v in ood_mins])) if ood_mins else float("nan")
            ood_med = float(np.median(ood_mins)) if ood_mins else float("nan")
            z3_pass_frac = float(np.mean([bool(r["z3_audit"].get("passed_all", False)) for r in sub if "z3_audit" in r])) if any("z3_audit" in r for r in sub) else float("nan")
            mean_t = float(np.mean([r["time_s"] for r in sub])) if sub else 0.0

            summary_rows.append(dict(
                task=tname, tool=tool, n_seeds=n_tot, crash_rate=round(crash_rate, 3),
                r2_mean=round(mean_r2, 4), r2_ci_lo=round(ci_lo, 4), r2_ci_hi=round(ci_hi, 4),
                r2_median=round(med_r2, 4), r2_best=round(best_r2, 4),
                ood_400x_median=round(ood_med, 4) if np.isfinite(ood_med) else None,
                ood_400x_pass90_rate=round(ood_pass_frac, 3) if np.isfinite(ood_pass_frac) else None,
                z3_pass_rate=round(z3_pass_frac, 3) if np.isfinite(z3_pass_frac) else None,
                mean_time_s=round(mean_t, 2),
                best_formula=best_f[:140],
            ))

    pvals = {}
    for tname, _, _ in tasks:
        p_r2 = [r["r2_test"] for r in all_records if r["task"] == tname and r["tool"] == "PhySO" and np.isfinite(r["r2_test"])]
        s_r2 = [r["r2_test"] for r in all_records if r["task"] == tname and r["tool"] == "SymRegg" and np.isfinite(r["r2_test"])]
        if len(p_r2) >= 3 and len(s_r2) >= 3:
            _, pv = stats.mannwhitneyu(p_r2, s_r2, alternative="two-sided")
            pvals[f"{tname}_test_r2_PhySO_vs_SymRegg"] = float(pv)
        if tname.startswith("F1"):
            p_ood = [r["ood_rescaling"]["min_r2_across_400x"] for r in all_records if r["task"] == tname and r["tool"] == "PhySO" and "ood_rescaling" in r]
            s_ood = [r["ood_rescaling"]["min_r2_across_400x"] for r in all_records if r["task"] == tname and r["tool"] == "SymRegg" and "ood_rescaling" in r]
            p_ood = [v if np.isfinite(v) else -1e9 for v in p_ood]
            s_ood = [v if np.isfinite(v) else -1e9 for v in s_ood]
            if len(p_ood) >= 3 and len(s_ood) >= 3:
                _, pv_o = stats.mannwhitneyu(p_ood, s_ood, alternative="greater")
                pvals[f"{tname}_400x_OOD_PhySO_gt_SymRegg"] = float(pv_o)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(OUT, "v2_sr_multiseed_summary.csv"), index=False)
    meta_old["pvalues"] = pvals
    meta_old["summary"] = summary_rows
    meta_old["symregg_merge_time_s"] = round(time.perf_counter() - t0, 1)
    with open(meta_path, "w") as fp:
        json.dump(meta_old, fp, indent=2)

    print("\n=== UPDATED COMPLETE SUITE V2 SUMMARY (PhySO + SymRegg + pykan) ===")
    print(df_sum[["task", "tool", "n_seeds", "crash_rate", "r2_mean", "r2_ci_lo", "r2_ci_hi", "ood_400x_median", "ood_400x_pass90_rate", "z3_pass_rate"]].to_string(index=False))
    print("\nP-values:", json.dumps(pvals, indent=2))


if __name__ == "__main__":
    main()
