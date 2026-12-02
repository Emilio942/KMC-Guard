"""Print summary tables for the synthetic experiments."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analyze import best_per_stream, policy_table, pareto, gap_closure, hybrid_k_curve

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
LAM = 0.05
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "synthetic")
SHOW = ["AlwaysOff", "Euclid", "Sens-sec", "Hybrid", "TriggerOnly", "LLC-Hybrid", "LLC-only", "RandomCheck", "Oracle", "AlwaysOn"]


def load(tag):
    return (pd.read_csv(os.path.join(RES, f"raw_{tag}.csv")), pd.read_csv(os.path.join(RES, f"info_{tag}.csv")))


def summary(df, info, scen, by=("rho",)):
    d = df[df.scenario == scen]; i = info[info.scenario == scen]
    best = best_per_stream(d, LAM)
    agg = policy_table(best)
    kappas = sorted(agg.kappa.unique())
    for k in kappas:
        a = agg[agg.kappa == k]
        for val in ["net", "check_rate", "fn_mass", "fp_mass"]:
            piv = a.pivot_table(index=by[0], columns="policy", values=val).round(3)
            piv = piv[[c for c in SHOW if c in piv]]
            print(f"\n[{scen}] kappa={k}  --- {val} ---")
            print(piv.iloc[::max(1, len(piv) // 8)].to_string())
    print(f"\n[{scen}] gap closure (Sens-sec vs Euclid, net): {gap_closure(agg, scen):.3f}")
    cols = [c for c in ["rho", "kappa", "w1", "w1c_sec", "e_ref_mean", "e_mean", "de", "competent", "delta_star",
                        "Khat_max", "Khat_ref_max", "LLC_max", "auc_Khat", "auc_LLC", "auc_Khat_escape", "auc_LLC_escape",
                        "frac_escape", "frac_overturn", "lam_al"] if c in i.columns]
    print(f"\n[{scen}] stream info (mean over reps):")
    print(i.groupby(["rho", "kappa"])[cols[2:]].mean().round(3).iloc[::max(1, i.groupby(['rho','kappa']).ngroups // 10)].to_string())


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        df, info = load(tag)
        for scen in sorted(df.scenario.unique()):
            summary(df, info, scen)
            print("\n" + "=" * 100 + "\n")
