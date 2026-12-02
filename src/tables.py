"""Build all summary tables from the raw synthetic results -> results/synthetic/tables/."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analyze import best_global, stream_table, with_check_cost, _avg_random

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "synthetic")
TAB = os.path.join(RES, "tables"); os.makedirs(TAB, exist_ok=True)
LAM = 0.05
GROUP = {  # group columns for the global-threshold protocol
    "E1-aligned-nullspace": ("scenario",), "E2-misaligned-nullspace": ("scenario", "kappa"),
    "E3-mixed-drift": ("scenario",), "E4-extrapolation": ("scenario",), "E5-offset": ("scenario",),
    "E6-pitchfork": ("scenario",), "E7-kink": ("scenario", "kappa"),
}
ORDER = ["AlwaysOff", "Euclid", "Sens-sec", "Sens-loc", "Hybrid", "TriggerOnly", "LLC-Hybrid",
         "LLC-only", "RandomCheck", "Oracle", "AlwaysOn"]


def load_raw():
    tags = ["all"] if os.path.exists(os.path.join(RES, "raw_all.csv")) else ["lin", "e4", "e5", "e6", "e7"]
    df = pd.concat([pd.read_csv(os.path.join(RES, f"raw_{t}.csv")) for t in tags], ignore_index=True)
    info = pd.concat([pd.read_csv(os.path.join(RES, f"info_{t}.csv")) for t in tags], ignore_index=True)
    return df, info


def pareto_curve(df, scen, policy, lam_grid=None):
    d = df[(df.scenario == scen) & (df.policy == policy)].copy()
    if "theta_deg" in d.columns and d["theta_deg"].isna().all():
        d = d.drop(columns=["theta_deg"])
    d = _avg_random(with_check_cost(d, 0.0))
    if lam_grid is None:
        lam_grid = np.r_[0.0, np.logspace(-4, 0.3, 60)]
    rows = []
    for lam in lam_grid:
        dd = d.copy(); dd["net"] = dd.delta - lam * dd.check_rate
        g = dd.groupby(["rep", "rho", "kappa"] + (["theta_deg"] if "theta_deg" in dd.columns else []))
        b = dd.loc[g.net.idxmax()]
        rows.append(dict(lam=lam, check_rate=b.check_rate.mean(), delta=b.delta.mean()))
    p = pd.DataFrame(rows).sort_values("check_rate")
    return p.drop_duplicates("check_rate")


def k_curve(df, scen, lam=LAM, trigger="Hybrid"):
    d = df[(df.scenario == scen) & (df.policy == trigger)].copy()
    if "theta_deg" in d.columns and d["theta_deg"].isna().all():
        d = d.drop(columns=["theta_deg"])
    d["net"] = d.delta - lam * d.check_rate
    d["K"] = d["sub"].str.replace("K=", "", regex=False).astype(float)
    g = d.groupby(["rep", "rho", "kappa", "K"]).net.max().reset_index()       # best pre-filter
    g = g.groupby(["rho", "kappa", "K"]).net.mean().reset_index()
    orc = df[(df.scenario == scen) & (df.policy == "Oracle")].groupby(["rho", "kappa"]).delta.mean()
    euc = df[(df.scenario == scen) & (df.policy == "Euclid")]
    euc = euc.loc[euc.groupby(["rep", "rho", "kappa"]).delta.idxmax()].groupby(["rho", "kappa"]).delta.mean()
    g["oracle"] = [orc.loc[(r.rho, r.kappa)] for _, r in g.iterrows()]
    g["euclid_best"] = [euc.loc[(r.rho, r.kappa)] for _, r in g.iterrows()]
    return g


def main():
    df, info = load_raw()
    summaries, chosen = [], []
    for scen in GROUP:
        d = df[df.scenario == scen].copy()
        if d["theta_deg"].isna().all():
            d = d.drop(columns=["theta_deg"])
        out, best = best_global(d, LAM, group_cols=GROUP[scen])
        st = stream_table(out)
        st.to_csv(os.path.join(TAB, f"stream_{scen}.csv"), index=False)
        i = info[info.scenario == scen]
        i.to_csv(os.path.join(TAB, f"info_{scen}.csv"), index=False)
        b = best.copy()
        b["scenario"] = scen
        chosen.append(b)
        sm = out.groupby("policy").agg(net=("net", "mean"), delta=("delta", "mean"), gap=("gap", "mean"),
                                       check_rate=("check_rate", "mean"), fn_mass=("fn_mass", "mean"),
                                       fp_mass=("fp_mass", "mean")).reset_index()
        base = sm.loc[sm.policy == "Euclid", "net"].iloc[0] if "Euclid" in set(sm.policy) else np.nan
        orc = sm.loc[sm.policy == "Oracle", "net"].iloc[0]
        for _, r in sm.iterrows():
            summaries.append(dict(scenario=scen, policy=r.policy, net=r.net, delta=r.delta, gap=r.gap,
                                  check_rate=r.check_rate, fn_mass=r.fn_mass, fp_mass=r.fp_mass,
                                  gap_closure_vs_euclid=(r.net - base) / (orc - base) if (orc - base) > 1e-9 else np.nan))
        if scen in ("E4-extrapolation", "E5-offset", "E7-kink"):
            kc = k_curve(df, scen, LAM, "Hybrid"); kc.to_csv(os.path.join(TAB, f"kcurve_{scen}.csv"), index=False)
            for pol in ("Hybrid", "LLC-Hybrid", "RandomCheck"):
                pareto_curve(df, scen, pol).to_csv(os.path.join(TAB, f"pareto_{scen}_{pol}.csv"), index=False)
    S = pd.DataFrame(summaries)
    S["policy"] = pd.Categorical(S.policy, ORDER, ordered=True)
    S = S.sort_values(["scenario", "policy"])
    S.to_csv(os.path.join(TAB, "summary_all.csv"), index=False)
    pd.concat(chosen).to_csv(os.path.join(TAB, "chosen_settings.csv"), index=False)
    # markdown
    with open(os.path.join(TAB, "summary_all.md"), "w") as f:
        for scen, g in S.groupby("scenario", sort=False):
            f.write(f"\n### {scen}\n\n")
            f.write(g.drop(columns="scenario").to_markdown(index=False, floatfmt=".3f"))
    print(S.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
