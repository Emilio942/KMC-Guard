"""Analysis helpers: best-threshold summaries (with check cost), gap closure, K* curves."""
from __future__ import annotations
import numpy as np
import pandas as pd

POLICIES = ["AlwaysOff", "Euclid", "Sens-sec", "Sens-loc", "Hybrid", "TriggerOnly",
            "LLC-Hybrid", "LLC-only", "RandomCheck", "Oracle", "AlwaysOn"]


def with_check_cost(df, lam):
    df = df.copy()
    df["net"] = df["delta"] - lam * df["check_rate"]
    return df


def _avg_random(d):
    idc = [c for c in ["scenario", "rep", "rho", "kappa", "theta_deg", "policy", "param", "sub"] if c in d.columns]
    num = ["net", "delta", "check_rate", "gap", "coverage", "fn_mass", "fp_mass", "e_active"]
    d = d[idc + num]
    gk = [c for c in idc if c not in ("sub",)]
    rc = d[d.policy == "RandomCheck"].groupby(gk, dropna=False)[num].mean().reset_index()
    rc["sub"] = ""
    other = d[d.policy != "RandomCheck"]
    return pd.concat([other, rc[idc + num]], ignore_index=True)


def best_per_stream(df, lam=0.05, policies=None):
    """Per-stream upper envelope: best net-Delta over params/sub for each stream.
    (Unrealistic -- threshold re-selected per stream -- but measures metric informativeness.)"""
    d = with_check_cost(df, lam)
    if policies is not None:
        d = d[d.policy.isin(policies)]
    d = _avg_random(d)
    g = d.groupby(["scenario", "rep", "rho", "kappa", "policy", "sub"], dropna=False)
    bs = d.loc[g.net.idxmax()].drop(columns=["sub"]).reset_index(drop=True)
    g2 = bs.groupby(["scenario", "rep", "rho", "kappa", "policy"])
    b = bs.loc[g2.net.idxmax().values].reset_index(drop=True)
    return b


def best_global(df, lam=0.05, group_cols=("scenario", "kappa")):
    """Realistic protocol: ONE (param, sub) per (group_cols, policy), chosen to maximise the
    mean net-Delta over all streams in the group; then evaluated per stream.
    Returns (per-stream rows at the chosen setting, chosen settings)."""
    d = _avg_random(with_check_cost(df, lam))
    keys = [*group_cols, "policy", "param", "sub"]
    m = d.groupby(keys, dropna=False).agg(net=("net", "mean"), check_rate=("check_rate", "mean")).reset_index()
    best = m.loc[m.groupby([*group_cols, "policy"]).net.idxmax()].reset_index(drop=True)
    out = d.merge(best[keys], on=keys)
    return out, best


def stream_table(out):
    keys = ["scenario", "policy", "rho", "kappa"] + (["theta_deg"] if "theta_deg" in out.columns else [])
    agg = out.groupby(keys, dropna=False).agg(net=("net", "mean"), delta=("delta", "mean"), gap=("gap", "mean"),
                                coverage=("coverage", "mean"), e_active=("e_active", "mean"),
                                fn_mass=("fn_mass", "mean"), fp_mass=("fp_mass", "mean"),
                                check_rate=("check_rate", "mean")).reset_index()
    return agg


def scenario_table(out, best):
    """Policy-level summary over the whole scenario sweep."""
    keys = ["scenario", "policy"]
    agg = out.groupby(keys).agg(net=("net", "mean"), delta=("delta", "mean"), gap=("gap", "mean"),
                                fn_mass=("fn_mass", "mean"), fp_mass=("fp_mass", "mean"),
                                check_rate=("check_rate", "mean")).reset_index()
    b = best.copy(); b["param"] = b["param"].round(4)
    agg = agg.merge(b[keys + ["param", "sub"]], on=keys, how="left")
    return agg


def policy_table(best, extra_keys=()):
    keys = ["scenario", "policy", "rho", "kappa", *extra_keys]
    agg = best.groupby(keys).agg(net=("net", "mean"), delta=("delta", "mean"), gap=("gap", "mean"),
                                 coverage=("coverage", "mean"), e_active=("e_active", "mean"),
                                 fn_mass=("fn_mass", "mean"), fp_mass=("fp_mass", "mean"),
                                 check_rate=("check_rate", "mean")).reset_index()
    return agg


def pareto(df, scenario, policy, lam_grid=None):
    """Pareto front of (check_rate, delta) over all params for a policy, per stream, then
    averaged over reps/rhos.  Returns DataFrame [check_rate, delta] sorted."""
    d = df[(df.scenario == scenario) & (df.policy == policy)]
    if lam_grid is None:
        lam_grid = np.r_[0.0, np.logspace(-3, 0, 40)]
    out = []
    for lam in lam_grid:
        dd = d.copy(); dd["net"] = dd.delta - lam * dd.check_rate
        best = dd.loc[dd.groupby(["rep", "rho", "kappa"]).net.idxmax()]
        out.append((best.check_rate.mean(), best.delta.mean()))
    p = pd.DataFrame(out, columns=["check_rate", "delta"]).sort_values("check_rate")
    return p.drop_duplicates("check_rate")


def gap_closure(agg, scenario, base="Euclid", pol="Sens-sec", value="net"):
    a = agg[(agg.scenario == scenario)]
    piv = a.pivot_table(index=["rho", "kappa"], columns="policy", values=value)
    if base not in piv or pol not in piv:
        return np.nan
    return float((piv[pol].values - piv[base].values).sum() / (piv["Oracle"].values - piv[base].values).sum())


def hybrid_k_curve(df, scenario, lam=0.05, rho_subset=None, kappa_subset=None):
    """Hybrid net-Delta vs K* (best pre-filter), averaged over reps/rhos."""
    d = df[(df.scenario == scenario) & (df.policy == "Hybrid")].copy()
    d["K"] = d["sub"].str.replace("K=", "", regex=False).astype(float)
    d["net"] = d.delta - lam * d.check_rate
    if rho_subset is not None:
        d = d[d.rho.isin(rho_subset)]
    if kappa_subset is not None:
        d = d[d.kappa.isin(kappa_subset)]
    g = d.groupby(["rep", "rho", "kappa", "K"]).net.max().reset_index()
    g = g.groupby(["rho", "kappa", "K"]).net.mean().reset_index()
    orc = df[(df.scenario == scenario) & (df.policy == "Oracle")].groupby(["rho", "kappa"]).delta.mean()
    euc = df[(df.scenario == scenario) & (df.policy == "Euclid")].copy()
    euc["net"] = euc.delta
    euc = euc.loc[euc.groupby(["rep", "rho", "kappa"]).net.idxmax()].groupby(["rho", "kappa"]).net.mean()
    g["oracle"] = [orc.loc[(r.rho, r.kappa)] for _, r in g.iterrows()]
    g["euclid_best"] = [euc.loc[(r.rho, r.kappa)] for _, r in g.iterrows()]
    return g
