import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_lib as R

MODELS = ["M0_hazard_mean", "M1_logspeed_K1", "M2_cheb_K2", "C3_cheb_K3", "M5_surface_prior"]
PAIRS = [("M2_cheb_K2", "M0_hazard_mean"), ("M5_surface_prior", "M0_hazard_mean"), ("M5_surface_prior", "M2_cheb_K2"),
         ("NESTED_K", "M0_hazard_mean"), ("NESTED_K", "M2_cheb_K2"), ("M1_logspeed_K1", "M0_hazard_mean")]


def signflip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    stat = np.abs((signs * d).mean(axis=1))
    return float((stat >= abs(d.mean()) - 1e-15).mean())


def rmse_ci_by_site(pr, B=2000, seed=0):
    d = {s: x.err.values ** 2 for s, x in pr.groupby("site")}
    keys = list(d)
    rng = np.random.default_rng(seed)
    f = lambda L: float(np.sqrt(np.mean(np.concatenate(L))))
    out = []
    for _ in range(B):
        draw = rng.choice(len(keys), size=len(keys), replace=True)
        out.append(f([d[keys[i]] for i in draw]))
    return f(list(d.values())), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "events.csv"))
    ap.add_argument("--out", default="results_events")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    B_tab, B_wild, n_perm, B_ci = (200, 199, 200, 200) if a.quick else (2000, 4999, 2000, 2000)
    np.random.seed(0)

    ev = pd.read_csv(a.events)
    ev["width_m"], ev["depth_m"] = 0.88, 0.06
    print("events", len(ev), "hazards", ev.hazard_id.nunique(), "sites", ev.site.nunique())

    loro = R.pv.cv_groups(ev, "ride", MODELS)
    losite = R.pv.cv_groups(ev, "site", MODELS)
    nested, chosen = R.pv.nested_select_K(ev)
    losite_all = pd.concat([losite, nested], ignore_index=True)
    chosen.to_csv(os.path.join(a.out, "nested_K_choices.csv"), index=False)
    t_loro, t_site = R.pv.rmse_table(loro), R.pv.rmse_table(losite_all)
    t_loro["scheme"], t_site["scheme"] = "ride (new speeds, known hazards)", "site (new hazards)"
    cvt = pd.concat([t_loro, t_site], ignore_index=True)
    cis = []
    for sch, pr in (("site (new hazards)", losite_all), ("ride (new speeds, known hazards)", loro)):
        for m, x in pr.groupby("model", sort=False):
            _, lo, hi = rmse_ci_by_site(x, B_ci)
            cis.append(dict(model=m, scheme=sch, rmse_lo=lo, rmse_hi=hi))
    cvt.merge(pd.DataFrame(cis), on=["model", "scheme"], how="left").to_csv(os.path.join(a.out, "cv_summary.csv"), index=False)

    sq = losite_all.assign(se=losite_all.err ** 2).groupby(["model", "site"]).se.mean().unstack(0)
    rows = []
    for p, q in PAIRS:
        d = (sq[p] - sq[q]).values
        rows.append(dict(A=p, B=q, mean_mse_diff=float(d.mean()), n_sites=len(d), n_sites_A_better=int((d < 0).sum()), p_signflip=signflip_p(d)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "paired_tests_sites.csv"), index=False)

    R.spec_table(ev, B=B_tab, seed=1).to_csv(os.path.join(a.out, "elasticity_specifications.csv"), index=False)
    pd.DataFrame([R.cr1_and_wild(ev, o, fe, B=B_wild, seed=0) for fe in (False, True) for o in ("impact", "background", "ratio")]).to_csv(
        os.path.join(a.out, "elasticity_cluster_inference.csv"), index=False)
    pd.DataFrame(R.attenuation_table(ev)).to_csv(os.path.join(a.out, "attenuation_illustration.csv"), index=False)
    pd.concat([R.site_level_conformal(ev, m) for m in ("M0_hazard_mean", "M2_cheb_K2", "M5_surface_prior")]).to_csv(
        os.path.join(a.out, "conformal_site_level_events.csv"), index=False)
    vo_df, vo_sum = R.variance_orders(ev, n_perm=n_perm, seed=0)
    vo_df.to_csv(os.path.join(a.out, "variance_decomposition_orders.csv"), index=False)
    with open(os.path.join(a.out, "variance_decomposition_summary.json"), "w") as f:
        json.dump({k: v for k, v in vo_sum.items() if k != "null"}, f, indent=1, default=float)
    print("done", a.out)


if __name__ == "__main__":
    main()
