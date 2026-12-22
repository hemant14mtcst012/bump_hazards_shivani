import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_lib as R


def _js(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results_revision")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = a.quick
    B_tab, B_sens, B_wild = (200, 100, 199) if q else (2000, 1000, 4999)
    n_perm, n_plc, B_blk = (200, 200, 50) if q else (2000, 4000, 500)
    np.random.seed(0)

    rides, P = R.load_all(a.root)


    ev = R.event_table(P)
    ev["width_m"], ev["depth_m"] = 0.88, 0.06
    ev.to_csv(os.path.join(a.out, "events_rebuilt.csv"), index=False)
    thin = R.thinned_pexc(P, ev, n_phase=20, seed=0)
    plc = R.placebo_null(P, ev, n_rep=n_plc, seed=0)
    blk = R.block_bootstrap_pexc(P, ev, B=B_blk, seed=0)
    plc_d = plc[0]
    bm = np.asarray(blk[0] if isinstance(blk, tuple) else blk, dtype=float)
    c05, c10 = (bm < 0.05).sum(1), (bm < 0.10).sum(1)
    summ = dict(thin=dict(counts05=thin["counts05"].tolist(), counts10=thin["counts10"].tolist(), m_thin_median=thin["m_thin_median"],
                          m_thin_min=thin["m_thin_min"], m_thin_max=thin["m_thin_max"], min_p_median=thin["min_attainable_p_median"]),
                placebo=plc_d,
                block=dict(count05_mean=float(c05.mean()), count05_q025=float(np.quantile(c05, .025)), count05_q975=float(np.quantile(c05, .975)),
                           count10_mean=float(c10.mean()), count10_q025=float(np.quantile(c10, .025)), count10_q975=float(np.quantile(c10, .975))))
    with open(os.path.join(a.out, "exceedance_summary_raw.json"), "w") as f:
        json.dump(summ, f, indent=1, default=_js)


    rules = [("primary: run +/-0.25 s, D=2 s, tol=1.0, same road type", {}), ("exclusion D=0.5 s", dict(D=50)), ("exclusion D=1 s", dict(D=100)),
             ("exclusion D=2 s", dict(D=200)), ("exclusion D=4 s", dict(D=400)), ("exclusion D=8 s", dict(D=800)),
             ("speed tolerance 0.5 m/s", dict(tol0=0.5)), ("speed tolerance 2 m/s", dict(tol0=2.0)), ("speed tolerance 99 m/s", dict(tol0=99.0)),
             ("road type not matched", dict(same_road=False)), ("background = median of lowest 90% of windows", dict(trim=0.9)),
             ("background = median of lowest 75% of windows", dict(trim=0.75)), ("background stride 1.0 s", dict(stride=100))]
    pd.DataFrame([R.summarize_events(R.event_table(P, **kw), nm, B=B_sens) for nm, kw in rules]).to_csv(
        os.path.join(a.out, "background_rule_sensitivity.csv"), index=False)


    wins = [("run +/-0.25 s", dict(window="runpad", param=0.25)), ("run +/-0 s", dict(window="runpad", param=0.0)),
            ("run +/-0.5 s", dict(window="runpad", param=0.5)), ("run +/-1 s", dict(window="runpad", param=1.0))]
    wins += [(f"fixed {d} s", dict(window="fixed", param=d)) for d in (0.5, 1, 1.5, 2, 3)]
    rows = [R.summarize_events(R.event_table(P, **kw), nm, B=B_sens) for nm, kw in wins]
    for d in (0.5, 1, 2):
        rows.append(R.summarize_events(R.event_table_peak_matched(P, d), f"peak-centred {d} s", B=B_sens))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "event_window_sensitivity.csv"), index=False)


    st = R.spec_table(ev, B=B_tab, seed=1)
    st.to_csv(os.path.join(a.out, "elasticity_specifications.csv"), index=False)
    sub = {"impact, dash sensor": ("sensor", R.event_table(P, sensor="dash")), "impact, below sensor": ("sensor", R.event_table(P, sensor="below")),
           "impact, left side": ("side", R.event_table(P, sides=("left",))), "impact, right side": ("side", R.event_table(P, sides=("right",))),
           "impact, cobble bumps only": ("surface", ev[ev.surface == "cobble"])}
    rows_ = []
    for lab, (grp, e_) in sub.items():
        r_ = R.pv.elasticity(e_, "impact", False, B=B_tab, seed=1)
        rows_.append(dict(label=lab, group=grp, n=len(e_), est=r_["est"], lo=r_["lo"], hi=r_["hi"], n_boot=B_tab))
    pd.DataFrame(rows_).to_csv(os.path.join(a.out, "elasticity_subsets.csv"), index=False)
    vr = ev.groupby("hazard_id").speed_mps.agg(lambda x: x.max() / x.min())
    med = float(vr.median())
    narrow = {"all 22 hazards": vr.index, "drop hazards with v-ratio <1.10": vr.index[vr >= 1.10],
              f"hazards with v-ratio >= median ({med:.2f})": vr.index[vr >= med], f"hazards with v-ratio < median ({med:.2f})": vr.index[vr < med]}
    nrows = []
    for lab, hz_ in narrow.items():
        e_ = ev[ev.hazard_id.isin(hz_)]
        t_ = R.spec_table(e_, B=B_tab, seed=1).set_index(["spec", "outcome"])
        g_ = lambda sp, oc, c: float(t_.loc[(sp, oc), c])
        nrows.append(dict(subset=lab, n_hazards=len(hz_), n_events=len(e_), n_sites=e_.site.nunique(),
                          imp=g_("no ride FE", "impact", "est"), imp_lo=g_("no ride FE", "impact", "lo"), imp_hi=g_("no ride FE", "impact", "hi"),
                          bg=g_("no ride FE", "background", "est"), bg_lo=g_("no ride FE", "background", "lo"), bg_hi=g_("no ride FE", "background", "hi"),
                          ratio=g_("no ride FE", "ratio", "est"), ratio_lo=g_("no ride FE", "ratio", "lo"), ratio_hi=g_("no ride FE", "ratio", "hi"),
                          imp_fe=g_("with ride FE", "impact", "est"), bg_fe=g_("with ride FE", "background", "est"), ratio_fe=g_("with ride FE", "ratio", "est")))
    pd.DataFrame(nrows).to_csv(os.path.join(a.out, "elasticity_narrow_speed_hazards.csv"), index=False)
    pd.DataFrame([R.cr1_and_wild(ev, o, fe, B=B_wild, seed=0) for fe in (False, True) for o in ("impact", "background", "ratio")]).to_csv(
        os.path.join(a.out, "elasticity_cluster_inference.csv"), index=False)
    pd.DataFrame(R.attenuation_table(ev)).to_csv(os.path.join(a.out, "attenuation_illustration.csv"), index=False)


    pd.concat([R.site_level_conformal(ev, m) for m in ("M0_hazard_mean", "M2_cheb_K2", "M5_surface_prior")]).to_csv(
        os.path.join(a.out, "conformal_site_level_events.csv"), index=False)


    vo_df, vo_sum = R.variance_orders(ev, n_perm=n_perm, seed=0)
    vo_df.to_csv(os.path.join(a.out, "variance_decomposition_orders.csv"), index=False)
    with open(os.path.join(a.out, "variance_decomposition_summary.json"), "w") as f:
        json.dump({k: v for k, v in vo_sum.items() if k != "null"}, f, indent=1, default=float)


    th, dd, pos, D = R.site_thresholds(P)
    th.to_csv(os.path.join(a.out, "site_threshold_sensitivity.csv"), index=False)
    print("done", a.out)


if __name__ == "__main__":
    main()
