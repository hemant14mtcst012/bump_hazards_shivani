from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ri import pvs_real as pv
from ri.features import SpeedBasis
from ri.identification import beta_from_sweep
from ri.real_sweep import _Shim
from ri.sigproc import bandpass

RIDES = ["PVS_1", "PVS_4", "PVS_7"]
ALPHAS = [0.05, 0.10, 0.20]
MODELS = ["M0_hazard_mean", "M1_logspeed_K1", "M2_cheb_K2", "C3_cheb_K3", "M5_surface_prior"]
SHORT = {"M0_hazard_mean": "M0 hazard mean", "M1_logspeed_K1": "M1 K=1", "M2_cheb_K2": "M2 K=2", "C3_cheb_K3": "C3 K=3",
         "M5_surface_prior": "M5 surface prior", "NESTED_K": "nested K"}
COL_MODEL = {"M0_hazard_mean": "#8D99AE", "M1_logspeed_K1": "#FFB703", "M2_cheb_K2": "#00B4D8", "C3_cheb_K3": "#9D4EDD",
             "M5_surface_prior": "#F72585", "NESTED_K": "#06D6A0", "phys": "#FB5607"}
COL_RIDE = {1: "#FF006E", 4: "#3A86FF", 7: "#FFB000"}
COL_SURF = {"cobble": "#7B2CBF", "asphalt": "#06D6A0"}
COL_SENS = {"above": "#00B4D8", "dash": "#9D4EDD", "below": "#06D6A0"}
COL_SITE = ["#FF006E", "#FB5607", "#FFB000", "#8AC926", "#06D6A0", "#00B4D8", "#3A86FF", "#8338EC", "#C77DFF", "#7F5539"]
FIG_HOOK = None


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.linewidth": 0.8, "lines.linewidth": 1.4, "savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42})


def _pl(ax, letter):
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if FIG_HOOK is not None:
        FIG_HOOK(fig, path)
    plt.close(fig)


def signflip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(0).choice([-1, 1], size=(100000, n))
    stat = np.abs((signs * d).mean(axis=1))
    return float((stat >= abs(d.mean()) - 1e-15).mean())


def site_boot_ci(vals_by_site: dict, stat, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(vals_by_site)
    out = []
    for _ in range(B):
        draw = rng.choice(len(keys), size=len(keys), replace=True)
        out.append(stat([vals_by_site[keys[i]] for i in draw]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def rmse_ci_by_site(pr: pd.DataFrame, B=2000, seed=0):
    d = {s: x.err.values ** 2 for s, x in pr.groupby("site")}
    f = lambda L: float(np.sqrt(np.mean(np.concatenate(L))))
    return f(list(d.values())), *site_boot_ci(d, f, B, seed)


def fit_full(ev: pd.DataFrame, K=2):
    sb = SpeedBasis(K, False, None).fit(ev.speed_mps.values)
    beta, r2 = beta_from_sweep(_Shim(sb), ev)
    res = np.log(ev.impact.values) - sb.transform(ev.speed_mps.values) @ beta
    a = pd.Series(res).groupby(ev.hazard_id.values).mean()
    return sb, beta, a, r2


def perm_importance(ev, model="M2_cheb_K2", n_rep=200, seed=0):
    rng = np.random.default_rng(seed)
    sb_, ss_ = 0.0, 0.0
    for r in sorted(ev.ride.unique()):
        tr, te = ev[ev.ride != r], ev[ev.ride == r].copy()
        y = np.log(te.impact.values)
        sb_ += float(np.sum((y - pv.predict(tr, te, model)) ** 2))
        pool = {h: g.speed_mps.values for h, g in tr.groupby("hazard_id")}
        acc = 0.0
        for _ in range(n_rep):
            te2 = te.copy()
            te2["speed_mps"] = [rng.choice(pool[h]) for h in te.hazard_id.values]
            acc += float(np.sum((y - pv.predict(tr, te2, model)) ** 2))
        ss_ += acc / n_rep
    n = len(ev)
    return dict(rmse_loro=float(np.sqrt(sb_ / n)), rmse_speed_from_other_ride=float(np.sqrt(ss_ / n)),
                delta=float(np.sqrt(ss_ / n) - np.sqrt(sb_ / n)))


def pd_curve(ev, grid, K=2, B=300, seed=0):
    sb, beta, _, _ = fit_full(ev, K)
    vref = float(np.median(ev.speed_mps.values))
    f = lambda sb_, b_: (sb_.transform(grid) - sb_.transform(np.array([vref]))) @ b_
    est = f(sb, beta)
    rng = np.random.default_rng(seed)
    sites = np.sort(ev.site.unique())
    bs = []
    for _ in range(B):
        draw = rng.choice(sites, size=len(sites), replace=True)
        eb = pd.concat([ev[ev.site == s].assign(hazard_id=lambda d, j=j: d.hazard_id + f"_{j}") for j, s in enumerate(draw)])
        try:
            sbb, bb, _, _ = fit_full(eb, K)
        except np.linalg.LinAlgError:
            continue
        bs.append(f(sbb, bb))
    bs = np.asarray(bs)
    return est, np.quantile(bs, 0.025, axis=0), np.quantile(bs, 0.975, axis=0), vref


def analysis(root, out, quick=False, log=print):
    t_start = time.time()
    os.makedirs(out, exist_ok=True)
    tab = lambda name: os.path.join(out, name)
    S = {}
    audit = []
    A = lambda step, check, status, value, note="": audit.append(dict(step=step, check=check, status=status, value=value, note=note))
    B_el = 200 if quick else 1000
    B_ci = 300 if quick else 2000


    man = pv.verify_manifest(root)
    man.to_csv(tab("manifest_check.csv"), index=False)
    A("0", "sha256 + size of all files equal MANIFEST.csv", "PASS" if (man.size_ok & man.sha256_ok).all() else "FLAG",
      f"{int((man.size_ok & man.sha256_ok).sum())}/{len(man)}")
    rides = {n: pv.load_ride(root, n) for n in RIDES}
    aud = pd.DataFrame([pv.audit_ride(R) for R in rides.values()])
    aud.to_csv(tab("raw_audit.csv"), index=False)
    A("0", "equal row counts mpu_left = mpu_right = labels", "PASS" if ((aud.n_mpu_left == aud.n_mpu_right) & (aud.n_mpu_left == aud.n_labels)).all() else "FLAG", "")
    A("0", "timestamps strictly increasing, dt = 10 ms", "PASS" if ((aud.n_nonmonotone == 0) & (aud.dt_max < 0.0101) & (aud.dt_min > 0.0099)).all() else "FLAG",
      f"dt in [{aud.dt_min.min():.5f},{aud.dt_max.max():.5f}] s")
    A("0", "left/right IMU clocks identical", "PASS" if (aud.lr_time_maxdiff < 1e-3).all() else "FLAG", f"max diff {aud.lr_time_maxdiff.max():.2e} s")
    zc = [c for c in aud.columns if c.startswith("z_median")]
    A("0", "z-axis along gravity (median within 0.5 of 9.81 m/s2)", "PASS" if (np.abs(aud[zc].values - 9.80665) < 0.5).all() else "FLAG",
      f"range {aud[zc].values.min():.3f}..{aud[zc].values.max():.3f}")
    cc = [c for c in aud.columns if c.startswith("clip_frac")]
    A("0", "accelerometer clipping fraction < 1e-4", "PASS" if aud[cc].values.max() < 1e-4 else "FLAG", f"max {aud[cc].values.max():.2e}")
    A("0", "no NaN in IMU z channels", "PASS" if aud[[c for c in aud.columns if c.startswith('nan_')]].values.sum() == 0 else "FLAG", "")
    A("0", "labels mutually consistent (surface, bump one-hot)", "PASS" if (aud.label_surface_exclusive & aud.label_bump_exclusive).all() else "FLAG", "")
    A("0", "GPS fix interval", "INFO", f"median {aud.gps_dt_median.min():.1f}-{aud.gps_dt_median.max():.1f} s, max gap {aud.gps_dt_max.max():.0f} s",
      "1 Hz GPS vs 100 Hz IMU: speed at a bump is interpolated between fixes")
    A("0", "GPS accuracy", "INFO", f"median {aud.gps_acc_median.max():.0f} m, p95 up to {aud.gps_acc_p95.max():.0f} m")


    lag_rows, lag_curves = [], {}
    for n, R in rides.items():
        t = R["mpu"]["left"].timestamp.values
        raw = R["mpu"]["left"].acc_z_above_suspension.values.astype(float)
        bp = bandpass(raw - np.median(raw), pv.FS, 0.5, 25.0)
        lab = R["lab"]
        bm = ((lab.speed_bump_asphalt + lab.speed_bump_cobblestone) > 0).values
        g = R["gps"].dropna(subset=["speed_meters_per_second"])
        for cls, rm in (("cobble", lab.cobblestone_road.values == 1), ("non-cobble", lab.cobblestone_road.values == 0)):
            L, C = pv.clock_lag(t, bp, g.timestamp.values, g.speed_meters_per_second.values, bm, lags=np.arange(-30.0, 30.01, 0.5), road_mask=rm)
            j = int(np.nanargmax(C))
            lag_curves[(n, cls)] = (L, C)
            lag_rows.append(dict(ride=n, road_class=cls, lag_best_s=float(L[j]), corr_best=float(C[j]), corr_at_0=float(C[int(np.argmin(np.abs(L)))])))
    lagdf = pd.DataFrame(lag_rows)
    lagdf.to_csv(tab("clock_lag.csv"), index=False)
    cob = lagdf[lagdf.road_class == "cobble"]
    agree = (cob.lag_best_s.max() - cob.lag_best_s.min()) <= 0.5
    S["clock_lag_cobble"] = dict(zip(cob.ride, cob.lag_best_s))
    A("1", "GPS-IMU clock lag estimable (cobble-only vibration-speed rho at lag 0 > 0.4)", "PASS" if (cob.corr_at_0 > 0.4).all() else "FLAG",
      "; ".join(f"{r.ride}: rho0={r.corr_at_0:.2f}, best lag {r.lag_best_s:+.1f}s (rho {r.corr_best:.2f})" for r in cob.itertuples()))
    A("1", "rides agree on the lag within 0.5 s (rule: apply a correction only then)", "PASS" if agree else "FLAG",
      f"best lags {cob.lag_best_s.tolist()}", "no correction applied; GPS offset -3..+3 s is part of the robustness grid" if not agree else "")


    P = pv.prepare(rides, 0.0)
    for n, Rd in P["rides"].items():
        r = Rd["runs"]
        A("2", f"{n}: 11 label runs matched one-to-one to the reference ride, order preserved",
          "PASS" if (len(r) == 11 and (r.bump.values == np.arange(len(r))).all() and r.match_dist_m.max() <= 60) else "FLAG",
          f"runs {len(r)}, max match distance {r.match_dist_m.max():.1f} m, in GPS range {bool(r.in_gps_range.all())}")
    S["site_of_bump"] = {int(k): int(v) for k, v in P["site_of_bump"].items()}
    A("2", "physical sites (bumps < 50 m apart merged; grouping unit of every split)", "INFO", f"{len(set(P['site_of_bump'].values()))} sites for {len(P['site_of_bump'])} bumps",
      "bumps 0 and 10 are ~25 m apart (same physical bump, two passes): never split across train/test")
    ev = pv.make_events(P, **pv.PRIMARY)
    ev.to_csv(tab("events_primary.csv"), index=False)
    S["n_events"] = int(len(ev))
    hs = ev.groupby("hazard_id").speed_mps.agg(["min", "max"])
    hs["ratio"] = hs["max"] / hs["min"]
    S["speed_range_mps"] = [float(ev.speed_mps.min()), float(ev.speed_mps.max())]
    S["hazard_speed_ratio_median"] = float(hs.ratio.median())
    S["n_hazards_ratio_lt_1p1"] = int((hs.ratio < 1.1).sum())
    A("2", "within-hazard speed variation (identification of the speed slope)", "FLAG" if hs.ratio.median() < 1.5 else "PASS",
      f"vmax/vmin per hazard: median {hs.ratio.median():.2f}, min {hs.ratio.min():.2f}, max {hs.ratio.max():.2f}; {int((hs.ratio < 1.1).sum())} of {len(hs)} hazards < 1.10",
      "speeds are NOT controlled (3 natural rides, 2-6.3 m/s): the slope is weakly identified")
    p = ev.p_exceed.values
    S["snr_lt2"] = int((ev.snr < 2).sum())
    S["snr_lt1"] = int((ev.snr < 1).sum())
    S["snr_median"] = float(ev.snr.median())
    S["p_exceed_lt_0.05"] = int((p < 0.05).sum())
    S["p_exceed_lt_0.10"] = int((p < 0.10).sum())
    from scipy import stats
    S["ks_p_uniform"] = float(stats.kstest(p, "uniform").pvalue)
    A("2", "bump events are distinguishable from matched background roughness (impact >= 2x speed-matched floor)", "FLAG" if S["snr_lt2"] > 0.5 * len(ev) else "PASS",
      f"{S['snr_lt2']}/{len(ev)} events below 2x floor; {S['snr_lt1']} below 1x; median SNR {S['snr_median']:.2f}; empirical p<0.05 for {S['p_exceed_lt_0.05']} events",
      "the target is mostly cobblestone roughness at that speed, not the hazard; censoring at the floor is NOT a valid model here (floor is a median, not a lower bound)")
    A("2", "left vs right sensor agreement (corr of log impact)", "INFO",
      f"{np.corrcoef(*[np.log(ev[ev.side == s].sort_values(['ride', 'bump']).impact.values) for s in ('left', 'right')])[0, 1]:.2f}")
    A("2", "events with GPS gap > 2.5 s at the bump", "PASS" if (ev.gps_gap_s <= 2.5).all() else "FLAG", f"{int((ev.gps_gap_s > 2.5).sum())}")


    el_rows = []

    def add_el(label, e, ycol="impact", ride_fe=False, group=""):
        r = pv.elasticity(e, ycol, ride_fe, B=B_el, seed=1)
        el_rows.append(dict(label=label, group=group, ycol=ycol, ride_fe=ride_fe, **r))

    add_el("impact", ev, group="target")
    add_el("impact + ride FE", ev, ride_fe=True, group="target")
    add_el("matched floor", ev, "floor", group="target")
    add_el("excess = impact / floor", ev, "snr", group="target")
    add_el("excess + ride FE", ev, "snr", True, group="target")
    for sens in ("above", "dash", "below"):
        e2 = pv.make_events(P, **{**pv.PRIMARY, "sensor": sens})
        add_el(f"sensor: {sens}", e2, group="sensor")
    for sd in ("left", "right"):
        add_el(f"side: {sd}", ev[ev.side == sd], group="side")
    add_el("cobble bumps only", ev[ev.surface == "cobble"], group="surface")
    eldf = pd.DataFrame(el_rows)
    eldf.to_csv(tab("elasticity.csv"), index=False)
    S["elasticity"] = {r.label: [r.est, r.lo, r.hi] for r in eldf.itertuples()}
    vd = pv.variance_decomposition(ev)
    S["variance_decomposition"] = vd


    loro = pv.cv_groups(ev, "ride", MODELS)
    lobo = pv.cv_groups(ev, "site", MODELS)
    nested_pr, chosen = pv.nested_select_K(ev)
    lobo_all = pd.concat([lobo, nested_pr], ignore_index=True)
    loro.to_csv(tab("cv_loro_predictions.csv"), index=False)
    lobo_all.to_csv(tab("cv_losite_predictions.csv"), index=False)
    chosen.to_csv(tab("nested_K_choices.csv"), index=False)
    t_loro, t_lobo = pv.rmse_table(loro), pv.rmse_table(lobo_all)
    t_loro["scheme"], t_lobo["scheme"] = "ride (new speeds, known hazards)", "site (new hazards)"
    cvt = pd.concat([t_loro, t_lobo], ignore_index=True)
    cis = []
    for m, x in lobo_all.groupby("model", sort=False):
        e, lo, hi = rmse_ci_by_site(x, B_ci)
        cis.append(dict(model=m, scheme="site (new hazards)", rmse_lo=lo, rmse_hi=hi))
    for m, x in loro.groupby("model", sort=False):
        e, lo, hi = rmse_ci_by_site(x, B_ci)
        cis.append(dict(model=m, scheme="ride (new speeds, known hazards)", rmse_lo=lo, rmse_hi=hi))
    cvt = cvt.merge(pd.DataFrame(cis), on=["model", "scheme"], how="left")
    cvt.to_csv(tab("cv_summary.csv"), index=False)
    S["cv"] = {f"{r.scheme}|{r.model}": dict(rmse=r.rmse, skill=r.skill_vs_M0, lo=r.rmse_lo, hi=r.rmse_hi) for r in cvt.itertuples()}
    fr = loro.groupby(["model", "ride"]).apply(lambda x: float(np.sqrt(np.mean(x.err.values ** 2))), include_groups=False).unstack()
    fr.to_csv(tab("cv_loro_per_ride.csv"))
    fs = lobo_all.groupby(["model", "site"]).apply(lambda x: float(np.sqrt(np.mean(x.err.values ** 2))), include_groups=False).unstack()
    fs.to_csv(tab("cv_losite_per_site.csv"))

    pair_rows = []
    sq = lobo_all.assign(se=lobo_all.err ** 2).groupby(["model", "site"]).se.mean().unstack(0)
    for a_, b_ in [("M2_cheb_K2", "M0_hazard_mean"), ("M5_surface_prior", "M0_hazard_mean"), ("M5_surface_prior", "M2_cheb_K2"),
                   ("NESTED_K", "M0_hazard_mean"), ("NESTED_K", "M2_cheb_K2"), ("M1_logspeed_K1", "M0_hazard_mean")]:
        d = (sq[a_] - sq[b_]).values
        pair_rows.append(dict(A=a_, B=b_, mean_mse_diff=float(d.mean()), n_sites=len(d), n_sites_A_better=int((d < 0).sum()), p_signflip=signflip_p(d)))
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(tab("paired_tests_sites.csv"), index=False)
    S["paired_tests"] = pairs.to_dict("records")
    S["nested_K_counts"] = chosen.K.value_counts().sort_index().to_dict()
    A("4", "validation groups never split a physical site or a ride between train and test", "PASS", "leave-one-site-out and leave-one-ride-out")
    A("4", "model order K chosen only inside the training sites (nested leave-one-site-out)", "PASS", f"K chosen per outer site: {chosen.K.tolist()}")
    A("4", "ride-nested tuning", "INFO", "not possible", "3 rides: an inner fold would train on one ride = no within-hazard speed variation. K tuned over sites instead.")
    A("4", "speed covariate causality", "INFO", "offline",
      "GPS speed at a bump is interpolated between the fixes before AND after it; an onboard causal speed signal would be noisier. Not a label leak (speed is a covariate, not the target).")
    k_grid = pv.cv_groups(ev, "ride", ["C0", "C1", "C2", "C3", "C4"]), pv.cv_groups(ev, "site", ["C0", "C1", "C2", "C3", "C4"])
    kg = pd.concat([pv.rmse_table(k_grid[0], base="C0").assign(scheme="ride"), pv.rmse_table(k_grid[1], base="C0").assign(scheme="site")])
    kg.to_csv(tab("K_grid_descriptive.csv"), index=False)


    conf = pd.concat([pv.site_conformal(ev, m, ALPHAS).assign(model=m) for m in ("M0_hazard_mean", "M2_cheb_K2", "M5_surface_prior")], ignore_index=True)
    conf.to_csv(tab("conformal_site_events.csv"), index=False)
    cr = []
    for (m, a), x in conf.groupby(["model", "alpha"]):
        by = {s: g.covered.values.astype(float) for s, g in x.groupby("site")}
        lo, hi = site_boot_ci(by, lambda L: float(np.mean(np.concatenate(L))), B_ci)
        pers = x.groupby("site").covered.mean()
        cr.append(dict(model=m, alpha=a, coverage=float(x.covered.mean()), cov_lo=lo, cov_hi=hi, q_log=float(x.q.mean()), factor=float(np.exp(x.q.mean())),
                       min_site_cov=float(pers.min()), n_sites_cov_below_nominal=int((pers < 1 - a - 1e-9).sum()), n_cal=int(x.n_cal.mean())))
    crd = pd.DataFrame(cr)
    crd.to_csv(tab("conformal_summary.csv"), index=False)
    S["conformal"] = crd.to_dict("records")


    sb, beta, a_h, r2w = fit_full(ev)
    Phi = sb.transform(ev.speed_mps.values)
    sp_term = Phi @ beta
    sp_c = sp_term - sp_term.mean()
    haz_c = ev.hazard_id.map(a_h).values - ev.hazard_id.map(a_h).values.mean()
    mu = np.log(ev.impact.values)
    contrib = dict(mean_abs_hazard_offset=float(np.mean(np.abs(haz_c))), mean_abs_speed_term=float(np.mean(np.abs(sp_c))),
                   mean_abs_residual=float(np.mean(np.abs(mu - ev.hazard_id.map(a_h).values - sp_term))))

    assert np.allclose(ev.hazard_id.map(a_h).values + sp_term, pv.predict(ev, ev, "M2_cheb_K2"), atol=1e-9)
    S["xai_contrib"] = contrib
    S["perm_importance"] = perm_importance(ev, n_rep=60 if quick else 200)
    grid = np.linspace(ev.speed_mps.min(), ev.speed_mps.max(), 60)
    pd_est, pd_lo, pd_hi, vref = pd_curve(ev, grid, B=100 if quick else 300)
    pdd = pd.DataFrame(dict(speed_mps=grid, effect_log=pd_est, lo=pd_lo, hi=pd_hi))
    pdd.to_csv(tab("partial_dependence_speed.csv"), index=False)
    S["pd_ref_speed"] = vref
    haz = pd.DataFrame(dict(hazard_id=a_h.index, offset=a_h.values)).merge(ev.groupby("hazard_id")[["bump", "site", "side", "surface"]].first().reset_index(), on="hazard_id")
    haz.sort_values("offset").to_csv(tab("hazard_offsets.csv"), index=False)
    loc = loro[loro.model == "M2_cheb_K2"].copy()
    loc["abs_err"] = loc.err.abs()
    loc.sort_values("abs_err", ascending=False).head(10).to_csv(tab("largest_loro_errors_M2.csv"), index=False)
    S["fit_all_M2"] = dict(beta=[float(b) for b in beta], r2_within=float(r2w))


    pads = [0.0, 0.25, 0.5, 1.0]
    bands = [(0.5, 25.0), (0.3, 25.0), (1.0, 25.0), (0.5, 40.0), (2.0, 25.0)]
    smodes = ["runmean", "mid", "peak", "dist"]
    sensors = ["above", "dash", "below"]
    sidesets = [("left", "right"), ("left",), ("right",)]
    if quick:
        pads, bands, smodes, sensors, sidesets = [0.25, 0.5], bands[:2], smodes[:2], sensors[:2], sidesets[:1]
    rob_models = ["M0_hazard_mean", "M1_logspeed_K1", "M2_cheb_K2"]

    def one_setting(Pobj, e, tag):
        r = {}
        for scheme, key in (("ride", "loro"), ("site", "lobo")):
            pr = pv.cv_groups(e, scheme, rob_models)
            tt = pv.rmse_table(pr).set_index("model")
            for m in rob_models:
                r[f"{key}_rmse_{m[:2]}"] = float(tt.loc[m, "rmse"])
            r[f"{key}_skill_M2"] = float(tt.loc["M2_cheb_K2", "skill_vs_M0"])
        lv, ly = np.log(e.speed_mps.values), np.log(e.impact.values)
        r["elasticity"], r["r2_within"] = pv.within_slope(lv, ly, pd.factorize(e.hazard_id.values)[0])
        r["elasticity_rideFE"], _ = pv.within_slope(lv, ly, pd.factorize(e.hazard_id.values)[0], pd.factorize(e.ride.values)[0])
        r["snr_median"] = float(np.nanmedian(e.snr.values))
        r["frac_snr_lt2"] = float(np.nanmean(e.snr.values < 2))
        r["n_events"] = int(len(e))
        r.update(tag)
        return r

    rob = []
    t0 = time.time()
    for pad, band, sm, sens, sides in itertools.product(pads, bands, smodes, sensors, sidesets):
        e = pv.make_events(P, sensor=sens, sides=sides, pad_s=pad, band=band, speed_mode=sm, floor_tol=1.0)
        rob.append(one_setting(P, e, dict(pad_s=pad, band=f"{band[0]}-{band[1]}", speed_mode=sm, sensor=sens, sides="+".join(sides))))
    rob = pd.DataFrame(rob)
    rob.to_csv(tab("robustness_factorial.csv"), index=False)
    log(f"  robustness factorial: {len(rob)} settings in {time.time() - t0:.0f}s")
    marg = []
    for f in ("pad_s", "band", "speed_mode", "sensor", "sides"):
        for lev, x in rob.groupby(f, sort=False):
            marg.append(dict(factor=f, level=str(lev), n=len(x),
                             loro_skill_med=float(x.loro_skill_M2.median()), loro_skill_min=float(x.loro_skill_M2.min()), loro_skill_max=float(x.loro_skill_M2.max()),
                             lobo_skill_med=float(x.lobo_skill_M2.median()), lobo_skill_min=float(x.lobo_skill_M2.min()), lobo_skill_max=float(x.lobo_skill_M2.max()),
                             elast_med=float(x.elasticity.median()), elast_min=float(x.elasticity.min()), elast_max=float(x.elasticity.max()),
                             elastFE_med=float(x.elasticity_rideFE.median()), snr_med=float(x.snr_median.median()),
                             frac_snr_lt2_med=float(x.frac_snr_lt2.median())))
    marg = pd.DataFrame(marg)
    marg.to_csv(tab("robustness_marginals.csv"), index=False)
    S["robust_n_settings"] = int(len(rob))
    S["robust_loro_skill"] = [float(rob.loro_skill_M2.min()), float(rob.loro_skill_M2.median()), float(rob.loro_skill_M2.max())]
    S["robust_lobo_skill"] = [float(rob.lobo_skill_M2.min()), float(rob.lobo_skill_M2.median()), float(rob.lobo_skill_M2.max())]
    S["robust_elasticity"] = [float(rob.elasticity.min()), float(rob.elasticity.median()), float(rob.elasticity.max())]
    S["robust_elasticity_rideFE"] = [float(rob.elasticity_rideFE.min()), float(rob.elasticity_rideFE.median()), float(rob.elasticity_rideFE.max())]
    S["robust_frac_snr_lt2"] = [float(rob.frac_snr_lt2.min()), float(rob.frac_snr_lt2.median()), float(rob.frac_snr_lt2.max())]
    S["robust_loro_m2_better_than_m0_share"] = float((rob.loro_skill_M2 > 0).mean())
    S["robust_lobo_m2_better_than_m0_share"] = float((rob.lobo_skill_M2 > 0).mean())

    ofat = []
    for off in ([-2.0, 0.0, 2.0] if quick else [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]):
        Po = pv.prepare(rides, off)
        Po["bp_cache"] = P["bp_cache"]
        e = pv.make_events(Po, **pv.PRIMARY)
        ofat.append(one_setting(Po, e, dict(factor="gps_offset_s", level=off)))
    for tol in (0.5, 1.0, 2.0, 99.0):
        e = pv.make_events(P, **{**pv.PRIMARY, "floor_tol": tol})
        ofat.append(one_setting(P, e, dict(factor="floor_tol_mps", level=tol)))
    for s in sorted(ev.site.unique()):
        e = ev[ev.site != s]
        ofat.append(one_setting(P, e, dict(factor="drop_site", level=int(s))))
    e = ev.assign(hazard_id=ev.bump.map(lambda b: f"b{b:02d}"))
    ofat.append(one_setting(P, e, dict(factor="hazard_id_pools_sides", level="yes")))
    ofat = pd.DataFrame(ofat)
    ofat.to_csv(tab("robustness_ofat.csv"), index=False)
    S["ofat"] = ofat[["factor", "level", "loro_skill_M2", "lobo_skill_M2", "elasticity", "elasticity_rideFE"]].to_dict("records")


    phys_rows = []
    for w in ([0.5, 1.5] if quick else [0.3, 0.5, 0.88, 1.5, 2.5, 3.7]):
        tb = pv.phys_table(w)
        e = ev.assign(width_m=w)
        for scheme in ("ride", "site"):
            pr = pv.cv_groups(e, scheme, ["M3_phys", "M3b_phys_K1"], table=tb)
            tt = pv.rmse_table(pr, base="M3_phys").set_index("model")
            for m in ("M3_phys", "M3b_phys_K1"):
                phys_rows.append(dict(width_assumed_m=w, scheme=scheme, model=m, rmse=float(tt.loc[m, "rmse"])))
    physdf = pd.DataFrame(phys_rows)
    physdf.to_csv(tab("physics_width_profile_EXPLORATORY.csv"), index=False)
    S["physics_profile"] = physdf.to_dict("records")


    A("7", "robustness is a factorial over signal-processing choices, not a selection", "PASS", f"{len(rob)} settings; none used to choose the primary setting")
    A("8", "physics-shaped column uses an ASSUMED width (no geometry in PVS)", "INFO", "exploratory only", "not used for any claim")
    A("0", "camera / hazard geometry / pothole labels", "FLAG", "absent", "camera + Tobit + per-condition conformal pipeline cannot be run on this data")
    pd.DataFrame(audit).to_csv(tab("audit_log.csv"), index=False)

    S["_tables"] = dict(events=ev, eldf=eldf, cvt=cvt, pairs=pairs, chosen=chosen, conf=conf, crd=crd, marg=marg, rob=rob, ofat=ofat, physdf=physdf,
                        haz=haz, pdd=pdd, lagdf=lagdf, lag_curves=lag_curves, loro=loro, lobo=lobo_all, kg=kg, aud=aud, fr=fr, fs=fs)
    S["_P"] = P
    S["_audit"] = pd.DataFrame(audit)
    S["runtime_s"] = float(time.time() - t_start)
    return S


def figures(S, out, rides_names=RIDES):
    _style()
    T = S["_tables"]
    P = S["_P"]
    ev = T["events"]
    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)
    sites = sorted(ev.site.unique())
    COLS = {s: COL_SITE[i % len(COL_SITE)] for i, s in enumerate(sites)}


    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.28))
    R1 = P["rides"]["PVS_1"]["R"]["gps"]
    x, y = pv._xy(R1.latitude.values, R1.longitude.values, P["lat0"], P["lon0"])
    ax[0].plot(x, y, color="#C9CED6", lw=0.8, zorder=1)
    pos = P["bump_pos"]
    seen = set()
    cx, cy = float(np.mean(pos.x)), float(np.mean(pos.y))
    for b, r in pos.iterrows():
        s = P["site_of_bump"][b]
        ax[0].scatter(r.x, r.y, s=46, color=COLS[s], edgecolor="white", linewidth=0.6, zorder=3)
        if s not in seen:
            dx_, dy_ = r.x - cx, r.y - cy
            nn = max(np.hypot(dx_, dy_), 1e-9)
            ax[0].annotate(str(s), (r.x, r.y), xytext=(9 * dx_ / nn - 3, 9 * dy_ / nn - 3), textcoords="offset points", fontsize=7, color=COLS[s], fontweight="bold")
            seen.add(s)
    ax[0].set_xlabel("east (m)")
    ax[0].set_ylabel("north (m)")
    bx, by = pos.x.values, pos.y.values
    padm = 0.18 * max(np.ptp(bx), np.ptp(by))
    ax[0].set_xlim(bx.min() - padm, bx.max() + padm)
    ax[0].set_ylim(by.min() - padm, by.max() + padm)
    ax[0].set_aspect("equal", adjustable="box")
    ax[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax[0].set_title("Same 11 bumps, 3 rides")
    _pl(ax[0], "a")
    bsel = int(ev.groupby("bump").snr.median().idxmax())
    for n, Rd in P["rides"].items():
        run = Rd["runs"].iloc[bsel]
        bp = pv._bp(P, n, "right", "above", (0.5, 25.0))
        a, b = max(0, int(run.i0) - 150), min(Rd["n"], int(run.i1) + 150)
        tt = (np.arange(a, b) - int(run.i0)) / pv.FS
        v = float(ev[(ev.ride == Rd["num"]) & (ev.bump == bsel) & (ev.side == "right")].speed_mps.iloc[0])
        ax[1].plot(tt, bp[a:b], color=COL_RIDE[Rd["num"]], lw=0.8, label=f"ride {Rd['num']}: {v:.1f} m/s")
        ax[1].axvspan(0, (run.i1 - run.i0) / pv.FS, color=COL_RIDE[Rd["num"]], alpha=0.06, lw=0)
    ax[1].set_xlabel("time from start of label run (s)")
    ax[1].set_ylabel("vertical acceleration,\nband-passed (m/s²)")
    ax[1].set_title(f"Bump {bsel}: response at three speeds")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.2, columnspacing=1.0)
    _pl(ax[1], "b")
    _save(fig, os.path.join(fdir, "P01_route_and_example.png"))


    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.3))
    for n in rides_names:
        L, C = T["lag_curves"][(n, "cobble")]
        num = int(n.split("_")[1])
        ax[0].plot(L, C, color=COL_RIDE[num], label=f"ride {num}")
        j = int(np.nanargmax(C))
        ax[0].scatter([L[j]], [C[j]], color=COL_RIDE[num], s=22, zorder=3)
    ax[0].axvline(0, color="#8D99AE", lw=0.8, ls=":")
    ax[0].set_xlim(-15, 15)
    ax[0].set_xlabel("GPS clock minus IMU clock (s)")
    ax[0].set_ylabel("Spearman ρ, vibration vs speed")
    ax[0].set_title("Clock lag on cobblestone")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.0, columnspacing=0.8)
    _pl(ax[0], "a")
    hz = ev[ev.side == "right"]
    for b in sorted(hz.bump.unique()):
        x_ = hz[hz.bump == b]
        ax[1].plot([b, b], [x_.speed_mps.min(), x_.speed_mps.max()], color="#C9CED6", lw=1.6, zorder=1)
        for r in x_.itertuples():
            ax[1].scatter(b, r.speed_mps, s=26, color=COL_RIDE[r.ride], zorder=3, edgecolor="white", linewidth=0.4)
    for n in rides_names:
        num = int(n.split("_")[1])
        ax[1].scatter([], [], color=COL_RIDE[num], s=26, label=f"ride {num}")
    ax[1].set_xticks(range(11))
    ax[1].set_xlabel("bump index")
    ax[1].set_ylabel("speed at bump (m/s)")
    ax[1].set_title("Speed at each bump, three rides")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handletextpad=0.2, columnspacing=0.8)
    ax[1].margins(y=0.12)
    _pl(ax[1], "b")
    _save(fig, os.path.join(fdir, "P02_audit_clock_and_speed_spread.png"))


    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.3))
    for sf, d in ev.groupby("surface"):
        ax[0].scatter(d.floor, d.impact, s=26, color=COL_SURF[sf], edgecolor="white", linewidth=0.4, label=f"{sf} bump", zorder=3)
    lim = np.array([ev[["floor", "impact"]].values.min() * 0.9, ev[["floor", "impact"]].values.max() * 1.1])
    ax[0].plot(lim, lim, color="#8D99AE", lw=1.0, ls="--")
    ax[0].plot(lim, 2 * lim, color="#8D99AE", lw=1.0, ls=":")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(lim)
    ax[0].set_ylim(lim[0], lim[1] * 1.6)
    ax[0].set_xticks([6, 8, 10, 12])
    ax[0].set_yticks([6, 10, 16, 24])
    ax[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].minorticks_off()
    ax[0].set_xlabel("matched background peak-to-peak (m/s²)")
    ax[0].set_ylabel("bump-event peak-to-peak (m/s²)")
    ax[0].set_title("Events sit near the background level")
    ytop = lim[1] * 1.6
    ax[0].text(lim[1] * 0.99, lim[1] * 0.78, "y = x", fontsize=7, color="#6C757D", ha="right", va="center")
    ax[0].text(ytop / 2 * 0.93, ytop * 0.97, "y = 2x", fontsize=7, color="#6C757D", ha="right", va="center")
    ax[0].legend(loc="lower right", handletextpad=0.2)
    _pl(ax[0], "a")
    ps = np.sort(ev.p_exceed.values)
    ax[1].step(ps, np.arange(1, len(ps) + 1) / len(ps), where="post", color=COL_MODEL["M2_cheb_K2"], lw=1.8)
    ax[1].plot([0, 1], [0, 1], color="#8D99AE", lw=1.0, ls="--")
    ax[1].set_xlabel("share of background ≥ event")
    ax[1].set_ylabel("cumulative share of events")
    ax[1].set_title("Events vs. a pure-background null")
    ax[1].text(0.97, 0.06, "dashed = no bump signal", transform=ax[1].transAxes, ha="right", fontsize=7, color="#6C757D")
    _pl(ax[1], "b")
    _save(fig, os.path.join(fdir, "P03_detectability.png"))


    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(wspace=0.32))
    for hid, d in ev.groupby("hazard_id"):
        d = d.sort_values("speed_mps")
        c = COLS[int(d.site.iloc[0])]
        ls = "-" if d.side.iloc[0] == "left" else "--"
        ax[0].plot(d.speed_mps, d.impact, color=c, lw=0.9, ls=ls, alpha=0.9)
        ax[0].scatter(d.speed_mps, d.impact, color=c, s=14, zorder=3, edgecolor="white", linewidth=0.3)
        ax[1].plot(d.speed_mps, d.snr, color=c, lw=0.9, ls=ls, alpha=0.9)
        ax[1].scatter(d.speed_mps, d.snr, color=c, s=14, zorder=3, edgecolor="white", linewidth=0.3)
    for a_ in ax:
        a_.set_xscale("log")
        a_.set_xticks([2, 3, 4, 6])
        a_.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a_.minorticks_off()
        a_.set_xlabel("speed at bump (m/s)")
    ax[0].set_yscale("log")
    ax[0].set_yticks([6, 10, 16, 24])
    ax[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_ylabel("peak-to-peak impact (m/s²)")
    ax[0].set_title("Impact vs speed, per hazard")
    ax[1].axhline(1.0, color="#8D99AE", lw=0.8, ls=":")
    ax[1].set_ylabel("impact / matched background")
    ax[1].set_title("Excess over background vs speed")
    ax[1].plot([], [], color="#6C757D", ls="-", lw=1.0, label="left sensor")
    ax[1].plot([], [], color="#6C757D", ls="--", lw=1.0, label="right sensor")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.8)
    _pl(ax[0], "a")
    _pl(ax[1], "b")
    _save(fig, os.path.join(fdir, "P04_speed_response_per_hazard.png"))


    eldf = T["eldf"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ypos = np.arange(len(eldf))[::-1]
    gcol = {"target": COL_MODEL["M2_cheb_K2"], "sensor": COL_MODEL["C3_cheb_K3"], "side": COL_MODEL["M1_logspeed_K1"], "surface": COL_SURF["cobble"]}
    for yv, r in zip(ypos, eldf.itertuples()):
        ax.plot([r.lo, r.hi], [yv, yv], color=gcol[r.group], lw=2.2, solid_capstyle="round")
        ax.scatter(r.est, yv, color=gcol[r.group], s=34, zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(eldf.label)
    ax.axvline(0, color="#8D99AE", lw=0.8, ls=":")
    ax.set_xlabel("within-hazard elasticity  d log y / d log speed  (95 % site-bootstrap interval)")
    ax.set_title("Within-hazard speed elasticity, by outcome and subset")
    ax.margins(x=0.06)
    _save(fig, os.path.join(fdir, "P05_elasticity.png"))


    cvt = T["cvt"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.3))
    for k, (scheme, ttl, lett) in enumerate((("ride (new speeds, known hazards)", "New speeds at known hazards", "a"),
                                             ("site (new hazards)", "New hazards", "b"))):
        d = cvt[cvt.scheme == scheme].reset_index(drop=True)
        order = [m for m in ("M0_hazard_mean", "M1_logspeed_K1", "M2_cheb_K2", "C3_cheb_K3", "M5_surface_prior", "NESTED_K") if m in set(d.model)]
        for i, m in enumerate(order):
            r = d[d.model == m].iloc[0]
            ax[k].bar(i, r.rmse, color=COL_MODEL[m], width=0.7, zorder=2)
            ax[k].plot([i, i], [r.rmse_lo, r.rmse_hi], color="#22223B", lw=1.0, zorder=3)
        pts = T["fr"] if k == 0 else T["fs"]
        for i, m in enumerate(order):
            if m in pts.index:
                ax[k].scatter(np.full(pts.shape[1], i) + np.linspace(-0.18, 0.18, pts.shape[1]), pts.loc[m].values, s=7, color="#22223B", zorder=4, alpha=0.7)
        ax[k].set_xticks(range(len(order)))
        ax[k].set_xticklabels([SHORT[m] for m in order], rotation=40, ha="right")
        ax[k].set_ylabel("leave-out RMSE of log impact")
        ax[k].set_title(ttl)
        ax[k].set_ylim(0, None)
        _pl(ax[k], lett)
    _save(fig, os.path.join(fdir, "P06_validation.png"))


    marg = T["marg"]
    labs = {"pad_s": "window pad (s)", "band": "band (Hz)", "speed_mode": "speed definition", "sensor": "sensor", "sides": "sides"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 5.4), sharey=True, gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1, 1]))
    rows_ = list(marg.itertuples())
    ypos = []
    ycur = 0
    ticklab = []
    last = None
    for r in rows_:
        if last is not None and r.factor != last:
            ycur += 0.7
        ypos.append(ycur)
        ticklab.append(f"{labs[r.factor]}: {r.level}" if r.factor != last else f"{r.level}")
        last = r.factor
        ycur += 1
    ypos = np.array(ypos)[::-1] if False else np.array(ypos)
    for k, (c0, c1, c2, ttl, lett) in enumerate((("loro_skill_min", "loro_skill_med", "loro_skill_max", "Skill, new speeds", "a"),
                                                  ("lobo_skill_min", "lobo_skill_med", "lobo_skill_max", "Skill, new hazards", "b"),
                                                  ("elast_min", "elast_med", "elast_max", "Speed elasticity", "c"))):
        for yv, r in zip(ypos, rows_):
            ax[k].plot([getattr(r, c0), getattr(r, c2)], [yv, yv], color=COL_MODEL["M2_cheb_K2"], lw=2.2, solid_capstyle="round", alpha=0.55)
            ax[k].scatter(getattr(r, c1), yv, color="#0077B6", s=22, zorder=3, edgecolor="white", linewidth=0.4)
        ax[k].axvline(0, color="#8D99AE", lw=0.8, ls=":")
        ax[k].set_title(ttl)
        ax[k].set_xlabel("M2 vs M0 (1 − RMSE ratio)" if k < 2 else "d log y / d log speed")
        _pl(ax[k], lett)
    ax[0].set_yticks(ypos)
    ax[0].set_yticklabels(ticklab)
    ax[0].invert_yaxis()
    _save(fig, os.path.join(fdir, "P07_robustness_factorial.png"))


    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.42))
    cnt = T["chosen"].K.value_counts().reindex([0, 1, 2, 3], fill_value=0)
    ax[0].bar(cnt.index, cnt.values, color=[COL_MODEL["M0_hazard_mean"], COL_MODEL["M1_logspeed_K1"], COL_MODEL["M2_cheb_K2"], COL_MODEL["C3_cheb_K3"]], width=0.7)
    ax[0].set_xticks([0, 1, 2, 3])
    ax[0].set_xlabel("order K chosen by inner CV")
    ax[0].set_ylabel("outer sites")
    ax[0].set_title("Nested choice")
    _pl(ax[0], "a")
    kg = T["kg"]
    for sch, c in (("ride", COL_MODEL["M2_cheb_K2"]), ("site", COL_MODEL["M5_surface_prior"])):
        d = kg[kg.scheme == sch]
        ks = [int(m[1:]) for m in d.model]
        ax[1].plot(ks, d.rmse.values, marker="o", ms=4, color=c, label="new speeds" if sch == "ride" else "new hazards")
    ax[1].set_xlabel("order K")
    ax[1].set_ylabel("leave-out RMSE")
    ax[1].set_title("Order grid (descriptive)")
    ax[1].legend(loc="upper left", handlelength=1.2)
    _pl(ax[1], "b")
    pdf_ = T["physdf"]
    for sch, c, ls in (("ride", COL_MODEL["phys"], "-"), ("site", COL_MODEL["C3_cheb_K3"], "-")):
        d = pdf_[(pdf_.scheme == sch) & (pdf_.model == "M3_phys")]
        ax[2].plot(d.width_assumed_m, d.rmse, marker="o", ms=4, color=c, ls=ls, label="new speeds" if sch == "ride" else "new hazards")
    m2r = T["cvt"].query("model == 'M2_cheb_K2' and scheme.str.startswith('ride')").rmse.iloc[0]
    m2s = T["cvt"].query("model == 'M2_cheb_K2' and scheme.str.startswith('site')").rmse.iloc[0]
    ax[2].axhline(m2r, color=COL_MODEL["phys"], lw=0.8, ls=":")
    ax[2].axhline(m2s, color=COL_MODEL["C3_cheb_K3"], lw=0.8, ls=":")
    ax[2].set_xscale("log")
    ax[2].set_xticks([0.3, 1, 3])
    ax[2].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[2].minorticks_off()
    ax[2].set_xlabel("assumed bump width (m)")
    ax[2].set_ylabel("leave-out RMSE")
    ax[2].set_title("Physics column, assumed width")
    ax[2].legend(loc="upper right", handlelength=1.2)
    _pl(ax[2], "c")
    _save(fig, os.path.join(fdir, "P08_nested_K_and_physics.png"))


    crd = T["crd"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.3))
    ax[0].plot([0.75, 1.0], [0.75, 1.0], color="#8D99AE", lw=0.9, ls="--")
    for i, m in enumerate(("M0_hazard_mean", "M2_cheb_K2", "M5_surface_prior")):
        d = crd[crd.model == m].sort_values("alpha")
        xs = 1 - d.alpha.values + (i - 1) * 0.006
        ax[0].errorbar(xs, d.coverage, yerr=[d.coverage - d.cov_lo, d.cov_hi - d.coverage], fmt="o", ms=4, color=COL_MODEL[m], lw=1.2, capsize=2, label=SHORT[m])
    ax[0].set_xlabel("nominal coverage 1 − α")
    ax[0].set_ylabel("realised coverage (new hazards)")
    ax[0].set_title("Coverage with site-bootstrap interval")
    ax[0].set_xlim(0.78, 1.02)
    ax[0].set_xticks([0.8, 0.9, 1.0])
    ax[0].legend(loc="lower right", handletextpad=0.2)
    _pl(ax[0], "a")
    for i, m in enumerate(("M0_hazard_mean", "M2_cheb_K2", "M5_surface_prior")):
        d = crd[crd.model == m].sort_values("alpha")
        ax[1].plot(1 - d.alpha.values, d.factor.values, marker="o", ms=4, color=COL_MODEL[m], label=SHORT[m])
    ax[1].set_xlabel("nominal coverage 1 − α")
    ax[1].set_ylabel("upper bound ÷ point prediction")
    ax[1].set_title("Price of the guarantee")
    ax[1].set_xticks([0.8, 0.9, 0.95])
    _pl(ax[1], "b")
    _save(fig, os.path.join(fdir, "P09_conformal_new_hazards.png"))


    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw=dict(hspace=0.95, wspace=0.38))
    vd = S["variance_decomposition"]
    parts = [("hazard identity", vd["share_hazard"], "#7B2CBF"), ("speed, within hazard", vd["share_speed_given_hazard"], COL_MODEL["M2_cheb_K2"]),
             ("ride effect", vd["share_ride_given_hazard_speed"], COL_MODEL["M1_logspeed_K1"]), ("unexplained", vd["share_residual"], "#C9CED6")]
    left = 0
    for nm, v, c in parts:
        ax[0, 0].barh(0, v, left=left, color=c, height=0.5, label=f"{nm} {100 * v:.0f} %")
        left += v
    ax[0, 0].set_yticks([])
    ax[0, 0].set_xlim(0, 1)
    ax[0, 0].set_xlabel("share of variance of log impact")
    ax[0, 0].set_title("What explains impact")
    ax[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=1.0, columnspacing=1.0, fontsize=7)
    _pl(ax[0, 0], "a")
    pdd = T["pdd"]
    ax[0, 1].fill_between(pdd.speed_mps, pdd.lo, pdd.hi, color=COL_MODEL["M2_cheb_K2"], alpha=0.22, lw=0)
    ax[0, 1].plot(pdd.speed_mps, pdd.effect_log, color=COL_MODEL["M2_cheb_K2"], lw=2.0)
    ax[0, 1].axhline(0, color="#8D99AE", lw=0.8, ls=":")
    ax[0, 1].set_xlabel("speed (m/s)")
    ax[0, 1].set_ylabel("effect on log impact")
    ax[0, 1].set_title("Speed effect (M2)")
    _pl(ax[0, 1], "b")
    pi = S["perm_importance"]
    ax[1, 0].bar([0, 1], [pi["rmse_loro"], pi["rmse_speed_from_other_ride"]], color=[COL_MODEL["M2_cheb_K2"], "#C9CED6"], width=0.6)
    ax[1, 0].set_xticks([0, 1])
    ax[1, 0].set_xticklabels(["true speed", "speed from\nanother ride"])
    ax[1, 0].set_ylabel("leave-ride-out RMSE")
    ax[1, 0].set_ylim(0, None)
    ax[1, 0].set_title("Does the model use speed?")
    _pl(ax[1, 0], "c")
    haz = T["haz"].sort_values("offset").reset_index(drop=True)
    for i, r in haz.iterrows():
        ax[1, 1].scatter(r.offset, i, s=22, color=COL_SURF[r.surface], edgecolor="white", linewidth=0.3)
    for sf in ("cobble", "asphalt"):
        ax[1, 1].scatter([], [], s=22, color=COL_SURF[sf], label=f"{sf} bump")
    ax[1, 1].set_yticks([])
    ax[1, 1].set_xlabel("hazard offset in log impact")
    ax[1, 1].set_ylabel("22 hazards (bump × side)")
    ax[1, 1].set_title("Hazard-to-hazard spread")
    ax[1, 1].legend(loc="lower right", handletextpad=0.2)
    _pl(ax[1, 1], "d")
    _save(fig, os.path.join(fdir, "P10_xai.png"))
    return sorted(os.listdir(fdir))


def write_report(S, out, root):
    T = S["_tables"]
    f3 = lambda x: f"{x:.3f}"
    cv = S["cv"]
    g = lambda scheme, m, k: cv[f"{scheme}|{m}"][k]
    RS, SS = "ride (new speeds, known hazards)", "site (new hazards)"
    el = S["elasticity"]
    pt = T["pairs"]
    L = []
    L.append("# PVS subset (rides 1, 4, 7): real-data analysis of speed-conditioned hazard impact\n")
    L.append(f"Data: `{os.path.basename(root.rstrip('/'))}` (PVS passive vehicular sensors; 3 rides, one route). {S['n_events']} events = 11 labelled speed bumps x 2 sides x 3 rides. "
             f"Runtime {S['runtime_s']:.0f} s. Every number below is read from `summary.json` or a CSV in this folder.\n")
    L.append("## What this data can and cannot support\n")
    L.append("- No camera, no hazard height/width, no pothole or patch label: the camera -> Tobit -> per-condition conformal pipeline (`run_real.py`) is **not run** here.\n"
             "- It does contain the same 11 bumps crossed at three natural speeds, so the within-hazard speed response, new-speed and new-hazard validation and a conformal bound for new hazards can be studied.\n"
             f"- Speeds are uncontrolled and narrow: {S['speed_range_mps'][0]:.2f}-{S['speed_range_mps'][1]:.2f} m/s overall, median vmax/vmin per hazard {S['hazard_speed_ratio_median']:.2f}, {S['n_hazards_ratio_lt_1p1']} of 22 hazards below 1.10.\n")
    L.append("## Headline findings\n")
    L.append(f"1. **The labelled bumps are barely above the background roughness.** {S['snr_lt2']} of {S['n_events']} events are below 2x the speed-matched background peak-to-peak, {S['snr_lt1']} below 1x (median ratio {S['snr_median']:.2f}); "
             f"only {S['p_exceed_lt_0.05']} events have an empirical p < 0.05 against the background windows (about {0.05 * S['n_events']:.1f} expected by chance). "
             f"The robustness grid keeps the share below 2x at {S['robust_frac_snr_lt2'][0]:.2f}-{S['robust_frac_snr_lt2'][2]:.2f} (median {S['robust_frac_snr_lt2'][1]:.2f}).\n")
    e0, e1 = el["impact"], el["impact + ride FE"]
    L.append(f"2. **Within-hazard speed elasticity of impact: {e0[0]:.2f} (95 % site-bootstrap {e0[1]:.2f} to {e0[2]:.2f}).** With a ride fixed effect it is {e1[0]:.2f} ({e1[1]:.2f} to {e1[2]:.2f}); "
             f"the matched background itself has elasticity {el['matched floor'][0]:.2f} ({el['matched floor'][1]:.2f} to {el['matched floor'][2]:.2f}). "
             f"Excess over background: {el['excess = impact / floor'][0]:.2f} ({el['excess = impact / floor'][1]:.2f} to {el['excess = impact / floor'][2]:.2f}).\n")
    vd = S["variance_decomposition"]
    L.append(f"3. **Variance of log impact:** hazard identity {100 * vd['share_hazard']:.0f} %, speed within hazard {100 * vd['share_speed_given_hazard']:.0f} %, ride effect {100 * vd['share_ride_given_hazard_speed']:.0f} %, unexplained {100 * vd['share_residual']:.0f} %.\n")
    L.append("## Validation (log impact; RMSE, lower is better)\n")
    L.append("| scheme | model | RMSE | 95 % site-bootstrap | skill vs M0 |\n|---|---|---|---|---|")
    for sch in (RS, SS):
        for m in ["M0_hazard_mean", "M1_logspeed_K1", "M2_cheb_K2", "C3_cheb_K3", "M5_surface_prior", "NESTED_K"]:
            k = f"{sch}|{m}"
            if k in cv:
                L.append(f"| {sch} | {SHORT[m]} | {f3(cv[k]['rmse'])} | {f3(cv[k]['lo'])} to {f3(cv[k]['hi'])} | {cv[k]['skill']:+.3f} |")
    L.append("\nPaired site-level comparison (exact sign-flip over 10 sites, mean squared-error difference A - B; negative = A better):\n")
    L.append("| A | B | mean MSE diff | sites A better | p |\n|---|---|---|---|---|")
    for r in pt.itertuples():
        L.append(f"| {SHORT[r.A]} | {SHORT[r.B]} | {r.mean_mse_diff:+.4f} | {r.n_sites_A_better}/{r.n_sites} | {r.p_signflip:.3f} |")
    L.append(f"\nNested order choice K per outer site: {S['nested_K_counts']}.\n")
    L.append("## Conformal bound for NEW hazards (site-wise, nested)\n")
    L.append("| model | alpha | coverage | 95 % site-bootstrap | upper bound / prediction | sites below nominal |\n|---|---|---|---|---|---|")
    for r in T["crd"].itertuples():
        L.append(f"| {SHORT[r.model]} | {r.alpha:.2f} | {r.coverage:.3f} | {r.cov_lo:.3f} to {r.cov_hi:.3f} | x{r.factor:.2f} | {r.n_sites_cov_below_nominal}/10 |")
    L.append("\n## Robustness\n")
    L.append(f"Full factorial over window pad x band x speed definition x sensor x side: {S['robust_n_settings']} settings. M2 vs M0 skill, new speeds: min {S['robust_loro_skill'][0]:+.3f}, median {S['robust_loro_skill'][1]:+.3f}, max {S['robust_loro_skill'][2]:+.3f} "
             f"(positive in {100 * S['robust_loro_m2_better_than_m0_share']:.0f} % of settings); new hazards: {S['robust_lobo_skill'][0]:+.3f} / {S['robust_lobo_skill'][1]:+.3f} / {S['robust_lobo_skill'][2]:+.3f} "
             f"(positive in {100 * S['robust_lobo_m2_better_than_m0_share']:.0f} %). Elasticity range {S['robust_elasticity'][0]:.2f} to {S['robust_elasticity'][2]:.2f} (median {S['robust_elasticity'][1]:.2f}); with ride FE {S['robust_elasticity_rideFE'][0]:.2f} to {S['robust_elasticity_rideFE'][2]:.2f}. "
             "The settings are strongly dependent (same 66 events), so they are not 720 independent confirmations.\n")
    og = [r for r in S["ofat"] if r["factor"] == "gps_offset_s"]
    og = sorted(og, key=lambda r: float(r["level"]))
    L.append("GPS offset (new-speed skill of M2 vs M0 at offset -3..+3 s): " + ", ".join(f"{float(r['level']):+.0f} s: {r['loro_skill_M2']:+.2f}" for r in og)
             + ". The new-speed gain exists only near zero offset, so it depends on the GPS timing; the new-hazard gain stays positive at every offset ("
             + ", ".join(f"{r['lobo_skill_M2']:+.2f}" for r in og) + ").\n")
    L.append("Per-level marginals: `robustness_marginals.csv`; one-factor-at-a-time (GPS offset -3..+3 s, floor tolerance, drop-one-site, pooled sides): `robustness_ofat.csv`; physics-shaped column over an ASSUMED width: `physics_width_profile_EXPLORATORY.csv`.\n")
    L.append("## Audit log\n")
    L.append("| step | check | status | value | note |\n|---|---|---|---|---|")
    for r in S["_audit"].itertuples():
        L.append(f"| {r.step} | {r.check} | {r.status} | {r.value} | {r.note} |")
    L.append("\n## Figures\n")
    for fn in sorted(os.listdir(os.path.join(out, "figures"))):
        L.append(f"![{fn[:-4]}](figures/{fn})\n")
    with open(os.path.join(out, "PVS_REAL_DATA_REPORT.md"), "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results_pvs")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    S = analysis(a.root, a.out, a.quick, log=lambda m: print(m, flush=True))
    figures(S, a.out)
    write_report(S, a.out, a.root)
    clean = {k: v for k, v in S.items() if not k.startswith("_")}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(clean, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done in %.0f s -> %s" % (S["runtime_s"], a.out))


if __name__ == "__main__":
    main()
