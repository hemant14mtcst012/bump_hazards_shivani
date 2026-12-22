from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from ri import pvs_real as pv
from ri.conformal import conformal_quantile
from ri.features import SpeedBasis

RIDES = ["PVS_1", "PVS_4", "PVS_7"]
FS = pv.FS


def load_all(root):
    rides = {n: pv.load_ride(root, n) for n in RIDES}
    P = pv.prepare(rides, 0.0)
    return rides, P


def cands(P, ride, side, k, a, b, D=200, stride=50, sensor="above", band=(0.5, 25.0), same_road=True):
    Rd = P["rides"][ride]
    run = Rd["runs"].iloc[k]
    n = Rd["n"]
    L = int(b - a)
    starts = np.arange(0, n - L, stride)
    lo, hi = np.clip(starts - D, 0, n), np.clip(starts + L + D, 0, n)
    free = (Rd["sb_cs"][hi] - Rd["sb_cs"][lo]) == 0
    cobfrac = (Rd["cob_cs"][starts + L] - Rd["cob_cs"][starts]) / L
    same = ((cobfrac > 0.5) == bool(run.road_cobble)) if same_road else np.ones(len(starts), bool)
    vmean = (Rd["v_cs"][starts + L] - Rd["v_cs"][starts]) / L
    inr = (Rd["inr_cs"][starts + L] - Rd["inr_cs"][starts]) == L
    ok = free & same & inr & (vmean > 0.5)
    st = starts[ok]
    bp = pv._bp(P, ride, side, sensor, band)
    W = sliding_window_view(bp, L)[st]
    return st, W.max(axis=1) - W.min(axis=1), vmean[ok], L


def event_table(P, window="runpad", param=0.25, D=200, stride=50, tol0=1.0, same_road=True, trim=None, sensor="above", band=(0.5, 25.0),
                sides=("left", "right")):
    rows = []
    for ride, Rd in P["rides"].items():
        for k, run in Rd["runs"].iterrows():
            if run.bump < 0:
                continue
            i0, i1 = int(run.i0), int(run.i1)
            for side in sides:
                bp = pv._bp(P, ride, side, sensor, band)
                if window == "runpad":
                    pad = int(round(param * FS))
                    a, b = max(0, i0 - pad), min(Rd["n"], i1 + pad)
                elif window == "fixed":
                    h = int(round(param * FS))
                    m = (i0 + i1) // 2
                    a, b = max(0, m - h // 2), min(Rd["n"], m - h // 2 + h)
                elif window == "peak":
                    pad = int(round(0.25 * FS))
                    lo_, hi_ = max(0, i0 - pad), min(Rd["n"], i1 + pad)
                    ipk = lo_ + int(np.argmax(np.abs(bp[lo_:hi_])))
                    h = int(round(param * FS))
                    a, b = max(0, ipk - h // 2), min(Rd["n"], ipk - h // 2 + h)
                else:
                    raise ValueError(window)
                w = bp[a:b]
                imp = float(w.max() - w.min())
                v = float(Rd["v"][i0:i1].mean())
                st, p2p, vm, L = cands(P, ride, side, k, a, b, D=D, stride=stride, sensor=sensor, band=band, same_road=same_road)
                floor = p_exc = np.nan
                used, nf = np.nan, 0
                for tol in (tol0, 2 * tol0, np.inf):
                    m_ = np.abs(vm - v) <= tol
                    if m_.sum() >= 5:
                        sel = p2p[m_]
                        if trim is not None:
                            sel = sel[sel <= np.quantile(sel, trim)]
                        floor = float(np.median(sel))
                        p_exc = float((1 + np.sum(p2p[m_] >= imp)) / (1 + m_.sum()))
                        used, nf = tol, int(m_.sum())
                        break
                rows.append(dict(ride=Rd["num"], ride_name=ride, bump=int(run.bump), site=int(run.site), side=side, hazard_id=f"b{int(run.bump):02d}{side[0]}",
                                 surface=run.surface, speed_mps=v, impact=imp, floor=floor, snr=imp / floor, p_exceed=p_exc, floor_tol_used=used,
                                 n_floor=nf, L_s=L / FS, k=int(k), a=int(a), b=int(b)))
    return pd.DataFrame(rows).sort_values(["ride", "bump", "side"]).reset_index(drop=True)


def summarize_events(e, label, B=1000, seed=1):
    r_imp = pv.elasticity(e, "impact", False, B=B, seed=seed)
    r_snr = pv.elasticity(e, "snr", False, B=B, seed=seed)
    return dict(setting=label, n=len(e), L_s_median=float(e.L_s.median()), ratio_median=float(e.snr.median()), ratio_q25=float(e.snr.quantile(.25)),
                ratio_q75=float(e.snr.quantile(.75)), n_ratio_lt1=int((e.snr < 1).sum()), n_ratio_lt2=int((e.snr < 2).sum()),
                n_pexc_lt05=int((e.p_exceed < 0.05).sum()), n_floor_median=float(e.n_floor.median()), n_floor_min=int(e.n_floor.min()),
                beta_impact=r_imp["est"], beta_impact_lo=r_imp["lo"], beta_impact_hi=r_imp["hi"],
                beta_ratio=r_snr["est"], beta_ratio_lo=r_snr["lo"], beta_ratio_hi=r_snr["hi"])


def thinned_pexc(P, ev, n_phase=20, seed=0, tol=1.0, D=200):
    rng = np.random.default_rng(seed)
    per_event, counts05, counts10, mthin = [], np.zeros(n_phase), np.zeros(n_phase), []
    P_phase = np.full((len(ev), n_phase), np.nan)
    for i, r in ev.iterrows():
        st, p2p, vm, L = cands(P, r.ride_name, r.side, int(r.k), int(r.a), int(r.b), D=D)
        m = np.abs(vm - r.speed_mps) <= tol
        s_, p_ = st[m], p2p[m]
        order_base = np.argsort(s_)
        for ph in range(n_phase):

            first = rng.integers(0, len(s_))
            idx = [first]
            last = s_[first]
            for j in order_base:
                if s_[j] >= last + L:
                    idx.append(j)
                    last = s_[j]

            last = s_[first]
            for j in order_base[::-1]:
                if s_[j] <= last - L:
                    idx.append(j)
                    last = s_[j]
            idx = np.asarray(idx)
            P_phase[i, ph] = (1 + np.sum(p_[idx] >= r.impact)) / (1 + len(idx))
            mthin.append(len(idx))
    counts05 = (P_phase < 0.05).sum(axis=0)
    counts10 = (P_phase < 0.10).sum(axis=0)
    return dict(p_phase=P_phase, counts05=counts05, counts10=counts10, m_thin_median=float(np.median(mthin)), m_thin_min=int(np.min(mthin)),
                m_thin_max=int(np.max(mthin)), min_attainable_p_median=float(np.median(1.0 / (1.0 + np.asarray(mthin)))))


def placebo_null(P, ev, n_rep=2000, seed=0, tol=1.0, D=200, thresholds=(0.05, 0.10)):
    rng = np.random.default_rng(seed)
    pools = []
    for i, r in ev.iterrows():
        st, p2p, vm, L = cands(P, r.ride_name, r.side, int(r.k), int(r.a), int(r.b), D=D)
        m = np.abs(vm - r.speed_mps) <= tol
        pools.append((st[m], p2p[m], L))

    pexc_pool = []
    for st, p2p, L in pools:
        ov = np.abs(st[:, None] - st[None, :]) < L
        ge = (p2p[None, :] >= p2p[:, None]) & (~ov)
        cnt = ge.sum(axis=1)
        tot = (~ov).sum(axis=1)
        pexc_pool.append((1 + cnt) / (1 + tot))
    counts = {t: np.zeros(n_rep, int) for t in thresholds}
    for rep in range(n_rep):
        pe = np.array([pp[rng.integers(0, len(pp))] for pp in pexc_pool])
        for t in thresholds:
            counts[t][rep] = int((pe < t).sum())
    return counts, pexc_pool


def block_bootstrap_pexc(P, ev, B=500, seed=0, tol=1.0, D=200):
    rng = np.random.default_rng(seed)
    out = np.full((B, len(ev)), np.nan)
    for i, r in ev.iterrows():
        st, p2p, vm, L = cands(P, r.ride_name, r.side, int(r.k), int(r.a), int(r.b), D=D)
        m = np.abs(vm - r.speed_mps) <= tol
        s_, p_ = st[m], p2p[m]
        o = np.argsort(s_)
        s_, p_ = s_[o], p_[o]
        n = len(p_)
        bl = int(np.ceil(L / 50))
        nb = int(np.ceil(n / bl))
        for b in range(B):
            starts = rng.integers(0, max(n - bl, 1), size=nb)
            idx = (starts[:, None] + np.arange(bl)[None, :]).ravel()[:n]
            idx = np.clip(idx, 0, n - 1)
            out[b, i] = (1 + np.sum(p_[idx] >= r.impact)) / (1 + n)
    return out


def _fwl(ev, ycols, ride_fe):
    ev = ev.reset_index(drop=True)
    lv = np.log(ev.speed_mps.values)
    hz = pd.factorize(ev.hazard_id.values)[0]
    cols = [lv]
    if ride_fe:
        rd = pd.factorize(ev.ride.values)[0]
        for r in np.unique(rd)[1:]:
            cols.append((rd == r).astype(float))
    X = pv._demean(np.column_stack(cols), hz)
    Y = {c: pv._demean(np.log(ev[c].values), hz) for c in ycols}
    return ev, X, Y, hz


def spec_table(ev, B=2000, seed=1):
    ev = ev.reset_index(drop=True)
    sites = np.sort(ev.site.unique())
    idx = {s: np.flatnonzero(ev.site.values == s) for s in sites}
    lv = np.log(ev.speed_mps.values)
    ly, lf = np.log(ev.impact.values), np.log(ev.floor.values)
    hz = pd.factorize(ev.hazard_id.values)[0]
    rd = pd.factorize(ev.ride.values)[0]
    nh = hz.max() + 1
    rng = np.random.default_rng(seed)
    res = {}
    for fe in (False, True):
        est = {nm: pv.within_slope(lv, v, hz, rd if fe else None)[0] for nm, v in (("impact", ly), ("background", lf), ("ratio", ly - lf))}
        assert abs(est["ratio"] - (est["impact"] - est["background"])) < 1e-10
        res[fe] = dict(est=est, bs={k: [] for k in est})
    for _ in range(B):
        draw = rng.choice(sites, size=len(sites), replace=True)
        ii = np.concatenate([idx[s] for s in draw])
        hh = np.unique(np.concatenate([hz[idx[s]] + j * nh for j, s in enumerate(draw)]), return_inverse=True)[1]
        for fe in (False, True):
            try:
                b = {nm: pv.within_slope(lv[ii], v[ii], hh, rd[ii] if fe else None)[0] for nm, v in (("impact", ly), ("background", lf), ("ratio", ly - lf))}
            except np.linalg.LinAlgError:
                continue
            assert abs(b["ratio"] - (b["impact"] - b["background"])) < 1e-9
            for k in b:
                res[fe]["bs"][k].append(b[k])
    rows = []
    for fe in (False, True):
        for nm in ("impact", "background", "ratio"):
            bs = np.asarray(res[fe]["bs"][nm])
            rows.append(dict(spec="with ride FE" if fe else "no ride FE", outcome=nm, est=res[fe]["est"][nm], lo=float(np.quantile(bs, .025)),
                             hi=float(np.quantile(bs, .975)), n_boot=len(bs), se_boot=float(bs.std(ddof=1))))
    return pd.DataFrame(rows)


def cr1_and_wild(ev, outcome, ride_fe, B=4999, seed=0, grid_n=81):
    ev = ev.reset_index(drop=True)
    y_raw = np.log(ev.impact.values) if outcome == "impact" else np.log(ev.floor.values) if outcome == "background" else np.log(ev.impact.values) - np.log(ev.floor.values)
    ev2 = ev.assign(_y=y_raw)
    lv = np.log(ev.speed_mps.values)
    hz = pd.factorize(ev.hazard_id.values)[0]
    cols = [lv]
    if ride_fe:
        rd = pd.factorize(ev.ride.values)[0]
        for r in np.unique(rd)[1:]:
            cols.append((rd == r).astype(float))
    X = pv._demean(np.column_stack(cols), hz)
    y = pv._demean(y_raw, hz)
    N, K = X.shape
    cl = pd.factorize(ev.site.values)[0]
    G = cl.max() + 1
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ y

    def cr1_se(u):
        meat = np.zeros((K, K))
        for g in range(G):
            s = X[cl == g].T @ u[cl == g]
            meat += np.outer(s, s)
        V = XtXi @ meat @ XtXi * G / (G - 1)
        return np.sqrt(np.diag(V))

    se = cr1_se(y - X @ beta)[0]
    t_crit = stats.t.ppf(0.975, G - 1)
    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    rng = np.random.default_rng(seed)
    W = webb[rng.integers(0, 6, size=(B, G))][:, cl]

    def boot_p(b0):

        if K > 1:
            Xo = X[:, 1:]
            yy = y - b0 * X[:, 0]
            co = np.linalg.lstsq(Xo, yy, rcond=None)[0]
            fit_r = b0 * X[:, 0] + Xo @ co
        else:
            fit_r = b0 * X[:, 0]
        u_r = y - fit_r
        t_obs = (beta[0] - b0) / se
        Ystar = fit_r[None, :] + W * u_r[None, :]
        Bs = Ystar @ X @ XtXi
        U = Ystar - Bs @ X.T
        meat_t = np.zeros((B, K, K))
        for g in range(G):
            S = U[:, cl == g] @ X[cl == g]
            meat_t += S[:, :, None] * S[:, None, :]
        Vb = np.einsum("ij,bjk,kl->bil", XtXi, meat_t, XtXi) * G / (G - 1)
        se_b = np.sqrt(Vb[:, 0, 0])
        t_b = (Bs[:, 0] - b0) / se_b
        return float((np.abs(t_b) >= abs(t_obs) - 1e-12).mean()), t_b

    p0, _ = boot_p(0.0)
    lo_g, hi_g = beta[0] - 4 * se, beta[0] + 4 * se
    grid = np.linspace(lo_g, hi_g, grid_n)
    pv_grid = np.array([boot_p(b0)[0] for b0 in grid])
    inside = grid[pv_grid > 0.05]
    return dict(outcome=outcome, ride_fe=ride_fe, est=float(beta[0]), se_cr1=float(se), t_lo=float(beta[0] - t_crit * se), t_hi=float(beta[0] + t_crit * se),
                p_wild0=float(p0), wild_lo=float(inside.min()) if len(inside) else np.nan, wild_hi=float(inside.max()) if len(inside) else np.nan,
                wild_grid_width_hit=bool(len(inside) and (inside.min() <= grid[0] or inside.max() >= grid[-1])), G=int(G), B=B)


def attenuation_table(ev, rel_err=(0.05, 0.10, 0.15, 0.20)):
    hz = pd.factorize(ev.hazard_id.values)[0]
    lvw = pv._demean(np.log(ev.speed_mps.values), hz)
    vw = float(np.sum(lvw ** 2) / (len(ev) - hz.max() - 1))
    rows = []
    for s in rel_err:
        lam = 1 - s ** 2 / vw
        rows.append(dict(assumed_rel_speed_error=s, within_hazard_var_logv=vw, reliability=lam))
    return pd.DataFrame(rows)


def inner_site_residuals(ev, model, hold):
    tr = ev[ev.site != hold]
    out = {}
    for s2 in sorted(tr.site.unique()):
        te2, tr2 = tr[tr.site == s2], tr[tr.site != s2]
        out[s2] = np.log(te2.impact.values) - pv.predict(tr2, te2, model)
    return out


def site_level_conformal(ev, model, alphas=(0.05, 0.10, 0.20)):
    rows = []
    for s in sorted(ev.site.unique()):
        te, tr = ev[ev.site == s], ev[ev.site != s]
        res = inner_site_residuals(ev, model, s)
        scores = np.array([r.max() for r in res.values()])
        pred = pv.predict(tr, te, model)
        y = np.log(te.impact.values)
        for a in alphas:
            q = conformal_quantile(scores, a)
            cov = y <= pred + q
            rows.append(dict(model=model, alpha=a, site=int(s), n_cal_sites=len(scores), k_rank=int(np.ceil((len(scores) + 1) * (1 - a))), q=float(q),
                             vacuous=bool(np.isinf(q)), n_events=len(te), n_covered=int(cov.sum()), site_all_covered=bool(cov.all())))
    return pd.DataFrame(rows)


def _design_blocks(ev):
    hz = pd.factorize(ev.hazard_id.values)[0]
    H = np.eye(hz.max() + 1)[hz]
    sb = SpeedBasis(2, False, None).fit(ev.speed_mps.values)
    Sp = sb.transform(ev.speed_mps.values)
    rd = pd.factorize(ev.ride.values)[0]
    R = np.column_stack([(rd == r).astype(float) for r in np.unique(rd)[1:]])
    return dict(H=H, S=Sp, R=R)


def _r2(y, X):
    Xc = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    b = np.linalg.lstsq(Xc, y, rcond=None)[0]
    rss = float(np.sum((y - Xc @ b) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1 - rss / sst, np.linalg.matrix_rank(Xc)


def variance_orders(ev, n_perm=2000, seed=0):
    y = np.log(ev.impact.values)
    blk = _design_blocks(ev)
    names = ["hazard", "speed", "ride"]
    N = len(y)

    def R2_of(subset):
        if not subset:
            return 0.0, 1
        X = np.column_stack([blk[{"hazard": "H", "speed": "S", "ride": "R"}[t]] for t in subset])
        return _r2(y, X)

    rows = []
    shap = {t: 0.0 for t in names}
    shap_adj = {t: 0.0 for t in names}
    for order in itertools.permutations(names):
        prev, prev_adj, prev_rank = 0.0, 0.0, 1
        for j, t in enumerate(order):
            r2, rank = R2_of(list(order[: j + 1]))
            adj = 1 - (1 - r2) * (N - 1) / (N - rank)
            rows.append(dict(order=">".join(order), term=t, increment_r2=r2 - prev, cumulative_r2=r2, cumulative_adj_r2=adj, increment_adj=adj - prev_adj, rank=rank))
            shap[t] += (r2 - prev) / 6.0
            shap_adj[t] += (adj - prev_adj) / 6.0
            prev, prev_adj = r2, adj
    full_r2, full_rank = R2_of(names)
    rng = np.random.default_rng(seed)
    null = {k: [] for k in ("hazard", "hazard+speed", "hazard+speed+ride", "speed", "ride")}
    mk = {"hazard": ["hazard"], "hazard+speed": ["hazard", "speed"], "hazard+speed+ride": names, "speed": ["speed"], "ride": ["ride"]}
    Xs = {k: np.column_stack([blk[{"hazard": "H", "speed": "S", "ride": "R"}[t]] for t in v]) for k, v in mk.items()}
    y0 = y.copy()
    for _ in range(n_perm):
        yp = rng.permutation(y0)
        for k, X in Xs.items():
            null[k].append(_r2(yp, X)[0])
    nulls = {k: dict(mean=float(np.mean(v)), q95=float(np.quantile(v, .95))) for k, v in null.items()}
    return pd.DataFrame(rows), dict(shapley=shap, shapley_adj=shap_adj, full_r2=full_r2, full_rank=int(full_rank), n=N, null=nulls,
                                    chance_hazard_analytic=(len(np.unique(ev.hazard_id)) - 1) / (N - 1))


def site_thresholds(P, thresholds=(10, 25, 40, 50, 60, 75, 100, 150)):
    pos = P["bump_pos"]
    Z = linkage(pos.values, "single")
    out = []
    for t in thresholds:
        lab = fcluster(Z, t=t, criterion="distance")
        out.append(dict(link_m=t, n_sites=int(lab.max()), sizes=",".join(map(str, sorted(np.bincount(lab)[1:], reverse=True)))))
    D = np.hypot(pos.x.values[:, None] - pos.x.values[None, :], pos.y.values[:, None] - pos.y.values[None, :])
    iu = np.triu_indices(len(pos), 1)
    dd = np.sort(D[iu])
    return pd.DataFrame(out), dd, pos, D


def event_table_peak_matched(P, d, D=200, stride=50, tol0=1.0, sensor="above", band=(0.5, 25.0)):
    rows = []
    h = int(round(d * FS))
    pad = int(round(0.25 * FS))
    for ride, Rd in P["rides"].items():
        for k, run in Rd["runs"].iterrows():
            if run.bump < 0:
                continue
            i0, i1 = int(run.i0), int(run.i1)
            a0, b0 = max(0, i0 - pad), min(Rd["n"], i1 + pad)
            for side in ("left", "right"):
                bp = pv._bp(P, ride, side, sensor, band)
                ipk = a0 + int(np.argmax(np.abs(bp[a0:b0])))
                aa, bb_ = max(0, ipk - h // 2), min(Rd["n"], ipk - h // 2 + h)
                imp = float(bp[aa:bb_].max() - bp[aa:bb_].min())
                v = float(Rd["v"][i0:i1].mean())
                st, _, vm, L = cands(P, ride, side, k, a0, b0, D=D, stride=stride, sensor=sensor, band=band)
                Wreg = sliding_window_view(bp, L)[st]
                pk = np.argmax(np.abs(Wreg), axis=1) + st
                lo_ = np.clip(pk - h // 2, 0, len(bp) - h)
                Wd = sliding_window_view(bp, h)[lo_]
                p2p = Wd.max(axis=1) - Wd.min(axis=1)
                floor = p_exc = np.nan
                for tol in (tol0, 2 * tol0, np.inf):
                    m_ = np.abs(vm - v) <= tol
                    if m_.sum() >= 5:
                        floor = float(np.median(p2p[m_]))
                        p_exc = float((1 + np.sum(p2p[m_] >= imp)) / (1 + m_.sum()))
                        nf = int(m_.sum())
                        break
                rows.append(dict(ride=Rd["num"], ride_name=ride, bump=int(run.bump), site=int(run.site), side=side, hazard_id=f"b{int(run.bump):02d}{side[0]}",
                                 surface=run.surface, speed_mps=v, impact=imp, floor=floor, snr=imp / floor, p_exceed=p_exc, n_floor=nf, L_s=d))
    return pd.DataFrame(rows).sort_values(["ride", "bump", "side"]).reset_index(drop=True)
