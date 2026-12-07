"""Resubmission R1, Reviewer 2 comment 3: minute-level KUA versus the paper's hourly KUA.
Protocol fixed in results/p3v6/r1_minute/PREREG.md before the first run.

  python p3_r1_minute.py obl_c2025      # 2025 oblast confirmation
  python p3_r1_minute.py anchor_final   # 2026 district confirmation
Inputs (read only): results/p3v6/raion_exp/RUN/{config,eval}.json, the run's probs.npz, the deduplicated alert log
and presence/adjacency of the raion harness, the stored candidates _cand.json. The forecasts, the alert log and the
raion presence are read from this repository (read only).
Output: results/p3v6/r1_minute/RUN.json and RUN_pooled.npz. The harness evaluate() is copied here (not called) so that
no file of the original runs is rewritten; the copy also scores every route with the minute metric."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import as_strided
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("P3_GRAPH_DIR", str(Path(__file__).resolve().parent.parent / "results" / "p3" / "roadgraph_osm_primary"))
import warnings  # noqa: E402
warnings.filterwarnings("ignore", message=".*encountered in matmul")   # spurious Accelerate BLAS warnings (numpy 2.x)
import p3_core as C  # noqa: E402
import p3_geo as G  # noqa: E402
import p3_raion as RA  # noqa: E402
import p3_raion_model as RM  # noqa: E402
import p3_raion_exp as E  # noqa: E402

FDRS = C.ROOT
RM.LOG2 = FDRS / "data" / "alerts" / "official_data_uk_2026-09-07_dedup.csv.gz"
E.SRC = C.RES / "p3v3" / "raion"
RAION_GRAPH = C.RES / "p3" / "roadgraph_osm_primary_raion"
RUNS = C.RES / "p3v6" / "raion_exp"
OUT = Path(os.environ.get("P3_R1_OUT", C.RES / "p3v6" / "r1_minute"))
E.OUTROOT = RUNS                                   # only _cand.json is read from here (all 78 pairs are cached)
K_MAX = E.K_MAX
MLEN = (K_MAX + 1) * 60                            # minutes after departure covered (routes are < 18 h)


# ----------------------------------------------------------------------------- minute truth
def minute_truth(us, truth, t0, n_min):
    """n_min x U, 1 if [m, m+1) overlaps a merged alert interval of the unit (floor start, ceil end)."""
    iv = E.unit_intervals(us, truth, ("oblast", "raion"))
    M = np.zeros((n_min, len(us)), np.float32)
    base = np.datetime64(t0.tz_convert(None).to_datetime64(), "ns")
    for j, u in enumerate(us):
        S, F = iv[u]
        if not len(S):
            continue
        a = np.floor((S.astype("datetime64[ns]") - base) / np.timedelta64(60, "s")).astype(np.int64)
        b = np.ceil((F.astype("datetime64[ns]") - base) / np.timedelta64(60, "s")).astype(np.int64)
        ok = (b > 0) & (a < n_min)
        d = np.zeros(n_min + 1, np.int64)
        np.add.at(d, np.clip(a[ok], 0, n_min), 1)
        np.add.at(d, np.clip(b[ok], 0, n_min), -1)
        M[:, j] = np.cumsum(d)[:n_min] > 0
    return M


# ----------------------------------------------------------------------------- minute profiles of routes
def _add(bins, m, u, d):
    bins[(m, u)] = bins.get((m, u), 0.0) + d


def minute_bins_path(g, p):
    """(minute, unit) -> metres for a graph path; every piece is spread evenly over its own drive time."""
    import p3_graph_candidates as GC
    bins, t = {}, 0.0
    for a, b in zip(p, p[1:]):
        for o, d, dt in GC.oriented_profile(g, a, b):
            if dt <= 0:
                _add(bins, int(t // 60), o, d)
                continue
            m0, m1 = int(t // 60), int((t + dt) // 60)
            for m in range(m0, m1 + 1):
                ov = min(t + dt, (m + 1) * 60) - max(t, m * 60)
                if ov > 0:
                    _add(bins, m, o, d * ov / dt)
            t += dt
    return bins


def minute_bins_ors(feature, units):
    """(minute, unit) -> metres of an ORS corridor route; geometry sub-segments by mid time (as G.hour_bins)."""
    coords, seg_d, dur, cum_d, cum_t = G.point_times(feature)
    mid_t = (cum_t[:-1] + cum_t[1:]) / 2
    xy = np.array([((coords[i][0] + coords[i + 1][0]) / 2, (coords[i][1] + coords[i + 1][1]) / 2)
                   for i in range(len(coords) - 1)])
    obl = np.array([G.locate(x, y) for x, y in xy], dtype=object)
    un = obl if units == "oblast" else RA.raion_of_vec(obl, xy[:, 0], xy[:, 1])
    bins = {}
    for i in range(len(seg_d)):
        _add(bins, int(mid_t[i] // 60), un[i], float(seg_d[i]))
    return bins


def minute_weights(c, bins_by_id):
    """R x MLEN x O_c km per minute and unit, normalised to the route length D as the hourly bins."""
    col = {o: j for j, o in enumerate(c.obl)}
    W = np.zeros((len(c.routes), MLEN, len(c.obl)), np.float32)
    for r, route in enumerate(c.routes):
        bins = bins_by_id[route["id"]]
        tot = sum(bins.values())
        for (m, u), d in bins.items():
            W[r, min(m, MLEN - 1), col[u]] += d / tot * c.D[r]
    return W


def minute_metric(c, W, M, us, i0):
    """H x R minute KUA for decision hours starting at row i0 (hours) of the minute truth."""
    H = len(i0)
    out = np.zeros((H, W.shape[0]))
    for j, o in enumerate(c.obl):
        if not W[:, :, j].any():
            continue
        x = np.ascontiguousarray(M[:, us.index(o)])
        S = as_strided(x, shape=(H, MLEN), strides=(60 * x.strides[0], x.strides[0]))
        out += S @ W[:, :, j].T
    return out


# ----------------------------------------------------------------------------- evaluation (copy of E.evaluate + minute)
def evaluate(run, Q, rows, pres, T_EVAL, T_END, truth, units):
    import networkx as nx
    import p3_graph_candidates as GC
    from p3_graph_eval import od_pairs
    from p3_eval import select
    us = list(pres.columns)
    hours = pd.date_range(T_EVAL, T_END - pd.Timedelta(hours=K_MAX), freq="h", tz="UTC")
    pre = pd.date_range(RM.START, T_EVAL - pd.Timedelta(hours=K_MAX + 1), freq="h", tz="UTC")
    pre_mask = (pres.index >= RM.START) & (pres.index < T_EVAL)
    act0 = E.instant_state(hours, us, truth)["act"].astype(np.float64)
    t_ext = (rows[0] + E.H1 + pd.Timedelta(days=7)).normalize()
    hx = pd.date_range(t_ext, hours[-1], freq="h", tz="UTC")
    ax = E.instant_state(hx, us, truth)["act"].astype(np.float64)
    Qr = E.recalibrate(Q, rows, pres, t_ext)
    Prx, Pmx = E.causal(Qr, rows, hx, ax), E.markov_rolling(pres, hx, ax)
    Pst = E.stack(Prx, Pmx, hx, pres, t_ext)
    ev_ix = pd.Series(np.arange(len(hx)), index=hx)[hours].values
    F = {"pred": E.causal(Q, rows, hours, act0), "pred_recal": Prx[ev_ix]}
    F["markov"], lam = RM.markov(pres, hours, pre_mask, act0)
    F["markov_roll"] = Pmx[ev_ix]
    F["semimarkov"] = E.semi_markov(pres, hours, us, truth)
    F["blend50"] = np.maximum(0.5 * F["pred_recal"] + 0.5 * F["markov_roll"], 0)
    F["blend50"][:, 0] = np.maximum(F["blend50"][:, 0], act0)
    F["stack"] = Pst[ev_ix]
    F["stack"][:, 0] = np.maximum(F["stack"][:, 0], act0)
    print("forecasts ready", flush=True)

    # minute truth from the first decision hour to the end of the last trip
    n_min = (len(hours) + K_MAX + 2) * 60
    M = minute_truth(us, truth, hours[0], n_min)
    hm = M[:(len(hours) + K_MAX) * 60].reshape(-1, 60, len(us)).max(1)
    ph = pres.loc[hours[0]:hours[0] + pd.Timedelta(hours=len(hours) + K_MAX - 1)].values
    consist = float((hm == ph).mean())
    print("minute truth vs hourly presence agreement", consist, flush=True)
    i0 = np.arange(len(hours)) * 60
    rr = np.arange(len(hours))

    def score(c, Wm):
        K = c.metric(hours)
        Km = minute_metric(c, Wm, M, us, i0)
        i_s = int(c.metric(pre).mean(0).argmin())
        ch = {"static": np.full(len(hours), i_s)}
        for n, P in F.items():
            oi = [us.index(o) for o in c.obl]
            sc = c.expected_metric(P[:, :, oi])
            for e in E.EPS:
                ch[n if e == 0 else f"{n}@{e:g}"] = E.select_margin(sc, i_s, e)
        oi = [us.index(o) for o in c.obl]
        ch["reactive"] = E.select_margin(c.current_metric(act0[:, oi]), i_s, 0)
        ch["oracle"] = K.argmin(1)
        hh = pd.date_range(hours[0] - pd.Timedelta(days=29), hours[-1], freq="h", tz="UTC")
        Kx = c.metric(hh)
        cs = np.vstack([np.zeros((1, Kx.shape[1])), np.cumsum(Kx, 0)])
        e_ = np.arange(len(hours)) + 29 * 24 - K_MAX
        roll = cs[e_] - cs[e_ - 28 * 24]
        ch["static_roll"] = select(roll, i_s)
        dh = {k: K[rr, v] for k, v in ch.items()}
        dm = {k: Km[rr, v] for k, v in ch.items()}
        dm["oracle_minute"] = Km.min(1)                 # oracle under its own metric
        return dh, dm, K, Km

    def rank_stats(K, Km):
        tau, rho, both0, one0, same = [], [], 0, 0, 0
        for a, b in zip(K, Km):
            ca, cb = np.ptp(a) <= 1e-9, np.ptp(b) <= 1e-9
            sa, sb = set(np.nonzero(a <= a.min() + 1e-9)[0]), set(np.nonzero(b <= b.min() + 1e-9)[0])
            same += bool(sa & sb)
            if ca and cb:
                both0 += 1
            elif ca or cb:
                one0 += 1
            else:
                tau.append(kendalltau(a, b, variant="b").statistic)
                rho.append(spearmanr(a, b).statistic)
        return dict(n=len(K), both_constant=both0, one_constant=one0, tau=tau, rho=rho, same_best=same)

    def summ(st):
        n = st["n"]
        t, r = np.array(st["tau"]), np.array(st["rho"])
        return dict(n=n, share_both_constant=st["both_constant"] / n, share_one_constant=st["one_constant"] / n,
                    n_ranked=len(t), tau_mean=float(t.mean()), tau_median=float(np.median(t)),
                    tau_p10=float(np.percentile(t, 10)), rho_mean=float(r.mean()), rho_median=float(np.median(r)),
                    rho_p10=float(np.percentile(r, 10)), share_same_best=st["same_best"] / n)

    out = {"run": run, "n_hours": len(hours), "truth": truth, "units": units, "minute_vs_hourly_presence": consist,
           "corridors": {}}
    feats = {k: json.loads(G.GEOJSON[k].read_text())["features"] for k in G.CORRIDORS}
    for key in G.CORRIDORS:
        c0 = C.Corridor(key, C.presence())
        if units == "oblast":
            c = C.Corridor(key, pres)
        else:
            routes = [r for r in RA.corridor_routes_raion(key) if r["id"] in c0.ids]
            c = C.Corridor(key, pres, routes=routes)
        ids = [f"R{i + 1}" if key == "lviv_kyiv" else f"{key}_R{i + 1}" for i in range(len(feats[key]))]
        bins = {rid: minute_bins_ors(f, units) for rid, f in zip(ids, feats[key]) if rid in c.ids}
        dh, dm, K, Km = score(c, minute_weights(c, bins))
        st = rank_stats(K, Km)
        out["corridors"][key] = {"hourly": {n: C.impr(dh["static"], v) for n, v in dh.items() if n != "static"},
                                 "minute": {n: C.impr(dm["static"], v) for n, v in dm.items() if n != "static"},
                                 "static_km_hourly": float(dh["static"].mean()),
                                 "static_km_minute": float(dm["static"].mean()), "rank": summ(st)}
        print(key, "hourly", round(out["corridors"][key]["hourly"]["blend50"], 2), "minute",
              round(out["corridors"][key]["minute"]["blend50"], 2), flush=True)

    g, cities = GC.load_graph()
    if units == "oblast":
        gr = g
    else:
        Ed = pd.read_csv(RAION_GRAPH / "edges.csv")
        gr = nx.Graph()
        for r in Ed.itertuples():
            gr.add_edge(int(r.u), int(r.v), length_m=r.length_m, time_s=r.time_s,
                        profile=json.loads(r.profile_json), fwd=(int(r.u), int(r.v)))
    csr = GC.Csr(g)
    pooled_h, pooled_m, ost = {}, {}, {"tau": [], "rho": [], "both_constant": 0, "one_constant": 0, "same_best": 0, "n": 0}
    for a_, b_ in od_pairs(g, cities):
        cand = E._cand(GC, g, cities, a_, b_, csr)
        rts = [GC.path_route(gr, p, f"{a_}-{b_}#{i}") for i, p in enumerate(cand)]
        c = C.Corridor("od", pres, routes=rts)
        bins = {f"{a_}-{b_}#{i}": minute_bins_path(gr, p) for i, p in enumerate(cand) if f"{a_}-{b_}#{i}" in c.ids}
        dh, dm, K, Km = score(c, minute_weights(c, bins))
        for k, v in dh.items():
            pooled_h.setdefault(k, []).append(v)
        for k, v in dm.items():
            pooled_m.setdefault(k, []).append(v)
        st = rank_stats(K, Km)
        for k in ("tau", "rho"):
            ost[k] += st[k]
        for k in ("both_constant", "one_constant", "same_best", "n"):
            ost[k] += st[k]
    Sh = {k: np.sum(v, axis=0) for k, v in pooled_h.items()}
    Sm = {k: np.sum(v, axis=0) for k, v in pooled_m.items()}
    o = {}
    for tag, S in (("hourly", Sh), ("minute", Sm)):
        o[tag] = {"pooled": {k: C.impr(S["static"], v) for k, v in S.items() if k != "static"},
                  "ci_vs_static": {k: C.block_bootstrap_impr(S["static"], S[k], block=72)
                                   for k in ("blend50", "markov_roll", "static_roll", "pred_recal") if k in S},
                  "paired": {"blend50-markov_roll": E.paired_ci(S["static"], S["blend50"], S["markov_roll"]),
                             "blend50-static_roll": E.paired_ci(S["static"], S["blend50"], S["static_roll"])},
                  "static_km_mean": float(S["static"].mean())}
    o["rank"] = summ(ost)
    out["osm"] = o
    np.savez_compressed(OUT / f"{run}_pooled.npz", hours=hours.tz_convert(None).values,
                        **{f"h_{k.replace('@', '_at_')}": v for k, v in Sh.items()},
                        **{f"m_{k.replace('@', '_at_')}": v for k, v in Sm.items()})
    return out


def gate(run, out):
    """reproduction of the stored hourly results of the run (PREREG gate)."""
    ev = json.loads((RUNS / run / "eval.json").read_text())
    bad = []
    for k, v in ev["osm"]["pooled"].items():
        mine = out["osm"]["hourly"]["pooled"].get(k)
        if mine is None or abs(mine - v) >= 0.01:
            bad.append(("osm", k, v, mine))
    for key, d in ev["corridors"].items():
        for k, v in d.items():
            if k == "static_km":
                continue
            mine = out["corridors"][key]["hourly"].get(k)
            if mine is None or abs(mine - v) >= 0.01:
                bad.append((key, k, v, mine))
    ci = ev["osm"]["ci_vs_static"]["blend50"]; mci = out["osm"]["hourly"]["ci_vs_static"]["blend50"]
    pc = ev["osm"]["paired"]["blend50-markov_roll"]; mpc = out["osm"]["hourly"]["paired"]["blend50-markov_roll"]
    for a, b in zip(ci + pc, mci + mpc):
        if abs(a - b) >= 0.01:
            bad.append(("ci", a, b))
    return bad


def main():
    run = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{run}.json"
    assert not dst.exists(), f"refusing to overwrite {dst}"
    cfg = json.loads((RUNS / run / "config.json").read_text())
    truth, units = cfg["cfg"].get("truth", "raion"), cfg["cfg"].get("units", "raion")
    T_EVAL, T_END = E.UTC(cfg["win"]["T_EVAL"]), E.UTC(cfg["win"]["T_END"])
    E.NAME = run
    t0 = time.time()
    pres, adj = E.load_inputs(truth, units)
    z = np.load(RUNS / run / "probs.npz", allow_pickle=True)
    Q, rows = z["Q"], pd.DatetimeIndex(z["rows"]).tz_localize("UTC")
    out = evaluate(run, Q, rows, pres, T_EVAL, T_END, truth, units)
    out["gate_failures"] = gate(run, out)
    out["minutes_runtime"] = (time.time() - t0) / 60
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print("gate failures:", out["gate_failures"][:10], len(out["gate_failures"]))
    h, m = out["osm"]["hourly"], out["osm"]["minute"]
    print("OSM C4 hourly %.2f %s | minute %.2f %s ; C4-mkroll hourly %s minute %s" % (
        h["pooled"]["blend50"], h["ci_vs_static"]["blend50"], m["pooled"]["blend50"], m["ci_vs_static"]["blend50"],
        h["paired"]["blend50-markov_roll"], m["paired"]["blend50-markov_roll"]))


if __name__ == "__main__":
    main()
