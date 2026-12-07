"""Resubmission R1, Reviewer 2 comment 1: value of routing versus value of forecasting, confirmation periods.
Reads only the stored outputs of the two confirmation runs (no rerun):
  results/p3v6/raion_exp/{obl_c2025,anchor_final}/{eval.json,pooled.npz}
Ladder (OSM primary, 78 OD pairs, pooled reduction of km under alert vs the fixed best pre-test route):
  fixed static -> rolling static (28 d) -> rolling Markov routing -> proposed forecast (C4) -> oracle.
Steps with paired 3-day block CIs (the paper's paired CI), from the pooled hourly series.
  python p3_r1_decomp.py -> results/p3v6/r1_decomp.json"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import p3_core as C  # noqa: E402

RUNS = C.RES / "p3v6" / "raion_exp"
DST = Path(os.environ.get("P3_R1_OUT", C.RES / "p3v6")) / "r1_decomp.json"


def paired_ci(base, a, b, n=1000, seed=7, block=3):            # copy of p3_raion_exp.paired_ci
    rng = np.random.default_rng(seed)
    nd = len(base) // 24
    B, Aa, Bb = (x[:nd * 24].reshape(nd, 24).sum(1) for x in (base, a, b))
    nb = int(np.ceil(nd / block))
    st = rng.integers(0, nd - block + 1, size=(n, nb))
    i = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :nd]
    v = 100 * (Bb[i].sum(1) - Aa[i].sum(1)) / B[i].sum(1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    assert not DST.exists(), DST
    out = {}
    for run, label in (("obl_c2025", "2025 oblasts"), ("anchor_final", "2026 districts")):
        ev = json.loads((RUNS / run / "eval.json").read_text())
        z = np.load(RUNS / run / "pooled.npz")
        S = {k: z[k] for k in ("static", "static_roll", "markov_roll", "blend50", "oracle")}
        p = ev["osm"]["pooled"]
        for k in ("static_roll", "markov_roll", "blend50", "oracle"):          # stored numbers reproduced
            assert abs(C.impr(S["static"], S[k]) - p[k]) < 1e-9, (run, k)
        r = {"label": label, "n_hours": ev["n_hours"],
             "level": {k: p[k] for k in ("static_roll", "markov_roll", "blend50", "oracle")},
             "ci_vs_static": {k: ev["osm"]["ci_vs_static"][k] for k in ("static_roll", "markov_roll", "blend50", "oracle")},
             "better": {k: ev["osm"]["better"][k] for k in ("static_roll", "markov_roll", "blend50")},
             "dT_min": {k: ev["osm"]["dT_min"][k] for k in ("static_roll", "markov_roll", "blend50", "oracle")},
             "steps": {
                 "rolling_static_minus_static": [p["static_roll"], ev["osm"]["ci_vs_static"]["static_roll"]],
                 "markov_roll_minus_static": [p["markov_roll"], ev["osm"]["ci_vs_static"]["markov_roll"]],
                 "markov_roll_minus_rolling_static": [p["markov_roll"] - p["static_roll"],
                                                      paired_ci(S["static"], S["markov_roll"], S["static_roll"])],
                 "c4_minus_markov_roll": [p["blend50"] - p["markov_roll"], ev["osm"]["paired"]["blend50-markov_roll"]],
                 "oracle_minus_c4": [p["oracle"] - p["blend50"], paired_ci(S["static"], S["oracle"], S["blend50"])]},
             "source": f"results/p3v6/raion_exp/{run}/eval.json, pooled.npz"}
        # shares of the C4 gain: routing (rolling Markov) and forecast (C4 - rolling Markov)
        r["share_of_c4_gain"] = {"routing_with_rolling_markov": p["markov_roll"] / p["blend50"],
                                 "forecast_over_rolling_markov": (p["blend50"] - p["markov_roll"]) / p["blend50"]}
        out[run] = r
        print(label, {k: round(v, 2) for k, v in r["level"].items()},
              {k: [round(v[0], 2), [round(x, 2) for x in v[1]]] for k, v in r["steps"].items()})
    DST.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
