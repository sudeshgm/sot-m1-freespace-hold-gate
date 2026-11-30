"""Tuning on split A, bootstrap plan, split-B scoring and the section-10 decision.

  python scripts/analyze.py tune_short   -> results/tuning_shortcuts.json, work/gate_params_m.json
  python scripts/analyze.py tune_gate    -> results/tuning_gate.json, work/gate_params.json
  python scripts/analyze.py plan         -> results/bootstrap_plan.json (before the gate is scored on B)
  python scripts/analyze.py final        -> results/results.json
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sotm1 import wrappers as Wr  # noqa: E402
from sotm1.config import WORK  # noqa: E402
from sotm1.pipeline import SUBSETS, TRACKERS  # noqa: E402

RES = "results"
N_BOOT, SEED = 2000, 0
FAM_CFGS = {"S1": [None], "S2cv": [None], "S2snap": [None], "RAW": [None], "S3": Wr.S3_CFGS,
            "S4": Wr.S4_CFGS, "S4ideal": [None], "S5": Wr.THETA_GRID, "S6": [None], "S7": Wr.S4_CFGS}
SHORTCUTS = ["S1", "S2cv", "S2snap", "S3", "S4", "S5", "S6", "S7"]  # the primary max (S1-S7)
SI = {s: i for i, s in enumerate(SUBSETS)}


def load(stage):
    return pickle.load(open(os.path.join(WORK, f"{stage}.pkl"), "rb"))["records"]


def recs(records, split=None, cat="car"):
    r = [x for x in records if x["cat"] == cat and (split is None or x["split"] == split)]
    return sorted(r, key=lambda x: x["tid"])


def fam_sums(rs, trk, fam):
    """(n_tracklets, C, 7) success sums and (n, C, 7) precision sums."""
    key = "_" if fam in ("S1", "S2cv", "S2snap") else trk
    s = np.stack([x["res"][key][fam][0] for x in rs]); p = np.stack([x["res"][key][fam][1] for x in rs])
    return s, p


def counts(rs):
    return np.stack([x["counts"] for x in rs]).astype(float)


def jdump(obj, name):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1, default=float)


def raw_all_frames(trk):
    """Sanity: the raw tracker's Success over all frames incl. first (Open3DSOT style),
    with the IoU tolerance (exact) and without it (floating-point, as Open3DSOT)."""
    from sotm1.data import build_index
    from sotm1.geometry import iou3d
    from sotm1.metrics import success_auc
    from sotm1.pipeline import TRACKER_CSV, load_tracker
    idx = build_index()
    T = load_tracker(TRACKER_CSV[(trk, "car")])
    g = np.concatenate([t.gt for t in idx.tracklets["car"]])
    p = np.concatenate([T[t.tid] for t in idx.tracklets["car"]])
    iou = iou3d(p, g)
    return dict(tol_1e9=success_auc(iou), tol_0=success_auc(iou, tol=0.0), n_frames=len(g))


def tune_short():
    rec = load("short")
    A, B = recs(rec, "A"), recs(rec, "B")
    nA = counts(A)[:, 0].sum()
    out, mparams = {}, {}
    allr = recs(rec)
    for trk in TRACKERS:
        o = {}
        for fam, cfgs in FAM_CFGS.items():
            s, _ = fam_sums(A, trk, fam)
            sc = s[:, :, 0].sum(0) / nA
            j = int(np.argmax(sc))  # first maximum in grid order
            o[fam] = dict(best_cfg=cfgs[j], best_idx=j, success_A=float(sc[j]),
                          grid=[[c, float(v)] for c, v in zip(cfgs, sc)] if len(cfgs) > 1 else None)
        o["RAW_all_frames_incl_first"] = raw_all_frames(trk)
        out[trk] = o
        mparams[trk] = {"m": o["S4"]["best_cfg"][0]}
    out["n_frames_A"] = nA; out["n_tracklets_A"] = len(A); out["n_tracklets_B"] = len(B)
    jdump(out, "tuning_shortcuts.json")
    json.dump(mparams, open(os.path.join(WORK, "gate_params_m.json"), "w"))
    for trk in TRACKERS:
        print(trk, {f: (out[trk][f]["best_cfg"], round(out[trk][f]["success_A"], 2)) for f in FAM_CFGS},
              "all-frames", out[trk]["RAW_all_frames_incl_first"])


def tune_gate():
    rec = load("gateA")
    A = recs(rec, "A")
    nA = counts(A)[:, 0].sum()
    m = json.load(open(os.path.join(WORK, "gate_params_m.json")))
    out, params = {}, {}
    for trk in TRACKERS:
        s = np.stack([x["res"][trk]["GATE"][0] for x in A])
        sc = s[:, :, 0].sum(0) / nA
        j = int(np.argmax(sc))
        a, b = Wr.GATE_CFGS[j]
        params[trk] = dict(a=a, b=b, m=m[trk]["m"])
        out[trk] = dict(best=params[trk], success_A=float(sc[j]),
                        grid=[[list(c), float(v)] for c, v in zip(Wr.GATE_CFGS, sc)])
        print(trk, params[trk], round(float(sc[j]), 2))
    jdump(out, "tuning_gate.json")
    json.dump(params, open(os.path.join(WORK, "gate_params.json"), "w"))


def boot_weights(n):
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(float)


def shortcut_B(rs, trk, tuned, sub="all"):
    """dict fam -> per-tracklet success sums at the tuned config, subset ``sub``."""
    out = {}
    for fam in SHORTCUTS + ["S4ideal", "RAW"]:
        s, p = fam_sums(rs, trk, fam)
        j = tuned[trk][fam]["best_idx"]
        out[fam] = (s[:, j, SI[sub]], p[:, j, 0])
    return out


def plan():
    rec = load("short")
    B = recs(rec, "B")
    tuned = json.load(open(os.path.join(RES, "tuning_shortcuts.json")))
    W = boot_weights(len(B))
    n = counts(B)[:, 0]
    out = dict(n_boot=N_BOOT, seed=SEED, generator="numpy.random.default_rng(0).multinomial(n, 1/n, 2000)",
               n_tracklets_B=len(B), tracklet_order="sorted instance token",
               weights_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
               tracklet_ids_sha256=hashlib.sha256("\n".join(x["tid"] for x in B).encode()).hexdigest(),
               contrast_statistic="per draw: Success(gate) - max over tuned S1-S7 of Success; SE = sd of draws; "
                                  "CI = 2.5/97.5 percentiles", trackers={})
    for trk in TRACKERS:
        sb = shortcut_B(B, trk, tuned)
        scores = {f: float(v[0].sum() / n.sum()) for f, v in sb.items()}
        best = max(SHORTCUTS, key=lambda f: scores[f])
        draws = np.stack([(W @ sb[f][0]) / (W @ n) for f in SHORTCUTS])
        mx = draws.max(0)
        out["trackers"][trk] = dict(success_B=scores, best_shortcut=best, best_success_B=scores[best],
                                    se_best_shortcut_success=float(mx.std(ddof=1)),
                                    ci95_best_shortcut_success=[float(np.percentile(mx, 2.5)),
                                                                float(np.percentile(mx, 97.5))])
        print(trk, best, round(scores[best], 2), "SE", round(float(mx.std(ddof=1)), 3))
    jdump(out, "bootstrap_plan.json")


def final():
    rec_s, rec_g = load("short"), load("gateB")
    tuned = json.load(open(os.path.join(RES, "tuning_shortcuts.json")))
    params = json.load(open(os.path.join(WORK, "gate_params.json")))
    planj = json.load(open(os.path.join(RES, "bootstrap_plan.json")))
    B = recs(rec_s, "B"); Bg = recs(rec_g, "B")
    assert [x["tid"] for x in B] == [x["tid"] for x in Bg]
    W = boot_weights(len(B))
    assert hashlib.sha256(W.tobytes()).hexdigest() == planj["weights_sha256"]
    C = counts(B)
    out = dict(params=params, trackers={})
    for trk in TRACKERS:
        r = {}
        g = {v: (np.stack([x["res"][trk]["GATE_" + v][0][0] for x in Bg]),
                 np.stack([x["res"][trk]["GATE_" + v][1][0] for x in Bg])) for v in ("full", "hit", "pass", "occ")}
        sc = {}
        for sub in SUBSETS:
            n = C[:, SI[sub]].sum()
            sb = shortcut_B(B, trk, tuned, sub)
            sc[sub] = {f: float(v[0].sum() / n) if n else float("nan") for f, v in sb.items()}
            for v in g:
                sc[sub]["GATE_" + v] = float(g[v][0][:, SI[sub]].sum() / n) if n else float("nan")
            sc[sub]["n_frames"] = int(n)
        n = C[:, 0]
        prec = {f: float(v[1].sum() / n.sum()) for f, v in shortcut_B(B, trk, tuned).items()}
        prec["GATE_full"] = float(g["full"][1][:, 0].sum() / n.sum())
        sball = shortcut_B(B, trk, tuned)
        best = max(SHORTCUTS, key=lambda f: sc["all"][f])
        Ct = sc["all"]["GATE_full"] - sc["all"][best]
        meth = (W @ g["full"][0][:, 0]) / (W @ n)
        mx = np.stack([(W @ sball[f][0]) / (W @ n) for f in SHORTCUTS]).max(0)
        d = meth - mx
        se = float(d.std(ddof=1)); lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        best_inf = max(SHORTCUTS, key=lambda f: sc["INFORM"][f])
        inf_gain = sc["INFORM"]["GATE_full"] - sc["INFORM"][best_inf]
        infx_best = max(SHORTCUTS, key=lambda f: sc["INFORM_x"][f])
        # fixed-best-shortcut bootstrap (reported only)
        dfix = meth - (W @ sball[best][0]) / (W @ n)
        sec = {f: sc["all"]["GATE_full"] - sc["all"][f] for f in ("S5", "S6", "S7", "S4ideal")}
        r.update(success=sc, precision=prec, best_shortcut=best, best_shortcut_success=sc["all"][best],
                 gate_success=sc["all"]["GATE_full"], C=Ct, SE=se, ci95=[lo, hi],
                 C_over_SE=Ct / se if se > 0 else float("inf"),
                 fixed_best_bootstrap=dict(SE=float(dfix.std(ddof=1)),
                                           ci95=[float(np.percentile(dfix, 2.5)), float(np.percentile(dfix, 97.5))]),
                 inform_best_shortcut=best_inf, inform_gain=inf_gain,
                 inform_gain_excl_gt_pass_frames=sc["INFORM_x"]["GATE_full"] - sc["INFORM_x"][infx_best],
                 secondary_margins=sec,
                 go_numeric=bool(Ct >= 1.5 and lo > 0 and Ct >= 2 * se),
                 go=bool(Ct >= 1.5 and lo > 0 and Ct >= 2 * se and inf_gain > 0),
                 kill=bool(Ct < 0.5 or (lo <= 0 <= hi)))
        out["trackers"][trk] = r
    # GT pass-through control (split B and all, Car)
    allr = recs(rec_s)
    zi = sum(x["zero_inform"] for x in B); zp = sum(x["zero_inform_pass05"] for x in B)
    out["gt_pass_control"] = dict(split_B=dict(zero_point_inform_frames=zi, with_pass_norm_ge_0_5=zp,
                                               fraction=zp / zi if zi else float("nan")),
                                  all_val=dict(zero_point_inform_frames=sum(x["zero_inform"] for x in allr),
                                               with_pass_norm_ge_0_5=sum(x["zero_inform_pass05"] for x in allr)))
    out["strata_frames_B"] = {s: int(C[:, SI[s]].sum()) for s in SUBSETS}
    # other classes, MBPTrack, Car-tuned parameters, split B and all val
    oth = {}
    pooled = {"B": {}, "all": {}}
    for cat in ("car", "truck", "trailer", "bus"):
        for sp in ("B", "all"):
            rs = recs(rec_s, None if sp == "all" else "B", cat)
            gs = recs(rec_g, None if sp == "all" else "B", cat)
            if cat == "car" and sp == "all":
                continue
            n = counts(rs)[:, 0].sum()
            sb = shortcut_B(rs, "mbptrack", tuned)
            v = {f: float(x[0].sum() / n) for f, x in sb.items()}
            v["GATE_full"] = float(sum(x["res"]["mbptrack"]["GATE_full"][0][0][0] for x in gs) / n)
            v["n_frames"] = int(n)
            v["best_shortcut"] = max(SHORTCUTS, key=lambda f: v[f])
            v["C"] = v["GATE_full"] - v[v["best_shortcut"]]
            oth[f"{cat}/{sp}"] = v
            for f in list(sb) + ["GATE_full"]:
                pooled[sp][f] = pooled[sp].get(f, 0.0) + sum(x[0].sum() for x in [sb[f]]) if f in sb else \
                    pooled[sp].get(f, 0.0) + v["GATE_full"] * n
            pooled[sp]["n"] = pooled[sp].get("n", 0) + n
    out["mbptrack_other_classes"] = oth
    pl = {}
    for sp in ("B",):
        n = pooled[sp]["n"]
        p = {f: float(val / n) for f, val in pooled[sp].items() if f != "n"}
        p["best_shortcut"] = max(SHORTCUTS, key=lambda f: p[f]); p["C"] = p["GATE_full"] - p[p["best_shortcut"]]
        p["n_frames"] = int(n)
        pl[sp] = p
    out["mbptrack_pooled_car_truck_trailer_bus"] = pl
    T = out["trackers"]
    ngo = sum(T[t]["go"] for t in TRACKERS); nkill = sum(T[t]["kill"] for t in TRACKERS)
    ngo_num = sum(T[t]["go_numeric"] for t in TRACKERS)
    validity = json.load(open(os.path.join(RES, "validity.json")))["PASS"]
    if not validity:
        dec, clause = "INCONCLUSIVE", "section-8 validity check failed"
    elif ngo >= 2:
        dec, clause = "GO", f"GO: {ngo}/3 trackers meet C>=+1.5, CI lower bound >0, C>=2SE and INFORM gain >0"
    elif nkill >= 2:
        dec, clause = "KILL", f"KILL: {nkill}/3 trackers have C<+0.5 or a 95% CI covering 0"
    else:
        dec, clause = "INCONCLUSIVE", (f"neither GO ({ngo}/3, numeric {ngo_num}/3) nor KILL ({nkill}/3) met")
    out["decision"] = dict(verdict=dec, clause=clause, n_go=ngo, n_go_numeric=ngo_num, n_kill=nkill)
    jdump(out, "results.json")
    for t in TRACKERS:
        x = T[t]
        print(t, "gate", round(x["gate_success"], 2), "best", x["best_shortcut"], round(x["best_shortcut_success"], 2),
              "C", round(x["C"], 3), "SE", round(x["SE"], 3), "CI", np.round(x["ci95"], 3), "INFORM", round(x["inform_gain"], 3))
    print(out["decision"])


if __name__ == "__main__":
    globals()[sys.argv[1]]()
