#!/usr/bin/env python3
"""Verify Main Tables 1-3, Supplement S8, and Figs 1/4/5
directly from raw per-record integer counts and measured figure archives."""
import csv
import sys
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "data"
sys.path.insert(0, str(ROOT / "scripts"))


def assert_close(name, got, expected, tol=0.015):
    if abs(got - expected) > tol:
        raise AssertionError(f"Mismatch for {name}: got {got:.6f}, expected {expected:.6f} (tol {tol})")


def verify_main_table1_and_fig4():
    """Verify every cell of Main Table 1, within-fit unmatched drops, and the 90,497 breakdown."""
    by_mf = defaultdict(lambda: defaultdict(int))
    with (DATA / "shared_readout_counts.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["model"], r["readout"], r["fit"])
            for col in ("weak_P_hit10", "weak_P_n", "weak_S_hit10", "weak_S_n",
                        "all_hit10", "all_hit50", "all_n", "annotated_unmatched",
                        "full_unmatched", "weak_P_hit50", "weak_S_hit50"):
                by_mf[key][col] += int(r[col])

    agg = {}
    models = sorted({k[0] for k in by_mf})
    for m in models:
        for ro in ("local", "interval"):
            fits = sorted({k[2] for k in by_mf if k[0] == m and k[1] == ro})
            wp, ws, a10, a50, lf1, ff1 = [], [], [], [], [], []
            for ft in fits:
                d = by_mf[(m, ro, ft)]
                wp.append(100.0 * d["weak_P_hit10"] / d["weak_P_n"])
                ws.append(100.0 * d["weak_S_hit10"] / d["weak_S_n"])
                a10.append(100.0 * d["all_hit10"] / d["all_n"])
                a50.append(100.0 * d["all_hit50"] / d["all_n"])
                lf1.append(100.0 * 2 * d["all_hit50"] / (2 * d["all_hit50"] + d["annotated_unmatched"] + (d["all_n"] - d["all_hit50"])))
                ff1.append(100.0 * 2 * d["all_hit50"] / (2 * d["all_hit50"] + d["full_unmatched"] + (d["all_n"] - d["all_hit50"])))
            agg[(m, ro)] = dict(
                wp=float(np.mean(wp)), ws=float(np.mean(ws)),
                a10=float(np.mean(a10)), a50=float(np.mean(a50)),
                lf1=float(np.mean(lf1)), ff1=float(np.mean(ff1)),
            )

    expected_t1 = {
        "deepsub_scratch":  (25.95, 59.74,  9.41, 26.16, 65.07, 23.35),
        "deepsub_imagenet": (24.81, 72.37, 15.03, 28.20, 69.12, 33.93),
        "scratch":          (34.25, 85.21, 30.87, 40.09, 82.25, 41.60),
        "pretrained":       (27.78, 67.21, 16.92, 31.15, 75.71, 23.87),
        "adapted":          (40.31, 92.15, 43.69, 44.95, 90.34, 41.27),
        "standard_tf":      (40.32, 92.16, 43.70, 44.96, 90.36, 41.22),
        "same_time":        (40.62, 92.24, 44.11, 45.47, 90.16, 41.49),
        "aligned":          (42.21, 92.66, 44.50, 46.48, 90.46, 41.56),
    }
    for m, (ewp, elf1, ews, ea10, ea50, eff1) in expected_t1.items():
        g = agg[(m, "interval")]
        assert_close(f"T1 {m} weak_P", g["wp"], ewp)
        assert_close(f"T1 {m} lab_F1", g["lf1"], elf1)
        assert_close(f"T1 {m} weak_S", g["ws"], ews)
        assert_close(f"T1 {m} all_10", g["a10"], ea10)
        assert_close(f"T1 {m} all_50", g["a50"], ea50)
        assert_close(f"T1 {m} full_F1", g["ff1"], eff1)

    # Paired deltas at bottom of Main Table 1
    assert_close("T1 Delta vs Adapted weak_P", agg[("aligned", "interval")]["wp"] - agg[("adapted", "interval")]["wp"], 1.90)
    assert_close("T1 Delta vs Adapted lab_F1", agg[("aligned", "interval")]["lf1"] - agg[("adapted", "interval")]["lf1"], 0.51)
    assert_close("T1 Delta vs Same-time weak_P", agg[("aligned", "interval")]["wp"] - agg[("same_time", "interval")]["wp"], 1.59)
    assert_close("T1 Delta vs Same-time lab_F1", agg[("aligned", "interval")]["lf1"] - agg[("same_time", "interval")]["lf1"], 0.42)
    assert_close("T1 Full F1 diff vs scratch", agg[("aligned", "interval")]["ff1"] - agg[("scratch", "interval")]["ff1"], -0.04)

    # Within-fit averaged unmatched reductions (Local -> Interval)
    expected_red = {
        "deepsub_scratch":  33.50,
        "deepsub_imagenet": 30.66,
        "scratch":          76.40,
        "pretrained":        8.79,
        "adapted":          35.18,
        "standard_tf":      35.08,
        "same_time":        34.61,
        "aligned":          33.20,
    }
    for m, er in expected_red.items():
        fits = sorted({k[2] for k in by_mf if k[0] == m and k[1] == "local"})
        drops = [
            100.0 * (1.0 - by_mf[(m, "interval", ft)]["annotated_unmatched"] /
                     by_mf[(m, "local", ft)]["annotated_unmatched"])
            for ft in fits
        ]
        assert_close(f"Within-fit unmatched drop {m}", float(np.mean(drops)), er)

    # Exact fixed-aligned local -> interval report decomposition
    loc = by_mf[("aligned", "local", "ALIGNED_FROZEN")]
    itv = by_mf[("aligned", "interval", "ALIGNED_FROZEN")]
    assert loc["all_n"] == 345157 and itv["all_n"] == 345157
    assert loc["all_hit50"] == 312460 and itv["all_hit50"] == 312217
    assert loc["all_hit50"] - itv["all_hit50"] == 243
    assert loc["annotated_unmatched"] == 24761 and itv["annotated_unmatched"] == 16540
    assert loc["annotated_unmatched"] - itv["annotated_unmatched"] == 8221
    assert itv["full_unmatched"] == 845066
    assert itv["full_unmatched"] - itv["annotated_unmatched"] == 828526
    loc_unlab = loc["full_unmatched"] - loc["annotated_unmatched"]
    itv_unlab = itv["full_unmatched"] - itv["annotated_unmatched"]
    assert loc_unlab - itv_unlab == 82033
    assert (loc["all_hit50"] + loc["full_unmatched"]) - (itv["all_hit50"] + itv["full_unmatched"]) == 90497
    assert (loc["weak_P_hit10"] - itv["weak_P_hit10"]) == 745
    assert (loc["weak_S_hit10"] - itv["weak_S_hit10"]) == 2
    assert loc["weak_P_n"] == 53585 and loc["weak_S_n"] == 52530
    assert itv["weak_P_hit50"] == 45642 and itv["weak_S_hit50"] == 44514
    assert_close("Broad recall drop pp", 100.0 * (itv["all_hit50"] - loc["all_hit50"]) / loc["all_n"], -0.0704, tol=0.001)
    assert_close("Fixed aligned lab F1 local", agg[("aligned", "local")]["lf1"], 91.58)
    assert_close("Fixed aligned lab F1 interval", agg[("aligned", "interval")]["lf1"], 92.66)
    print("  [OK] Main Table 1 (all 8x6 cells), within-fit unmatched drops (incl. 76.40%), and 90,497 decomposition")


def verify_main_table2_and_counts():
    """Verify every cell of Main Table 2 and the unmatched-pick counts directly from development_record_counts.csv."""
    by_ms = defaultdict(lambda: defaultdict(int))
    by_src_seed = defaultdict(lambda: defaultdict(int))
    with (DATA / "development_record_counts.csv").open() as f:
        for r in csv.DictReader(f):
            m, sd, src = r["method"], r["seed"], r["source"]
            for col in ("weak_hit", "weak_gt", "weak_P_hit", "weak_P_gt",
                        "weak_S_hit", "weak_S_gt", "tp50", "gt", "known_unmatched"):
                by_ms[(m, sd)][col] += int(r[col])
            if m in ("ALIGNED", "EPISODE_APEX"):
                by_src_seed[(src, sd)][m] += int(r["known_unmatched"])

    seeds = sorted({k[1] for k in by_ms})
    assert len(seeds) == 3

    expected_t2 = {
        "CNN":              (48.40, 37.29, 56.74, 94.40, 92.14, 32042),
        "ALIGNED":          (49.62, 39.23, 57.43, 94.50, 92.32, 31179),
        "CNN_EPISODE_APEX": (48.19, 36.84, 56.72, 94.34, 93.79, 20834),
        "EPISODE_APEX":     (49.58, 39.14, 57.43, 94.46, 93.75, 21497),
    }
    for arm, (ewps, ewp, ews, er50, elf1, eunm) in expected_t2.items():
        wps = np.mean([100.0 * by_ms[(arm, s)]["weak_hit"] / by_ms[(arm, s)]["weak_gt"] for s in seeds])
        wp  = np.mean([100.0 * by_ms[(arm, s)]["weak_P_hit"] / by_ms[(arm, s)]["weak_P_gt"] for s in seeds])
        ws  = np.mean([100.0 * by_ms[(arm, s)]["weak_S_hit"] / by_ms[(arm, s)]["weak_S_gt"] for s in seeds])
        r50 = np.mean([100.0 * by_ms[(arm, s)]["tp50"] / by_ms[(arm, s)]["gt"] for s in seeds])
        lf1 = np.mean([100.0 * 2 * by_ms[(arm, s)]["tp50"] /
                       (2 * by_ms[(arm, s)]["tp50"] + by_ms[(arm, s)]["known_unmatched"] +
                        (by_ms[(arm, s)]["gt"] - by_ms[(arm, s)]["tp50"])) for s in seeds])
        unm = np.mean([by_ms[(arm, s)]["known_unmatched"] for s in seeds])
        assert_close(f"T2 {arm} weak_PS", wps, ewps)
        assert_close(f"T2 {arm} weak_P", wp, ewp)
        assert_close(f"T2 {arm} weak_S", ws, ews)
        assert_close(f"T2 {arm} rec50", r50, er50)
        assert_close(f"T2 {arm} lab_F1", lf1, elf1)
        assert_close(f"T2 {arm} unm", unm, eunm, tol=1.0)

    # Check mean within-fit unmatched drop Both On vs Both Off (-32.69%) and Aligned On vs Off (-30.76%)
    drop_both = np.mean([100.0 * (1.0 - by_ms[("EPISODE_APEX", s)]["known_unmatched"] / by_ms[("CNN", s)]["known_unmatched"]) for s in seeds])
    drop_al   = np.mean([100.0 * (1.0 - by_ms[("EPISODE_APEX", s)]["known_unmatched"] / by_ms[("ALIGNED", s)]["known_unmatched"]) for s in seeds])
    assert_close("T2 Both On vs Both Off unmatched drop", drop_both, 32.69)
    assert_close("T2 Aligned interval unmatched drop", drop_al, 30.76)

    # Verify the unmatched-pick counts event-level cumulative reduction & other-43 average
    sources = sorted({k[0] for k in by_src_seed})
    assert len(sources) == 44
    deltas = {src: sum(by_src_seed[(src, s)]["ALIGNED"] - by_src_seed[(src, s)]["EPISODE_APEX"]
                       for s in seeds) for src in sources}
    tot = sum(deltas.values())
    assert tot == 29047
    top_s = max(deltas, key=deltas.get)
    assert top_s == "11733356" and deltas[top_s] == 14610
    assert_close("Rank 1 share", 100.0 * deltas[top_s] / tot, 50.30)
    assert sum(1 for v in deltas.values() if v > 0) == 29
    assert sum(1 for v in deltas.values() if v == 0) == 15

    other_drops = []
    for s in seeds:
        a_sum = sum(by_src_seed[(src, s)]["ALIGNED"] for src in sources if src != top_s)
        e_sum = sum(by_src_seed[(src, s)]["EPISODE_APEX"] for src in sources if src != top_s)
        other_drops.append(100.0 * (1.0 - e_sum / a_sum))
    assert_close("Other 43 reduction", float(np.mean(other_drops)), 21.65)
    print("  [OK] Main Table 2 (all 4x6 cells) and the unmatched-pick counts (14,610/29,047 = 50.30%, other 43 = -21.65%)")


def verify_splits_and_figures1_5():
    """Verify Supplement Table S8 splits plus exact Fig. 1 and Fig. 5 archive stats."""
    part_recs = defaultdict(int)
    part_eq = defaultdict(set)
    part_p = defaultdict(int)
    part_s = defaultdict(int)
    with (DATA / "recordings.csv").open() as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            part_recs[sp] += 1
            part_eq[sp].add(r["source_id"])
            if int(r["P_labels"]) > 0:
                part_p[sp] += 1
            if int(r["S_labels"]) > 0:
                part_s[sp] += 1

    assert (part_recs["train"], part_recs["dev"], part_recs["test"]) == (414, 72, 114)
    assert (len(part_eq["train"]), len(part_eq["dev"]), len(part_eq["test"])) == (268, 44, 72)
    assert (part_p["train"], part_p["dev"], part_p["test"]) == (205, 37, 53)
    assert (part_s["train"], part_s["dev"], part_s["test"]) == (367, 68, 101)

    # Fig 1 exact 600-channel check in native samples (columns are [channel, sample])
    f1 = np.load(DATA / "test_weakP_11731031.npz", allow_pickle=False)
    meta1 = json.loads(str(f1["metadata"]))
    ch0, ch1 = meta1["zoom_bounds"][2], meta1["zoom_bounds"][3]
    p_ref = f1["P_ref"][ch0:ch1].astype(np.float64)
    bb = f1["bb_picks_zoom"][np.argsort(f1["bb_picks_zoom"][:, 0]), 1].astype(np.float64)
    al = f1["al_picks_zoom"][np.argsort(f1["al_picks_zoom"][:, 0]), 1].astype(np.float64)
    assert int(np.sum(np.abs(bb - p_ref) <= 10.0)) == 155
    assert int(np.sum(np.abs(al - p_ref) <= 10.0)) == 286
    assert_close("Fig1 med_bb", float(np.median((bb - p_ref) / 100.0)), 0.120, tol=0.002)
    assert_close("Fig1 med_al", float(np.median((al - p_ref) / 100.0)), 0.095, tol=0.002)

    from check_fig5 import load_case, event_data
    from table3 import paired_changes
    load_case()
    for phase,counts in [('P',(12,0,2)),('S',(17,3,14))]:
        d=np.array([a-b for b,a,n in event_data(phase).values()])
        assert (sum(d>0),sum(d==0),sum(d<0))==counts
    expected=[[-.11,-.43,6.37,1.94],[-.07,-.31,7.28,2.30],
              [.52,.35,1.20,.69],[.53,.36,1.24,.71],
              [.25,.02,3.42,1.23],[.27,.07,3.83,1.39]]
    np.testing.assert_allclose([v[2:] for v in paired_changes()],expected,atol=.005)
    print("  [OK] Table 3 (6 x 4), Table S8 splits, Figs. 1, 4 and 5 (11732373, both cables)")

def verify_interval_rules():
    """Recalculate all candidate readouts in Supplement Table S10."""
    models = defaultdict(dict)
    with (DATA / "interval_rule_counts.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            hit, n, matched, total, unmatched = (
                int(r[k]) for k in ("weak_hit","weak_gt","tp50","gt","known_unmatched")
            )
            assert n == 32837 and total == 304579
            models[r["rule"]][int(r["fit"])] = [
                100 * hit / n, 200 * matched / (matched + total + unmatched), unmatched
            ]
    assert all(sorted(fits) == [1,2,3] for fits in models.values())
    rates = {key: np.array([v[k] for k in sorted(v)]) for key,v in models.items()}
    baseline = rates["ALIGNED"]
    expected = {
        "ALIGNED": (49.62,0,92.32,0,31179,0),
        "EPISODE_APEX": (49.58,-.04,93.75,1.43,21497,30.76),
        "CHANGE_BOUNDARY": (47.05,-2.57,93.85,1.53,21176,31.79),
        "LOCAL_BOUNDARY": (47.56,-2.07,93.86,1.55,21138,31.89)
    }
    results = {}
    for rule,values in expected.items():
        a = rates[rule]
        recall, f1, count = a.mean(axis=0)
        delta = (a - baseline).mean(axis=0)
        drop = 100 * (1 - a[:,2] / baseline[:,2]).mean()
        actual = [round(recall,2), round(delta[0],2), round(f1,2),
                  round(delta[1],2), round(count), round(drop,2)]
        assert tuple(actual) == values, (rule, actual, values)
        results[rule] = actual
    print("  [OK] Table S10: four readouts on 72 validation recordings, three paired fits")
    return results


def main():
    print("Verifying manuscript tables and figures directly from archived per-record counts...")
    verify_main_table1_and_fig4()
    verify_main_table2_and_counts()
    verify_splits_and_figures1_5()
    verify_interval_rules()
    print("PASS: Every verified table cell, contrast, split count, and figure statistic matches.")


if __name__ == "__main__":
    main()
