"""Verify evaluation inputs, key figure measurements and paper figure, table and CSV fingerprints."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = json.loads((ROOT / "reference_outputs.json").read_text(encoding="utf-8"))


def hashes(folder, group):
    found = {}
    for name in REF[group]:
        path = folder / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty file: {path}")
        found[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def check_inputs():
    files = hashes(ROOT / "data", "inputs")
    changed = [k for k, digest in files.items() if digest != REF["inputs"][k]]
    if changed:
        raise ValueError(f"Evaluation inputs differ from the archived input manifest: {changed}")
    print(f"Input digests: {len(files)} evaluation files match the archived input manifest.")


def check_plotted_values(folder):
    def read(name):
        with (folder / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def hits(group):
        return [
            sum(abs(float(r[k + "_residual_ms"])) <= 100.0 for r in group)
            for k in ("adapted", "aligned")
        ]

    first = read("Fig1_weak_P")
    assert len(first) == 600 and hits(first) == [155, 286]
    second = read("Fig2a_P_S")
    assert len(second) == 2048
    for phase, idx in [("P", 903), ("S", 1680)]:
        assert [int(r["sample"]) for r in second if int(r[phase + "_pick"])] == [idx]
    attention = read("Fig2b_attention")
    assert len(attention) == 20
    for h in range(1, 5):
        rows = [r for r in attention if int(r["head"]) == h]
        assert [int(r["E2_column_offset"]) for r in rows] == [-8, -4, 0, 4, 8]
        assert abs(sum(float(r["weight"]) for r in rows) - 1) < 1e-6
        for r in rows:
            offset = int(r["E2_column_offset"])
            assert int(r["channel"]) == 3805 + 16 * offset
            assert int(r["mask"]) == int(offset != 0)
            shift = 1.12 * float(r["bias"]) if offset else 0
            assert abs(float(r["offset_s"]) - shift) < 1e-6
            assert abs(float(r["read_time_s"]) - (8.80 + shift)) < 1e-6
    third = read("Fig3bc_picks")
    assert len(third) == 19 and sum(int(r["interval_peak"]) for r in third) == 13
    assert sum(int(r["matched_100ms"]) for r in third) == 13
    assert sum(int(r["matched_100ms"]) * int(r["interval_peak"]) for r in third) == 13
    fourth = {r["weak_phase"]: r for r in read("Fig4_pooled")}
    for phase, high, n, delta in [("P", 12, 14, 1.90), ("S", 17, 34, 0.81)]:
        r = fourth[phase]
        assert (int(r["higher"]), int(r["earthquakes"])) == (high, n)
        assert round(float(r["delta_pp"]), 2) == delta
    fifth = read("Fig5_weak_S")
    assert {r["earthquake"] for r in fifth} == {"11732373"}
    for cable, size, pair in [("KKFLS", 207, [132, 162]), ("TERRA", 143, [82, 117])]:
        rows = [r for r in fifth if r["cable"] == cable]
        assert len(rows) == size and hits(rows) == pair
    assert len(read("Sec3_query_response")) == 19
    edges = read("Interval_gap_checks")
    for gap, kept in [(10, [21]), (11, [10, 22])]:
        assert [
            int(r["sample"]) for r in edges if int(r["inactive_samples"]) == gap and int(r["selected"])
        ] == kept
    print("Checked plotted counts, time picks, earthquake contrasts and gap boundaries.")


def check_outputs(out, strict=False):
    check_plotted_values(out / "values")
    report = {}
    changes = []
    for group in ("figures", "values", "tables"):
        actual = hashes(out if group == "tables" else out / group, group)
        different = [n for n, h in actual.items() if h != REF[group][n]]
        changes.extend(different)
        report[group] = {"sha256": actual, "byte_differences": different}
        print(f"{group}: {len(actual) - len(different)}/{len(actual)} byte-identical to reference.")
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if changes:
        message = f"Byte differences: {changes}. See comparison.json and README for platform notes."
        if strict:
            raise ValueError(message)
        print(f"WARNING: {message}")
