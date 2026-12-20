#!/usr/bin/env python3
"""Sec. 9.5: per-case results of the gate-level prediction of the noisy k_opt, read from
table10_results.json (written by validate_gate_level.py; nothing is simulated here).

For each target instance -- {13} (Figure 3) and {2, 13, 27} (table in the text) -- and for each
device and calibration instance it prints: true and ideal k_opt, loss of the ideal formula, and
for the three-parameter estimator (Sec. 9.2), the estimator rescaled by the CNOT ratio and the
depolarization-only fit (Sec. 9.3) the fraction of repetitions with the correct k_opt and the
mean loss in percentage points.  It also prints the counts quoted in Sec. 9.5 (iv).
Writes table_gate_level_targets.csv.
Usage: python table_gate_level_targets.py
"""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "table10_results.json")))
LAB = {"M1": "{13}", "M3g": "{2,13,27}", "M4s": "{8,...,11}", "M2s": "{12,13}", "M1b": "{22}", "M2g": "{5,22}"}
CALS = ["M4s", "M2s", "M1b", "M2g"]                 # 36, 44, 60, 90 CNOTs per iteration
DEVS = ["A_inc", "A", "B", "C"]                     # A_ro (readout error) printed separately
THRESH = 0.9   # a case counts as correct if k_opt is right in at least 90% of the repetitions

rows = []
def cell(r):
    return f"{100 * r['correct']:.0f}%" + (f", -{r['loss_pp']:.1f} pp" if r["loss_pp"] >= 0.05 else "")

for tgt in ["M1", "M3g"]:
    print(f"\n== target {LAB[tgt]} ==")
    print(f"{'device':>6} {'calib.':>11} {'CX':>4} {'k true/ideal':>12} {'ideal loss':>10} | "
          f"{'estimator':>14} {'rescaled':>14} {'dep. only':>14} {'chi2_red':>9}")
    n_est = n_dep = n_id = n_tot = 0
    for dev in DEVS + ["A_ro"]:
        for c in CALS:
            r = res[f"{dev}|{c}->{tgt}"]
            print(f"{dev:>6} {LAB[c]:>11} {r['cx_cal']:4d} {str(r['ktrue']) + ' / ' + str(r['kid']):>12} "
                  f"{r['loss_id_pp']:9.2f}  | {cell(r['plain']):>14} {cell(r['scaled']):>14} {cell(r['dep']):>14} "
                  f"{r['chi2']:9.1f}")
            rows.append([LAB[tgt], dev, LAB[c], r["cx_cal"], r["cx_tgt"], r["ktrue"], r["kid"],
                         round(r["loss_id_pp"], 3), r["plain"]["correct"], round(r["plain"]["loss_pp"], 3),
                         r["scaled"]["correct"], round(r["scaled"]["loss_pp"], 3), r["dep"]["correct"],
                         round(r["dep"]["loss_pp"], 3), round(r["chi2"], 2)])
            if dev in DEVS:
                n_tot += 1
                n_est += r["plain"]["correct"] >= THRESH
                n_dep += r["dep"]["correct"] >= THRESH
                n_id += r["ktrue"] == r["kid"]
    print(f"cases (devices A_inc, A, B, C): {n_tot}; correct (>= {100*THRESH:.0f}% of repetitions): estimator {n_est}, depolarization-only fit "
          f"{n_dep}; ideal formula already exact in {n_id}")

with open(os.path.join(HERE, "table_gate_level_targets.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["target", "device", "calibration", "cx_cal", "cx_tgt", "k_true", "k_ideal", "loss_ideal_pp",
                "est_correct", "est_loss_pp", "rescaled_correct", "rescaled_loss_pp", "dep_correct",
                "dep_loss_pp", "chi2_red"])
    w.writerows(rows)
print("\ntable_gate_level_targets.csv written")
