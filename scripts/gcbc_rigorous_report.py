"""Report of the rigorous b vs no-b GCBC comparison (protocol: docs/GCBC_DEMO.md, runner scripts/gcbc_rigorous_eval.sh).

    pixi run python scripts/gcbc_rigorous_report.py            # full report (selection table + test table + paired stats)
    pixi run python scripts/gcbc_rigorous_report.py --select   # last line: "<b ckpt> <nob ckpt>" (best on selection bars)

Score: seated = the env's `success` (bar touching the slot only, middle within 1 cm, level within 3 deg) at any step
<= 1000 (50 s at 20 Hz). Selection bars: env seeds 1e6 + 0..29. Test bars: env seeds 2e6 + 0..99 (fresh, identical for
every condition, so the comparison is paired per bar). CIs: Wilson 95 % for a rate; paired bootstrap over bars (10,000
resamples) for a difference; exact McNemar (two-sided binomial on discordant bars) for its p-value.
Writes outputs/gcbc/rigorous_report.csv (one row per condition x subset) and outputs/gcbc/rigorous_report.md.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "outputs/gcbc"
CKPTS = ["01000", "02000", "03000", "04000", "06000", "08000", "10000"]
p = argparse.ArgumentParser()
p.add_argument("--select", action="store_true")
p.add_argument("--max-step", type=int, default=1000)
p.add_argument("--score", choices=["inserted", "seated"], default="inserted",
               help="test score. inserted (user 2026-12-04, primary): the bar sits IN the grooves (touching the slot, not the "
                    "floor, within 1.5 cm of the slot middle along it, anywhere from the back stop to 6 cm out, at seat "
                    "height +- 1 cm, tilt < 5 deg) for 0.5 s, gripper may still hold it; or seated. seated: env success "
                    "(released, pushed to the back within 1 cm, level within 3 deg). Selection always uses seated.")
p.add_argument("--level-cm", type=float, default=4.5, help="|CoM offset| below this: a middle grip hangs level")
a = p.parse_args()


def load(files):
    R = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); R[r["seed"]] = r
    return R


def seated(r):
    return bool(r["seated"] and r["seated_at"] <= a.max_step)


def event_t(r):
    ts = [r["seated_at"]] if r["seated"] else []
    if a.score == "inserted" and r.get("inserted"):
        ts.append(r["inserted_at"])
    return min(ts) if ts else None


def success(r):
    t = event_t(r)
    return t is not None and t <= a.max_step


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sel_runs(arm, c):
    fs = glob.glob(str(G / arm / f"rollout_slot1k_policy_{c}.jsonl")) or glob.glob(str(G / arm / f"rollout_slot2k_policy_{c}.jsonl"))
    return load(fs)


# ---- selection
best, sel_rows = {}, []
for arm in ("gcbc_b_ins", "gcbc_nob_ins"):
    rates = []
    for c in CKPTS:
        R = sel_runs(arm, c)
        R = {s: r for s, r in R.items() if 10 ** 6 <= s < 10 ** 6 + 30}
        k = sum(bool(r["seated"] and r["seated_at"] <= 1000) for r in R.values()); n = len(R)   # selection: always seated <= 1000
        rates.append((k / n if n == 30 else -1, c)); sel_rows.append((arm, c, k, n))
    best[arm] = max(rates, key=lambda x: (x[0], -int(x[1])))[1]
if a.select:
    print(best["gcbc_b_ins"], best["gcbc_nob_ins"]); raise SystemExit

out = ["# GCBC b vs no-b: rigorous comparison", "",
       f"Test score: {a.score} within {a.max_step} steps (selection: seated). Selection bars: seeds 1e6+0..29; test bars: fresh seeds "
       "2e6+0..99, identical across conditions (paired).", "", "## Selection (30 bars per checkpoint)", "",
       "| arm | " + " | ".join(f"{int(c) // 1000}k" for c in CKPTS) + " |", "|---|" + "---|" * len(CKPTS)]
for arm in ("gcbc_b_ins", "gcbc_nob_ins"):
    cells = [f"{k}/{n}" if n else "-" for (ar, c, k, n) in sel_rows if ar == arm]
    out.append(f"| {arm} | " + " | ".join(cells) + " |")
out += ["", f"Selected: b {best['gcbc_b_ins']}, no-b {best['gcbc_nob_ins']}", ""]

# ---- test
conds = [("b (carried b)", "gcbc_b_ins", "test_b"), ("b frozen at t=0 (same weights)", "gcbc_b_ins", "test_frozen"),
         ("no-b", "gcbc_nob_ins", "test_nob"), ("no-b @8k", "gcbc_nob_ins", "test8k_nob"), ("b @10k", "gcbc_b_ins", "test10k_b"), ("no-b @10k", "gcbc_nob_ins", "test10k_nob"),
         ("priv CoM @8k", "gcbc_priv_ins", "test8k_priv"), ("priv CoM @10k", "gcbc_priv_ins", "test10k_priv")]
T = {}
for name, arm, tag in conds:
    R = load(glob.glob(str(G / arm / f"rollout_{tag}_s*.jsonl")))
    if not R and tag.startswith("test10k") and not tag.endswith("priv"):                   # selected checkpoint was 10k: reuse the primary run
        base = "test_nob" if tag.endswith("nob") else "test_b"
        R = load(glob.glob(str(G / arm / f"rollout_{base}_s*.jsonl")))
    T[name] = {s: r for s, r in R.items() if 2 * 10 ** 6 <= s < 2 * 10 ** 6 + 100}
seeds = sorted(set.intersection(*[set(v) for v in T.values() if v])) if any(T.values()) else []
rows = []
out += ["## Test (fresh bars)", "", "| condition | all bars | \\|c\\| < 4.5 cm | \\|c\\| >= 4.5 cm | median steps to seat | "
        "seats after >= 2 lifts with a tilted (> 10 deg) earlier lift |", "|---|---|---|---|---|---|"]
for name, R in T.items():
    if not R:
        continue
    cells = []
    for sub, keep in (("all", lambda r: True), ("near", lambda r: abs(r["com_offset_cm"]) < a.level_cm),
                      ("far", lambda r: abs(r["com_offset_cm"]) >= a.level_cm)):
        x = [success(R[s]) for s in seeds if keep(R[s])]; k, n = sum(x), len(x); lo, hi = wilson(k, n)
        cells.append(f"{k}/{n} = {100 * k / max(n, 1):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]")
        rows.append(dict(condition=name, subset=sub, seated=k, n=n, rate=k / max(n, 1), ci_lo=lo, ci_hi=hi))
    st = [event_t(R[s]) for s in seeds if success(R[s])]
    info = sum(1 for s in seeds if success(R[s]) and len([l for l in R[s].get("lift_log", []) if l["t"] < event_t(R[s])]) >= 2
               and any(l["max_tilt_deg"] > 10 for l in R[s].get("lift_log", [])[:-1]))
    out.append(f"| {name} | " + " | ".join(cells) + f" | {np.median(st) if st else '-'} | {info} |")


def paired(A, B, label):
    x = np.array([success(T[A][s]) for s in seeds], float); y = np.array([success(T[B][s]) for s in seeds], float)
    d = x - y; rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return (f"| {label} | {100 * d.mean():+.0f} pts | [{100 * np.percentile(bs, 2.5):+.0f}, {100 * np.percentile(bs, 97.5):+.0f}] | "
            f"{n10} / {n01} | {pv:.3g} |")


out += ["", f"## Paired differences (same {len(seeds)} bars)", "",
        "| comparison | difference in seat rate | 95% CI (bootstrap) | bars only first / only second seats | McNemar p |",
        "|---|---|---|---|---|"]
for A, B in (("b (carried b)", "no-b"), ("b (carried b)", "b frozen at t=0 (same weights)"), ("b @10k", "no-b @10k"), ("b (carried b)", "no-b @8k"), ("priv CoM @8k", "b (carried b)"), ("priv CoM @8k", "no-b @8k"), ("priv CoM @10k", "no-b @10k")):
    if T.get(A) and T.get(B):
        out.append(paired(A, B, f"{A} - {B}"))
txt = "\n".join(out); print(txt)
(G / f"rigorous_report_{a.score}_{a.max_step}.md").write_text(txt + "\n")
import csv
with open(G / f"rigorous_report_{a.score}_{a.max_step}.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["condition"]); w.writeheader(); w.writerows(rows)
