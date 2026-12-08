"""Re-grip analysis (user 2026-12-04): after a tilted lift, does the policy grip the next time towards the heavy end?

    python3 scripts/gcbc_regrip_report.py

Input: outputs/gcbc/<run>/rollout_regrip_<cond>_s{0,50}.jsonl (scripts/gcbc_regrip_runs.sh: the 100 test bars, seeded,
1000 steps). Per lift (both pads on, bar off the floor >= 0.5 s): grip_s_cm = gripper position along the bar's +x axis
from its middle at lift onset; tilt_signed_deg = tilt at the lift's largest |tilt| (> 0: the +x end went UP, so the heavy
side is towards -x). After a lift tilted > 10 deg the correct next grip is shifted towards the heavy end:
d = -sign(tilt_signed), shift = d * (s_next - s). Categories: towards (shift >= +1 cm), same spot (|shift| < 1 cm),
wrong way (shift <= -1 cm). "Should not" = same spot or wrong way. Also |grip - CoM| before and after.
Writes outputs/gcbc/regrip_report.md.
"""
import glob
import json
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1] / "outputs/gcbc"
CONDS = [("b @8k", "gcbc_b_ins", "b"), ("b frozen @8k", "gcbc_b_ins", "frozen"), ("no-b @8k", "gcbc_nob_ins", "nob8k"),
         ("no-b @10k", "gcbc_nob_ins", "nob10k")]


def load(run, tag):
    R = {}
    for f in glob.glob(str(G / run / f"rollout_regrip_{tag}_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["seed"]] = r
    return R


out = ["# Re-grip after a tilted lift (100 test bars, first 1000 steps)", "",
       "towards = next grip >= 1 cm towards the heavy end; same = within 1 cm; wrong = >= 1 cm away from it. "
       "|grip - CoM| = distance of the grip point from the true CoM (cm).", "",
       "| policy | sign check | after the FIRST tilted lift: towards / same / wrong (n) | should-not % | "
       "after ANY tilted lift: towards / same / wrong (n) | should-not % | \\|grip-CoM\\| tilted lift -> next |",
       "|---|---|---|---|---|---|---|"]
for name, run, tag in CONDS:
    R = load(run, tag)
    if not R:
        continue
    # sign check: tilt > 0 should go with grip right of the CoM (s - c > 0)
    sc = [(np.sign(l["tilt_signed_deg"]) == np.sign(l["grip_s_cm"] - r["com_offset_cm"]))
          for r in R.values() for l in r["lift_log"] if l["max_tilt_deg"] > 10 and l.get("grip_s_cm") is not None]
    first, anyp, err = [], [], []
    for r in R.values():
        L = [l for l in r["lift_log"] if l["t"] < 1000 and l.get("grip_s_cm") is not None]
        firstdone = False
        for i in range(len(L) - 1):
            if L[i]["max_tilt_deg"] <= 10:
                continue
            d = -np.sign(L[i]["tilt_signed_deg"]); sh = d * (L[i + 1]["grip_s_cm"] - L[i]["grip_s_cm"])
            cat = "towards" if sh >= 1 else ("wrong" if sh <= -1 else "same")
            anyp.append(cat)
            err.append((abs(L[i]["grip_s_cm"] - r["com_offset_cm"]), abs(L[i + 1]["grip_s_cm"] - r["com_offset_cm"])))
            if not firstdone:
                first.append(cat); firstdone = True

    def fmt(x):
        n = len(x); c = {k: sum(v == k for v in x) for k in ("towards", "same", "wrong")}
        return f"{c['towards']} / {c['same']} / {c['wrong']} ({n})", f"{100 * (c['same'] + c['wrong']) / max(n, 1):.0f}%"
    f1, f2 = fmt(first), fmt(anyp)
    e = np.array(err) if err else np.zeros((1, 2))
    out.append(f"| {name} | {100 * np.mean(sc):.0f}% | {f1[0]} | {f1[1]} | {f2[0]} | {f2[1]} | "
               f"{e[:, 0].mean():.1f} -> {e[:, 1].mean():.1f} |")
txt = "\n".join(out); print(txt); (G / "regrip_report.md").write_text(txt + "\n")
