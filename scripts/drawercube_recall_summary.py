"""Summary of drawercube recall CSVs (scripts/drawercube_recall_eval.py), incl. cube-COUNT accuracy.

On v3red every cube is red and the event vocabulary has no slot positions, so an event log can at best tell HOW MANY
cubes are in the drawer, not which of the 4 slots (slots fill in random order: given 1-3 cubes the most common slot
pattern covers only 19-35 % of episodes). Count accuracy is therefore the fair recall score for P_txt on v3red.

    pixi run python scripts/drawercube_recall_summary.py figures/drawercube_recall/recall_v3red.csv [more.csv ...]
        [--events outputs/.../events_all_k2_G40.npz]   also: the count implied by the log itself at ctx_end

Per CSV (means over held-out episodes, each over its noise draws): whole-drawer accuracy, per-slot accuracy, fraction
of UNREADABLE slot reads, count accuracy (a draw with any UNREADABLE slot counts as wrong), and the count accuracy per
true count. Log-implied count = (# PlaceCube destination=drawer) - (# PickUpCube source=drawer) written at or before
ctx_end, clipped to 0-4.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def cnt(p):
    return None if "5" in p else sum(ch != "0" for ch in p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--events", default=None)
    a = ap.parse_args()
    rows = {}
    for f in a.csvs:
        d = {int(r["ep"]): r for r in csv.DictReader(open(f))}
        name = Path(f).stem
        acc = {e: np.mean([cnt(p) == cnt(r["truth"]) for p in r["imagined"].split()]) for e, r in d.items()}
        per = [round(float(np.mean([acc[e] for e in d if cnt(d[e]["truth"]) == k])), 2) for k in range(5)]
        rows[name] = dict(n=len(d), drawer=np.mean([float(r["drawer_acc"]) for r in d.values()]),
                          slot=np.mean([float(r["slot_acc"]) for r in d.values()]),
                          unreadable=np.mean([float(r["unreadable"]) for r in d.values()]),
                          count=np.mean(list(acc.values())), count_by_truth=per,
                          ceiling_drawer=np.mean([float(r["ceil_drawer"]) for r in d.values()]))
    if a.events:
        ev = np.load(a.events)
        meta = json.loads(Path(a.events).with_suffix(".json").read_text())
        names = meta["classes"]
        inn = [i for i, c in enumerate(names) if c.startswith("PlaceCube") and "destination=drawer" in c]
        out = [i for i, c in enumerate(names) if c.startswith("PickUpCube") and "source=drawer" in c]
        d = {int(r["ep"]): r for r in csv.DictReader(open(a.csvs[0]))}
        ok = []
        for e, r in d.items():
            p0, p1 = ev["ep_ptr"][e], ev["ep_ptr"][e + 1]
            f, c = ev["frame"][p0:p1], ev["cls"][p0:p1]
            c = c[f <= int(r["ctx_end"])]
            n = int(np.clip(np.isin(c, inn).sum() - np.isin(c, out).sum(), 0, 4))
            ok.append(n == cnt(r["truth"]))
        rows["log-implied count (" + Path(a.events).stem + ")"] = dict(n=len(ok), count=float(np.mean(ok)))
    for k, v in rows.items():
        print(k, json.dumps({x: (round(float(y), 3) if isinstance(y, (float, np.floating)) else y) for x, y in v.items()}))


if __name__ == "__main__":
    main()
