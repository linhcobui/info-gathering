"""Eval v2 exact find by swap count (0-10) for SD3-FM world models, seen vs unseen swap orders (docs/CARRIED_B.md).
Reads <run>/eval_shellgame/v2_n0-10_k16/per_question.csv; exact find = all 3 cups right (ball iff >= 8 of 16 rollouts),
per episode. Seen = the swap sequence appears in train04s; 5-10 swaps are all unseen (training has 0-4).
Usage: pixi run python scripts/depth_table_sg.py RUN [RUN ...]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_exp1_generalisation as P  # noqa: E402

ss = P.sg_seen_sequences()
rows = {}
for run in sys.argv[1:]:
    e = P.sg_episodes(pd.read_csv(ROOT / f"logdir/sd3fm/{run}/eval_shellgame/v2_n0-10_k16/per_question.csv"))
    seen = np.array([ss.get(u, False) for u in e.unit])
    r = {"0-4 seen": (e.y[seen & (e.n_swaps <= 4)].mean(), int((seen & (e.n_swaps <= 4)).sum())),
         "4 unseen": (e.y[~seen & (e.n_swaps == 4)].mean(), int((~seen & (e.n_swaps == 4)).sum()))}
    for n in range(5, 11):
        k = e.n_swaps == n
        r[f"{n}"] = (e.y[k].mean(), int(k.sum()))
    k = e.n_swaps >= 5
    r["5-10 all"] = (e.y[k].mean(), int(k.sum()))
    rows[run] = r
cols = list(next(iter(rows.values())).keys())
print("| run | " + " | ".join(f"{c} (n={next(iter(rows.values()))[c][1]})" for c in cols) + " |")
print("|---|" + "---|" * len(cols))
for run, r in rows.items():
    print(f"| {run} | " + " | ".join(f"{r[c][0]:.2f}" for c in cols) + " |")
