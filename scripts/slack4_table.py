"""Exact find on data/shellgame_eval_slack4.zarr by seen / unseen 4-swap order x no slack / slack (paired copies).
Usage: pixi run python scripts/slack4_table.py RUN[:SUFFIX] ..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
z = zarr.open_group(ROOT / "data/shellgame_eval_slack4.zarr", mode="r")
seen, slack = z["seen"][:].astype(bool), z["slack_total"][:] > 0
print("| run | seen, no slack (24) | seen, slack (24) | unseen, no slack (64) | unseen, slack (64) | paired: no-slack-only right / slack-only right, p |")
print("|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    run, _, sfx = spec.partition(":")
    d = pd.read_csv(ROOT / f"logdir/sd3fm/{run}/eval_shellgame/slack4_k16{sfx}/per_question.csv")
    ok = d.assign(ok=d.answer == d.ball_here).groupby("ep").ok.all().reindex(range(len(seen))).to_numpy()
    cells = [f"{ok[s & (sl == k)].mean():.2f}" for s in (seen, ~seen) for k, sl in ((False, slack), (True, slack))]
    a, b = ok[~slack], ok[slack]                     # copies are adjacent: no-slack then slack for each pair
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    print(f"| {run} | " + " | ".join(cells) + f" | {n10} / {n01}, p = {p:.2g} |")
