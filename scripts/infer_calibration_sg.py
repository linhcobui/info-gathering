"""Inference / uncertainty axis of the shell game (docs/SHELLGAME_DATA.md 7) scored against the ideal-observer belief.

infer_a: start lift of one EMPTY cup, n = 0..3 swaps; ideal P(ball) = 0 at the tracked empty cup (elim_slot), 1/2 at
each other cup. infer_b: + one real end lift; inferred case (lift empty) -> 1 at the remaining cup, 0 at elim_slot;
seen case (ball shown) -> 0 at both remaining cups. p_hat = share of the K = 16 rollouts showing the ball under that cup.
Per run: mean p_hat by ideal value, Brier = mean (p_hat - ideal)^2 over questions, and for A the share of episodes that
commit (one candidate cup >= 13/16 and the other <= 3/16; ideal = never).
Usage: pixi run python scripts/infer_calibration_sg.py RUN[:SUFFIX] ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
print("| run | A: p at empty cup (ideal 0) | A: p at the 2 candidates (ideal 0.5) | A: committed eps (ideal 0) | A Brier | "
      "B inferred: p at the ball cup (ideal 1) | B: p elsewhere (ideal 0) | B Brier |")
print("|---|---|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    run, _, sfx = spec.partition(":")
    d = ROOT / "logdir/sd3fm" / run / "eval_shellgame"
    A = pd.read_csv(d / f"infer_a_k16{sfx}/per_question.csv")
    ideal = np.where(A.slot == A.elim_slot, 0.0, 0.5)
    cand = A[A.slot != A.elim_slot]
    com = cand.groupby("ep").p_hat.agg(lambda x: (x.max() >= 13 / 16) and (x.min() <= 3 / 16)).mean()
    row = [run, f"{A.p_hat[ideal == 0].mean():.2f}", f"{cand.p_hat.mean():.2f} (sd {cand.p_hat.std():.2f})",
           f"{com:.2f}", f"{((A.p_hat - ideal) ** 2).mean():.3f}"]
    fb = d / f"infer_b_k16{sfx}/per_question.csv"
    if fb.exists():
        B = pd.read_csv(fb)
        ib = B.ball_here.astype(float)
        row += [f"{B.p_hat[ib == 1].mean():.2f}", f"{B.p_hat[ib == 0].mean():.2f}", f"{((B.p_hat - ib) ** 2).mean():.3f}"]
    else:
        row += ["–"] * 3
    print("| " + " | ".join(row) + " |")
