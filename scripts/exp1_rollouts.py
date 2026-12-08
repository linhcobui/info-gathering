"""Experiment 1 rollouts: 8 imagined rollouts each for P_ctx and P_ctx=h_t, one video per env.

    bash scripts/exp1_rollouts.sh                  # imagined frames (recall evals with --save-video / shell gallery)
    pixi run python scripts/exp1_rollouts.py       # -> figures/qualitative_checks/exp1/<env>/...mp4 (+ _still.png)

cube-drawer      held-out episode 4502: the drawer reopening up to first_open, slot reader's read per draw
unknown-com-bar  held-out episode 4501, its second probe (the first probe's tilt was already seen): lift + hold
shell-game       eval v2 episodes 231 / 295 / 359 (6 / 7 / 8 swaps) in one video: context up to the last swap, then
                 only the cup that holds the ball is lifted; 8 of the 16 rollouts shown
Grid: real row on top, one row per model, one column per draw.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qualitative_checks as qc  # noqa: E402

qc.S = 8
qc.Q = ROOT / "figures/qualitative_checks/exp1"
qc.MODELS = [
    ("P_ctx", "P_ctx", "dcv3red_sd3fm_h8f16_s0", ("sg04s_sd3fm_h8f16_s0", "_ema_060k"), "ogv4_sd3fm_h8f16_s0"),
    ("P_ctx=h_t", "P_inf", "dcv3red_sd3fm_full_c32_s0", ("sg3_sd3fm_full_s0", ""), "ogv4_sd3fm_full_c32_s0"),
]


def shell_game(gallery="v2_n0-8_k16", episodes=None, name="shellgame_6_7_8_swaps"):
    D = qc.Q / "shell-game"
    D.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
    rgb64 = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_64px.zarr", mode="r")["rgb"]
    starts = np.r_[0, g["episode_ends"][:-1]]
    ms, dumps, pq = [], [], []
    for lab, key, _, (run, suf), _ in qc.MODELS:
        gd = ROOT / "logdir/sd3fm" / run / "eval_shellgame" / f"{gallery}{suf}_gallery"
        ms.append((lab, key))
        dumps.append(np.load(gd / "frames.npz"))
        pq.append(pd.read_csv(gd / "per_question.csv"))
    grid = qc.Grid(ms)
    NAMES = ["left", "centre", "right"]
    frames = []
    for i, e in enumerate(dumps[0]["episodes"]):
        e = int(e)
        if episodes is not None and e not in episodes:
            continue
        L, n = int(g["context_len"][e]), int(g["n_swaps"][e])
        real = rgb64[int(starts[e]):int(starts[e]) + L]
        b = int(np.argmax(g["branches/ball_here"][e]))                     # the cup holding the ball
        br = np.stack([np.asarray(Image.fromarray(f).resize((64, 64), Image.BOX)) for f in g["branches/rgb"][e][b]])
        for t in range(L):
            ph = "context (real): reveal + swaps" if t > L - 1 - qc.CTX else "real past"
            cells = [[real[t] if t > L - 1 - qc.CTX else qc.dim(real[t])] * qc.S for _ in ms]
            frames.append(grid.draw(f"shell game, episode {e} ({n} swaps)   frame {t}   {ph}", real[t], cells))
        for j in range(12):
            cells = [[dmp["frames"][i, b, s, j] for s in range(qc.S)] for dmp in dumps]
            frames.append(grid.draw(f"episode {e} ({n} swaps): imagine lifting the {NAMES[b]} cup (holds the ball)"
                                    f"   branch frame {j}", br[j], cells))
        js = 6
        cells = [[dmp["frames"][i, b, s, js] for s in range(qc.S)] for dmp in dumps]
        notes = []
        for q in pq:
            r = q[(q.ep == e) & (q.slot == b)].iloc[0]
            notes.append(f"p(ball) {r.p_hat:.2f} (of 16)")
        still = grid.draw(f"episode {e} ({n} swaps): {NAMES[b]} cup lifted, holds the ball; draws 1-8", br[js], cells,
                          notes, "ball here")
        Image.fromarray(still).save(D / f"ep{e}_{n}swaps_still.png")
        frames += [still] * 20
    qc.write(D / f"{name}.mp4", frames, frames[-1], hold=20, fps=10)


def main():
    qc.cube_drawer(skip=3)
    qc.com_bar(skip=3)
    shell_game()
    shell_game("v2_n0-4_k16", [103], "shellgame_4_swaps")   # eval v2 episode 103: 4 swaps, unseen sequence for both


if __name__ == "__main__":
    main()
