"""Inference rollouts of P_{z->future+reward+min I(H;Z)} (sg04s_sd3fm_pbinfomog_s0) on the shell game (2026-11-24):
8 imagined draws for EVERY cup, before and after the evidence, in the experiment-writeup style.

Episode (content only, never chosen on scores): the first 3-swap episode of the inference store, A 78, and its
"inferred" B episode 157 (docs/SHELLGAME_DATA.md section 7).
  before (A 78): the start lift shows the LEFT cup empty, the ball is never shown, 3 swaps; ideal belief 0 / 1/2 / 1/2.
  after  (B 157): the same episode plus a real end lift of the right cup, shown empty: the ball must be under the
                  remaining cup; ideal belief 0 / 1 (the 2 cups not just lifted are asked).
Each part shows the real context, then for every asked cup the real lift (top) and 8 imagined draws (bottom); the
scored frame is held with p(ball) = share of the 16 rollouts that show the ball, and the ideal belief.
Output: figures/qualitative_checks/roll_mini/roll_mini-shell-game-inference.mp4 (+ .png still), small (CRF 30).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qualitative_checks as qc  # noqa: E402

R = "sg04s_sd3fm_pbinfomog_s0"
A_EP, B_EP = 78, 157
NAMES = ["left", "centre", "right"]
qc.S = 8
Q = ROOT / "figures/qualitative_checks/roll_mini"
Q.mkdir(parents=True, exist_ok=True)
E = ROOT / "logdir/sd3fm" / R / "eval_shellgame"
for st, ep in (("infer_a", A_EP), ("infer_b", B_EP)):
    if not (E / f"{st}_k16_gallery" / "frames.npz").exists():
        subprocess.run(["pixi", "run", "python", "scripts/eval_shellgame_sd3.py", "--run", f"logdir/sd3fm/{R}", "--store", st,
                        "--max-swaps", "3", "--device", "cuda:0", "--episodes", str(ep)], cwd=ROOT, check=True)
g = zarr.open_group(ROOT / "data/shellgame_infer.zarr", mode="r")
rgb64 = zarr.open_group(ROOT / "data/cache/shellgame_infer_64px.zarr", mode="r")["rgb"]
starts = np.r_[0, g["episode_ends"][:-1]]
small = lambda fr: np.stack([np.asarray(Image.fromarray(f).resize((64, 64), Image.BOX)) for f in fr])
model = ("P_z->future+reward\n+ min I(H;Z)", "P_future")
grid = qc.Grid([model])
frames, stills = [], []
n = int(g["a/n_swaps"][A_EP]); elim = int(g["a/elim_slot"][A_EP])
parts = [
    ("BEFORE", "infer_a", A_EP, int(g["a/episode"][A_EP]), int(g["a/context_len"][A_EP]), g["a/branches/rgb"][A_EP],
     [int(s) for s in g["a/branches/slot"][A_EP]], {s: (0.0 if s == elim else 0.5) for s in range(3)},
     f"start lift showed the {NAMES[int(g['a/elim_start_slot'][A_EP])]} cup empty, ball never shown, {n} swaps"),
    ("AFTER", "infer_b", B_EP, B_EP, int(g["context_len"][B_EP]), g["branches/rgb"][B_EP],
     [int(s) for s in g["branches/slot"][B_EP]], None,
     f"+ a real end lift of the {NAMES[int(g['end_slot'][B_EP])]} cup, shown empty"),
]
t0 = 0
for tag, st, ep, root, L, br_rgb, slots, ideal, what in parts:
    dump = np.load(E / f"{st}_k16_gallery" / "frames.npz")
    pq = pd.read_csv(E / f"{st}_k16_gallery" / "per_question.csv")
    here = dict(zip(pq.slot, pq.ball_here))
    if ideal is None:
        ideal = {s: float(here[s]) for s in slots}
    real = rgb64[int(starts[root]):int(starts[root]) + L]
    for t in range(t0, L):                                                # A's context, then B's extra end lift
        cells = [[real[t] if t > L - 1 - qc.CTX else qc.dim(real[t])] * qc.S]
        frames.append(grid.draw(f"{tag}: {what}   frame {t} (real)", real[t], cells))
    t0 = L
    for b, s in enumerate(slots):
        br = small(br_rgb[b])
        p = float(pq[pq.slot == s].p_hat.iloc[0])
        truth = "ball here" if here[s] else "empty"
        for j in range(12):
            cells = [[dump["frames"][0, b, k, j] for k in range(qc.S)]]
            frames.append(grid.draw(f"{tag}: imagine lifting the {NAMES[s]} cup   branch frame {j}", br[j], cells))
        note = [f"p(ball) {p:.2f} of 16\nideal {ideal[s]:.2f}"]
        still = grid.draw(f"{tag} ({what}): {NAMES[s]} cup lifted; draws 1-8", br[6],
                          [[dump["frames"][0, b, k, 6] for k in range(qc.S)]], note, f"real: {truth}")
        frames += [still] * 15
        stills.append(still)
src = Q / "tmp_inference.mp4"
qc.write(src, frames, frames[-1], hold=20, fps=10)
out = Q / "roll_mini-shell-game-inference.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-crf", "30", "-preset", "slow",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
src.unlink()
Image.fromarray(np.concatenate(stills, 0)).save(Q / "roll_mini-shell-game-inference.png")
print(out, f"{out.stat().st_size / 1e6:.2f} MB")
