"""What does an N-degree tilt error look like? Example OGBar recall probes (training episodes) for one WM run.

    pixi run python scripts/plot_recall_examples_og.py --run ogv4_sd3fm_oracle_cview_lift_s0 [--targets 1 5 8 8 15 30]

Needs figures/ogbar_recall_examples/recall_<run>_eps.csv and frames/ from scripts/ogbar_recall_eval.py --episodes ...
--save-video. Per example (row): the last real context frame (gripper closed on the bar, before the lift), the real
frame at the end of the hold, and the 4 imagined draws at the same frame. Titles: true image tilt, and each draw's
tilt as read by the pixel tilt reader (mean over the last 10 hold frames, as scored). Row label: the scored error =
mean over the 4 draws of |read - truth| (line angles mod 180). Frames are 64 px, shown 4x (nearest).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from figure_style import MUTED, RIVAL, apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--label", default=None)
p.add_argument("--targets", type=float, nargs="+", default=[1, 5, 8, 8, 15, 30])
a = p.parse_args()
d = pd.read_csv(ROOT / f"figures/ogbar_recall_examples/recall_{a.run}_eps.csv")
fdir = ROOT / f"figures/ogbar_recall_examples/frames/recall_{a.run}_eps"
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
starts = np.r_[0, st["episode_ends"][:-1]]
picked = []
for t in a.targets:
    cand = d[~d.index.isin(picked)]
    if t >= 25:                                        # a wrong-sign example
        cand = cand[cand.sign_right < 1] if (cand.sign_right < 1).any() else cand
    picked.append((cand.abs_err - t).abs().idxmin())
rows = d.loc[picked].sort_values("abs_err")

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(len(rows), 6, figsize=(12, 2.25 * len(rows)))
for r, (_, q) in enumerate(rows.iterrows()):
    z = np.load(fdir / f"{q.ep}_{q.segment_idx}.npz")
    im = z["imagined"]                                         # (S, n, H, W, 3), frames ctx_end+1..hold_end
    s0 = int(starts[q.ep])
    ctx = st["rgb"][s0 + int(q.ctx_end)]
    real = st["rgb"][s0 + int(q.hold_end)]
    reads = [float(v) for v in q.imagined.split()]
    panels = [(ctx, "last real context frame\n(grip closed, before lift)", MUTED),
              (real, f"REAL end of hold\ntrue tilt {q.truth_deg:+.0f}°", "black")]
    panels += [(im[j, -1], f"imagined draw {j + 1}\nread {reads[j]:+.0f}°",
                RIVAL if np.sign(reads[j]) != np.sign(q.truth_deg) and abs(q.truth_deg) > 3 else MUTED)
               for j in range(im.shape[0])]
    for c, (img, title, col) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(np.repeat(np.repeat(img, 4, 0), 4, 1))
        ax.set_title(title, fontsize=7.5, color=col)
        ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(f"ep {q.ep}, probe {q.k_probe}\nscored error {q.abs_err:.1f}°", fontsize=8)
label = a.label or a.run
fig.suptitle(f"{label}: imagined vs real bar tilt at the end of a 2 s hold (training episodes; 64 px frames, 4x)",
             fontsize=9, color=MUTED)
fig.tight_layout()
out = ROOT / f"figures/ogbar_recall_examples/examples_{a.run}.png"
fig.savefig(out, dpi=130)
print(out)
