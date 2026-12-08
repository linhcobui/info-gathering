"""Preview the two-tone OGBar bar (user 2026-11-30) by replaying recorded v4 joint positions.

    MUJOCO_GL=egl pixi run python scripts/preview_two_tone_og.py [--colors "0.96,0.26,0.33" "0.98,0.80,0.15"]

For a few frames of data/ogbar_v4_train.zarr (episode, frame): set qpos, mj_forward, render the side camera at 512 px
exactly as the store does (configs/data/ogbar_v4.yaml + bar.two_tone), box-mean to 64 px. Shows the stored v4 64 px
frame, the two-tone 64 px frame (the model's input size) and the two-tone 512 px frame. Physics is untouched (the
halves are visual-only), so the bar pose is identical. Writes figures/ogbar_two_tone/preview.png.
"""
import argparse
import copy
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from figure_style import MUTED, apply  # noqa: E402
from ogbar.generate import box_mean, get_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--colors", nargs=2, default=["0.96,0.26,0.33", "0.98,0.80,0.15"],
               help="RGB of the -x half and the +x half")
p.add_argument("--frames", nargs="+", default=["244:658", "491:907", "491:149", "90:400", "11:300", "397:700"],
               help="episode:frame pairs (episode-local frame)")
a = p.parse_args()

cfg = yaml.safe_load(open(ROOT / "configs/data/ogbar_v4.yaml"))
cfg2 = copy.deepcopy(cfg)
cfg2["bar"]["two_tone"] = [[*map(float, c.split(",")), 1.0] for c in a.colors]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
starts = np.r_[0, st["episode_ends"][:-1]]
env = get_env(cfg2).unwrapped
env.reset(seed=0)
shots = []
for spec in a.frames:
    ep, t = map(int, spec.split(":"))
    i = int(starts[ep]) + t
    env._data.qpos[:] = st["qpos"][i]
    mujoco.mj_forward(env._model, env._data)
    hi = env.get_pixel_observation()
    shots.append((ep, t, st["rgb"][i], box_mean(hi, int(cfg["resolution"])), hi,
                  np.degrees(float(st["bar_tilt"][i])), 100 * float(st["com_offset"][i])))

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(len(shots), 3, figsize=(9, 3.1 * len(shots)))
for r, (ep, t, old, new64, new512, tilt, c) in enumerate(shots):
    for j, (img, title) in enumerate([(np.repeat(np.repeat(old, 8, 0), 8, 1), "v4 as stored (64 px, shown 8x)"),
                                      (np.repeat(np.repeat(new64, 8, 0), 8, 1), "two-tone, 64 px (model input, 8x)"),
                                      (new512, "two-tone, 512 px render")]):
        ax = axes[r, j]
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=8, color=MUTED)
    axes[r, 0].set_ylabel(f"ep {ep}, frame {t}\nbar tilt {tilt:+.0f}°, c {c:+.1f} cm", fontsize=8)
fig.suptitle("Two-tone bar: −x half / +x half coloured differently (visual only; physics and trajectories unchanged)",
             fontsize=9, color=MUTED)
fig.tight_layout()
out = ROOT / "figures/ogbar_two_tone"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "preview.png", dpi=110)
print(out / "preview.png")
