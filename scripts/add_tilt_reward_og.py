"""Per-frame tilt-cost + insertion reward for the OGBar v4 k5 latent cache, written as `reward_tilt` (N,) float32.

    r_j = BONUS * success(raw frame 5j)  -  min(|bar_tilt(raw frame 5j)|, CLIP) / SCALE        (user, 2026-11-28)

bar_tilt = angle of the bar's long axis above the horizontal (world frame, 0 = level at any yaw; from the simulator,
the same quantity a human annotator would mark from the frame: "how far is the bar from level"). success = the bar is
seated in the slot (BarEnv._compute_success, the cache's existing `reward`). Defaults: BONUS 5, SCALE 30 deg, CLIP
60 deg, so a level bar costs 0, a 30 deg tilt costs -1, anything steeper than 60 deg costs -2, and a seated bar earns
+5 (it is level there, so no cost). Frame alignment as the cache's `reward`: step j = raw frame 5j (`raw_index`).

  pixi run python scripts/add_tilt_reward_og.py [--bonus 5] [--scale 30] [--clip 60] [--overwrite]
"""
import argparse
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--store", default="data/ogbar_v4_train.zarr")
p.add_argument("--cache", default="data/cache/ogbar_v4_k5_sd3_64px.zarr")
p.add_argument("--key", default="reward_tilt")
p.add_argument("--bonus", type=float, default=5.0)
p.add_argument("--scale", type=float, default=30.0)
p.add_argument("--clip", type=float, default=60.0)
p.add_argument("--overwrite", action="store_true")
a = p.parse_args()

st = zarr.open_group(ROOT / a.store, mode="r")
g = zarr.open_group(ROOT / a.cache, mode="r+")
if a.key in g and not a.overwrite:
    raise SystemExit(f"{a.key} already in {a.cache} (--overwrite)")
RI = g["raw_index"][:]
tilt = np.degrees(np.abs(st["bar_tilt"].get_orthogonal_selection((RI,)).astype(np.float64)))
succ = st["success"].get_orthogonal_selection((RI,)).astype(bool)
if not np.array_equal(succ.astype(np.uint8), g["reward"][:]):
    raise SystemExit("store success at raw_index != the cache's `reward`: alignment mismatch")
r = (a.bonus * succ - np.minimum(tilt, a.clip) / a.scale).astype(np.float32)
grasped = st["grasped"].get_orthogonal_selection((RI,)).astype(bool)
print(f"{len(r)} frames: seated {succ.mean():.2%} (r = {a.bonus:+g}); tilt cost: all frames mean {r[~succ].mean():.3f}, "
      f"grasped frames mean {r[grasped & ~succ].mean():.3f}, median |tilt| grasped {np.median(tilt[grasped]):.1f} deg; "
      f"r range [{r.min():.2f}, {r.max():.2f}], mean {r.mean():.3f}, sd {r.std():.3f}")
g.create_dataset(a.key, data=r, chunks=(1 << 20,), overwrite=a.overwrite)
g[a.key].attrs.update(dict(formula=f"{a.bonus} * success(raw 5j) - min(|bar_tilt| deg, {a.clip}) / {a.scale}",
                           bonus=a.bonus, scale_deg=a.scale, clip_deg=a.clip, source=a.store,
                           note="user 2026-11-28: tilt cost + bumped insertion reward, one scalar"))
print(f"wrote {a.cache}/{a.key}")
