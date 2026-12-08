#!/usr/bin/env bash
# OGBar v5 (user 2026-12-01): v4 re-rendered with the two-tone bar (-x half red, +x half blue), 3060 Ti.
#   1. replay v4 qpos -> data/ogbar_v5_train.zarr (64 px rgb, every other key copied from v4) + 512 px mp4s
#   2. SD3-VAE latent cache of the 64 px frames -> data/cache/ogbar_v5_train_sd3_64px.zarr
#   3. frameskip-5 cache -> data/cache/ogbar_v5_k5_sd3_64px.zarr
#   4. lift_onset (from actions only; v5 actions == v4) copied from the v4 caches
# Every step resumes or skips when already complete.
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
say() { echo "[$(date '+%F %T')] $*"; }
complete() { pixi run python -c "import zarr,sys; g=zarr.open_group('$1',mode='r'); sys.exit(0 if g.attrs.get('complete') else 1)" 2>/dev/null; }

say "1. re-render"
for attempt in 1 2 3; do
  complete data/ogbar_v5_train.zarr && break
  pixi run python scripts/rerender_ogbar_v5.py --workers 24 2>&1 | grep -v -i "warn" || say "render exited (attempt $attempt)"
done
complete data/ogbar_v5_train.zarr || { say "FAILED: store incomplete"; exit 1; }

say "2. SD3 cache"
for attempt in 1 2 3; do
  [ -d data/cache/ogbar_v5_train_sd3_64px.zarr ] && complete data/cache/ogbar_v5_train_sd3_64px.zarr && break
  pixi run python scripts/cache_sd3_latents.py --zarr data/ogbar_v5_train.zarr --device cuda:1 2>&1 | grep -v -i "warn" | tail -3 \
    || say "cache exited (attempt $attempt)"
done
complete data/cache/ogbar_v5_train_sd3_64px.zarr || { say "FAILED: cache incomplete"; exit 1; }

say "3. k5 cache"
pixi run python scripts/build_ogbar_k5_cache.py --src data/cache/ogbar_v5_train_sd3_64px.zarr \
  --store data/ogbar_v5_train.zarr --out data/cache/ogbar_v5_k5_sd3_64px.zarr 2>&1 | grep -v -i "warn" | tail -2

say "4. lift_onset from v4"
pixi run python - <<'EOF' 2>&1 | grep -v -i warn
import numpy as np, zarr
for a, b in [("data/cache/ogbar_v4_train_sd3_64px.zarr", "data/cache/ogbar_v5_train_sd3_64px.zarr"),
             ("data/cache/ogbar_v4_k5_sd3_64px.zarr", "data/cache/ogbar_v5_k5_sd3_64px.zarr")]:
    s, d = zarr.open_group(a, mode="r"), zarr.open_group(b, mode="r+")
    assert np.array_equal(s["episode_ends"][:], d["episode_ends"][:])
    if "lift_onset" in s:
        zarr.copy(s["lift_onset"], d, name="lift_onset", if_exists="replace")
        print("lift_onset ->", b)
EOF
say "done"
