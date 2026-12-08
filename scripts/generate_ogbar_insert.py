"""OGBar v5 insert demos (user 2026-12-04): the bar starts on the floor right in front of the slot, side-on to the camera,
and a PRIVILEGED scripted policy grips it at the true CoM, lifts it a little and slides it into the slot.

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 OGBAR_VER=v5 pixi run python scripts/generate_ogbar_insert.py --n 1000
    pixi run python scripts/cache_sd3_latents.py --zarr data/ogbar_v5_insert.zarr --device cuda:0

Two plans, alternating by episode index:
  even  ['pair']           grip at the true CoM (level lift), slide in
  odd   ['probe', 'pair']  one probe at a random point (+-12 cm: tilts unless near the CoM), put down, then as above
(com_rule legacy with < 2 probes = the privileged true CoM; src/ogbar/play.py). Start pose: x = slot x +- 2 cm,
y = 5 mm past the nearest allowed floor line in front of the slot + U(0, 2 cm), yaw 0 or pi (by index) +- 3 deg.
Episodes are cut 40 frames (2 s) after the first seated frame (the scripted slide-out after it is dropped); episodes
that never seat are kept, flagged seated = false in episodes.jsonl.
Store (64 px rgb = 8x8 box mean of a 512 px render, as v5): rgb, action, proprio, success, pad_contact_l/r,
bar_floor_contact, bar_tilt, segment_type, com_offset, episode_ends; episodes.jsonl (seed, plan, c, seated, t_seat).
"""
import argparse
import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
import zarr
from numcodecs import Blosc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KEYS = ("rgb", "action", "proprio", "success", "pad_contact_l", "pad_contact_r", "bar_floor_contact", "bar_tilt",
        "segment_type", "com_offset")
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=1000)
p.add_argument("--out", default="data/ogbar_v5_insert.zarr")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--workers", type=int, default=20)
p.add_argument("--max-steps", type=int, default=900)
a = p.parse_args()


def job(i):
    from ogbar.generate import Rejected, episode_seed, run_play_episode
    cfg = yaml.safe_load(open(ROOT / "configs/data/ogbar_v5.yaml"))
    cfg = copy.deepcopy(cfg); cfg["play"]["com_rule"] = "legacy"
    plan = ["pair"] if i % 2 == 0 else ["probe", "pair"]
    for retry in range(20):
        seed = episode_seed(a.seed, i, retry)
        r = np.random.default_rng([seed, 9])
        y0 = -0.20 + 0.12 + 0.01 + 0.02 + 0.005                    # slot y + clear_half_width + margin + radius + 5 mm
        pose = (0.425 + r.uniform(-0.02, 0.02), y0 + r.uniform(0, 0.02),
                (0.0 if i % 4 < 2 else np.pi) + np.deg2rad(r.uniform(-3, 3)))
        try:
            res = run_play_episode(cfg, seed, plan=plan, bar_pose=pose, max_steps=a.max_steps, pre_lifted=True)
        except Rejected:
            continue
        F = res["frames"]; succ = F["success"].astype(bool)
        on = np.where(succ)[0]
        T = len(succ) if not len(on) else min(len(succ), int(on[0]) + 40)
        out = {k: F[k][:T] for k in KEYS}
        meta = dict(ep=i, seed=int(seed), plan=plan, c_cm=round(float(F["com_offset"][0]) * 100, 2),
                    seated=bool(len(on)), t_seat=int(on[0]) if len(on) else None, length=T, pose=[float(x) for x in pose])
        return out, meta
    return None, dict(ep=i, failed=True)


if __name__ == "__main__":
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    g = zarr.open_group(str(ROOT / a.out), mode="w")
    arrs, ends, n = {}, [], 0
    jl = open(ROOT / a.out.replace(".zarr", "_episodes.jsonl"), "w")
    with Pool(a.workers) as pool:
        for out, meta in pool.imap(job, range(a.n)):
            if out is None:
                print("FAILED", meta, flush=True); continue
            for k, v in out.items():
                if k not in arrs:
                    arrs[k] = g.zeros(k, shape=(0, *v.shape[1:]), chunks=(1024, *v.shape[1:]), dtype=v.dtype, compressor=comp)
                arrs[k].append(v)
            n += len(out["action"]); ends.append(n)
            meta["episode_index"] = len(ends) - 1; jl.write(json.dumps(meta) + "\n"); jl.flush()
            if len(ends) % 50 == 0:
                print(f"{len(ends)} eps, {n} frames", flush=True)
    g.array("episode_ends", np.array(ends, np.int64), overwrite=True)
    g.attrs.update(source="scripts/generate_ogbar_insert.py", config="configs/data/ogbar_v5.yaml (com_rule legacy)",
                   n_episodes=len(ends), complete=True)
    print(f"done: {len(ends)} episodes, {n} frames", flush=True)
