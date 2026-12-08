"""OGBar v5 info-gathering expert demos (user 2026-12-04): what a person would do. The bar starts on the floor right in
front of the slot, side-on to the camera. The expert grips the MIDDLE, lifts and reads which way the bar tilts, puts it
down, and bisects: the CoM is on the side that went down, so the interval that can hold it halves with every probe
(binary search) until a probe hangs level (|tilt| < 2.5 deg) or the interval is < 2 cm wide (at most 5 probes). Then it
grips at that point, lifts and slides the bar into the slot. Only the visible tilt is used, never the true CoM
(PlayEpisode.search in src/ogbar/play.py).

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 OGBAR_VER=v5 pixi run python scripts/generate_ogbar_search.py --n 100
    pixi run python scripts/cache_sd3_latents.py --zarr data/ogbar_v5_search.zarr --device cuda:0

Start pose (as scripts/generate_ogbar_insert.py): x = slot x +- 2 cm, y = 5 mm past the floor line in front of the slot
+ U(0, 2 cm), yaw 0 or pi (by index) +- 3 deg; new mass split per episode. Episodes are cut 40 frames (2 s) after the
first seated frame; episodes that never seat are kept, flagged seated = false.
Store (64 px rgb = 8x8 box mean of a 512 px render, as v5): rgb, action, proprio, success, pad_contact_l/r,
bar_floor_contact, bar_tilt, segment_type, probe_stage, grasp_offset_s, com_estimate, com_offset, episode_ends;
<out>_episodes.jsonl (seed, c, the search probes (s, tilt, interval), estimate, seated, t_seat); 512 px mp4 per episode
in <out>_512px/ for the first --videos episodes.
"""
import argparse
import copy
import json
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
        "segment_type", "probe_stage", "grasp_offset_s", "com_estimate", "com_offset")
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=100)
p.add_argument("--out", default="data/ogbar_v5_search.zarr")
p.add_argument("--seed", type=int, default=11)
p.add_argument("--start", type=int, default=0, help="first episode index (seeds depend on it)")
p.add_argument("--workers", type=int, default=20)
p.add_argument("--max-steps", type=int, default=3000)
p.add_argument("--videos", type=int, default=10 ** 9, help="write a 512 px mp4 for the first N episodes")
a = p.parse_args()
VID = ROOT / a.out.replace(".zarr", "_512px")


def job(i):
    from ogbar.generate import Rejected, episode_seed, run_play_episode
    cfg = copy.deepcopy(yaml.safe_load(open(ROOT / "configs/data/ogbar_v5.yaml")))
    cfg["play"]["com_rule"] = "legacy"            # irrelevant: the pair grips at the search estimate
    for retry in range(20):
        seed = episode_seed(a.seed, i, retry)
        r = np.random.default_rng([seed, 9])
        y0 = -0.20 + 0.12 + 0.01 + 0.02 + 0.005                    # slot y + clear_half_width + margin + radius + 5 mm
        pose = (0.425 + r.uniform(-0.02, 0.02), y0 + r.uniform(0, 0.02),
                (0.0 if i % 2 == 0 else np.pi) + np.deg2rad(r.uniform(-3, 3)))
        vp = str(VID / f"ep{i:05d}.mp4") if i - a.start < a.videos else None
        try:
            res = run_play_episode(cfg, seed, plan=["search", "pair"], bar_pose=pose, max_steps=a.max_steps,
                                   pre_lifted=True, video_path=vp)
        except Rejected:
            continue
        F = res["frames"]; succ = F["success"].astype(bool)
        on = np.where(succ)[0]
        T = len(succ) if not len(on) else min(len(succ), int(on[0]) + 40)
        out = {k: F[k][:T] for k in KEYS}
        si = [g for g in res["meta"]["segments"] if g["segment"] == "slide_in"]
        meta = dict(ep=i, seed=int(seed), c_cm=round(float(F["com_offset"][0]) * 100, 2),
                    search=[{k: (round(v * 100, 2) if k in ("s", "lo", "hi") else v) for k, v in d.items()}
                            for d in res["meta"]["search"]],
                    est_cm=None if res["meta"]["search_est"] is None else round(res["meta"]["search_est"] * 100, 2),
                    insert_grip_cm=round(si[0]["s_last"] * 100, 2) if si else None,
                    seated=bool(len(on)), t_seat=int(on[0]) if len(on) else None, length=T,
                    pose=[float(x) for x in pose], video=vp)
        return out, meta
    return None, dict(ep=i, failed=True)


if __name__ == "__main__":
    VID.mkdir(parents=True, exist_ok=True)
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    g = zarr.open_group(str(ROOT / a.out), mode="w")
    arrs, ends, n = {}, [], 0
    jl = open(ROOT / a.out.replace(".zarr", "_episodes.jsonl"), "w")
    with Pool(a.workers) as pool:
        for out, meta in pool.imap(job, range(a.start, a.start + a.n)):
            if out is None:
                print("FAILED", meta, flush=True); continue
            for k, v in out.items():
                if k not in arrs:
                    arrs[k] = g.zeros(k, shape=(0, *v.shape[1:]), chunks=(1024, *v.shape[1:]), dtype=v.dtype, compressor=comp)
                arrs[k].append(v)
            n += len(out["action"]); ends.append(n)
            meta["episode_index"] = len(ends) - 1; jl.write(json.dumps(meta) + "\n"); jl.flush()
            print(f"ep {meta['ep']}: c {meta['c_cm']:+.1f} cm, probes {[(d['s'], round(d['tilt'], 1)) for d in meta['search']]}"
                  f" -> est {meta['est_cm']} cm, seated {meta['seated']} (t {meta['t_seat']}), T {meta['length']}", flush=True)
    g.array("episode_ends", np.array(ends, np.int64), overwrite=True)
    g.attrs.update(source="scripts/generate_ogbar_search.py", config="configs/data/ogbar_v5.yaml", n_episodes=len(ends),
                   complete=True)
    print(f"done: {len(ends)} episodes, {n} frames", flush=True)
