"""OGBar v5 = the v4 store re-rendered with the two-tone bar (user 2026-12-01; configs/data/ogbar_v5.yaml).

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 pixi run python scripts/rerender_ogbar_v5.py [--workers 24]

The two-tone halves are visual-only geoms, so the physics is unchanged and every recorded qpos replays exactly. Per v4
frame t: qpos[t] -> mj_forward -> side camera at 512 px (as the v4 generator) -> one H.264 mp4 per episode
(data/ogbar_v5_train_512px/ep<index:05d>.mp4, CRF 18) and `rgb` = exact 8x8 box mean (64 px). Every other key
(actions, qpos, labels, episode / segment / pickup tables) is copied unchanged from data/ogbar_v4_train.zarr, so the
episodes, actions and labels are identical to v4.
Check (2026-12-01): replaying v4 qpos with two_tone OFF reproduces the stored v4 rgb to 0.03 grey levels on average
(48 random frames; a few edge pixels differ by up to 19 levels: float32 qpos rounding).
Resumable: finished episodes are listed in <dst>/.done_episodes.npy; attrs["complete"] is set at the end.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC, DST, CFG = "data/ogbar_v4_train.zarr", "data/ogbar_v5_train.zarr", "configs/data/ogbar_v5.yaml"

_W = {}


def _init():
    import mujoco  # noqa: F401
    from ogbar.generate import get_env
    cfg = yaml.safe_load(open(ROOT / CFG))
    env = get_env(cfg).unwrapped
    env.reset(seed=0)
    _W.update(env=env, cfg=cfg, src=zarr.open_group(ROOT / SRC, mode="r"))


def _episode(args):
    import mujoco
    from ogbar.generate import box_mean, open_video
    ep, s, e = args
    env, cfg, src = _W["env"], _W["cfg"], _W["src"]
    qpos = src["qpos"][s:e]
    vdir = ROOT / cfg["video_dir"]
    video = open_video(vdir / f"ep{ep:05d}.mp4", cfg.get("video_crf", 18))
    out = np.empty((e - s, cfg["resolution"], cfg["resolution"], 3), np.uint8)
    for t in range(e - s):
        env._data.qpos[:] = qpos[t]
        mujoco.mj_forward(env._model, env._data)
        hi = env.get_pixel_observation()
        video.append_data(hi)
        out[t] = box_mean(hi, int(cfg["resolution"]))
    video.close()
    return ep, s, e, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--episodes", default=None, help="'a:b' subset (testing)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(ROOT / CFG))
    src = zarr.open_group(ROOT / SRC, mode="r")
    (ROOT / cfg["video_dir"]).mkdir(parents=True, exist_ok=True)
    dpath = ROOT / DST
    if not dpath.exists():
        dst = zarr.open_group(dpath, mode="w")
        for k in src.keys():
            if k != "rgb":
                zarr.copy(src[k], dst, name=k)
                print("copied", k, flush=True)
        r = src["rgb"]
        dst.create_dataset("rgb", shape=r.shape, chunks=r.chunks, dtype=r.dtype, compressor=r.compressor)
        at = dict(src.attrs)
        at.update(config=yaml.safe_load(open(ROOT / CFG)), video_dir=cfg["video_dir"], complete=False,
                  rgb_from=f"replay of {SRC} qpos with the two-tone bar (scripts/rerender_ogbar_v5.py), 512 px render, "
                           "exact 8x8 box mean", two_tone=cfg["bar"]["two_tone"], source_store=SRC)
        dst.attrs.update(at)
    dst = zarr.open_group(dpath, mode="r+")
    ends = src["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
    done_f = dpath / ".done_episodes.npy"
    done = np.load(done_f) if done_f.exists() else np.zeros(len(ends), bool)
    eps = range(*map(int, a.episodes.split(":"))) if a.episodes else range(len(ends))
    todo = [(int(i), int(starts[i]), int(ends[i])) for i in eps if not done[i]]
    print(f"{len(todo)} episodes to render ({done.sum()} done)", flush=True)
    t0, n = time.time(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init) as pool:
        for ep, s, e, out in pool.imap_unordered(_episode, todo, chunksize=1):
            dst["rgb"][s:e] = out
            done[ep] = True
            n += 1
            if n % 50 == 0 or n == len(todo):
                np.save(done_f, done)
                el = time.time() - t0
                print(f"{n}/{len(todo)} episodes, {el / 60:.1f} min, ETA {el / n * (len(todo) - n) / 60:.1f} min", flush=True)
    np.save(done_f, done)
    if done.all():
        dst.attrs["complete"] = True
        print("complete", flush=True)


if __name__ == "__main__":
    main()
