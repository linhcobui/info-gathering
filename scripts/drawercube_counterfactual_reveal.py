"""Counterfactual reveals for one drawercube v3 episode: same robot, same actions, different drawer contents.

    pixi run python scripts/drawercube_counterfactual_reveal.py --episode 4504 --from-frame 509 --to-frame 562

Replays the episode exactly from its seed. From frame --from-frame on (the drawer is still closed there), the cubes inside
the drawer are recoloured or made invisible; physics is untouched (an invisible cube still sits in its slot), so every
counterfactual has the same arm and drawer motion and differs only in what the drawer shows. Frames are rendered at the
store's render resolution and box-averaged to 64 px exactly like the store, then encoded with the SD3-VAE (same
convention as the cache). The 'true' counterfactual must reproduce the store's frames.
Writes <out>/ep<E>_counterfactuals.npz: names, rgb (C, T, 64, 64, 3), latents (C, T, 16, 8, 8), frames = episode-local
indices of the T frames (--from-frame - 8 .. --to-frame).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

PALETTE = ["red", "yellow", "purple", "green"]


class Stop(Exception):
    pass


def render(job):
    """job = (name, seed, plan_seed, slot_colours {cube index: colour name or None}, first, last, R, tmp)."""
    from drawercube import play
    name, seed, plan_seed, recolour, first, last, R, tmp = job
    from drawercube.env import CUBE_PALETTE_V3
    e = play.Episode(seed, res=64, version="v3", plan_seed=plan_seed, hires=(R, tmp, 18))
    rob, snap = e.R, e.R.snap

    def hooked():
        t = len(rob.frames)                      # index of the frame about to be recorded
        if t == first:
            E = rob.E
            for i, c in recolour.items():
                for gid in E._cube_geom_ids_list[i]:
                    if c is None:
                        E._model.geom(gid).rgba[3] = 0
                    else:
                        E._cube_colors[i, :3] = CUBE_PALETTE_V3[PALETTE.index(c)][:3]
                        E._cube_success_colors[i, :3] = E._cube_colors[i, :3]
                        E._model.geom(gid).rgba[:3] = E._cube_colors[i, :3]
        if t > last:
            raise Stop
        snap()
    rob.snap = hooked
    try:
        e.run()
    except Stop:
        pass
    rob.close_video()
    os.remove(tmp)
    return name, np.stack(rob.frames[first - 8:last + 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--episode", type=int, default=4504)
    p.add_argument("--from-frame", type=int, default=509)
    p.add_argument("--to-frame", type=int, default=562)
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination")
    p.add_argument("--tmp", default="/tmp/claude-1012/cf")
    a = p.parse_args()
    import zarr
    g = zarr.open_group(a.store, mode="r")
    L = [json.loads(l) for l in open(Path(a.store) / "episodes.jsonl")]
    d = L[a.episode]
    inside = sorted(d["plan"]["drawer"], key=lambda i: d["slots"][str(i)])   # cube indices by slot
    true = [d["colors"][i] for i in inside]
    print(f"ep {a.episode}: drawer slots hold {true} (cubes {inside}); outside: "
          f"{[d['colors'][i] for i in range(d['n']) if i not in inside]}", flush=True)
    # candidate contents, one entry per drawer cube (in slot order); None = invisible (slot looks empty)
    cands = {"true": true, "swapped": true[::-1], "empty": [None] * len(true)}
    for i in range(len(true)):
        only = [None] * len(true); only[i] = true[i]; cands[f"only_{true[i]}"] = only
    for combo in (["red", "purple"], ["red", "red"], ["purple", "purple"], ["red", "yellow"], ["yellow", "yellow"],
                  ["green", "green"]):
        if len(true) == 2 and combo != true and combo != true[::-1]:
            cands["+".join(combo)] = combo
    Path(a.tmp).mkdir(parents=True, exist_ok=True)
    R = int(g.attrs["render_resolution"])
    jobs = [(n, d["seed"], d["seed"] - d["attempt"], dict(zip(inside, c)), a.from_frame, a.to_frame, R,
             f"{a.tmp}/{n}.mp4") for n, c in cands.items()]
    with Pool(min(len(jobs), 12)) as pool:
        out = dict(pool.map(render, jobs))
    names = list(cands)
    rgb = np.stack([out[n] for n in names])
    ends = g["episode_ends"][:]; s0 = 0 if a.episode == 0 else int(ends[a.episode - 1])
    frames = np.arange(a.from_frame - 8, a.to_frame + 1)
    store = g["rgb"][s0 + frames[0]:s0 + frames[-1] + 1]
    err = np.abs(rgb[0].astype(int) - store.astype(int)).max()
    print(f"'true' counterfactual vs store rgb: max abs diff {err} levels", flush=True)
    import torch
    from world_model.encoders.sd3_vae import encode_frames, load_vae
    cache = zarr.open_group("data/cache/drawercube_v3_train_sd3_64px.zarr", mode="r")
    vae = load_vae(cache.attrs["vae"], "cuda:0", cache.attrs.get("vae_revision"))
    lat = np.stack([encode_frames(vae, r).cpu().numpy() for r in rgb])
    cerr = np.abs(lat[0] - cache["latents"][s0 + frames[0]:s0 + frames[-1] + 1].astype(np.float32)).max()
    print(f"'true' latents vs cache: max abs diff {cerr:.4f}", flush=True)
    for n, r in zip(names, rgb):
        print(f"  {n:16s} differs from true in {(np.abs(r.astype(int) - rgb[0].astype(int)).max(-1) > 8).sum()} pixels "
              f"(>8 levels) over {len(frames)} frames", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / f"ep{a.episode}_counterfactuals.npz", names=np.array(names), rgb=rgb,
                        latents=lat.astype(np.float32), frames=frames, cands=json.dumps(cands))
    import imageio
    up = lambda im: np.kron(im, np.ones((3, 3, 1), np.uint8))
    imageio.imwrite(Path(a.out) / f"ep{a.episode}_counterfactuals.png", np.concatenate([up(r[-1]) for r in rgb], 1))


if __name__ == "__main__":
    main()
