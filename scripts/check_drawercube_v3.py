"""Check a drawercube v3 store and its 512 px videos (configs/drawercube/train_v3.yaml).

    pixi run python scripts/check_drawercube_v3.py data/drawercube_v3_train.zarr --sample 60 --replay 3

Checks, failing with exit code 1 if any problem is found:
  * store complete, episode indices in order, one mp4 per episode, every array frame-aligned with episode_ends;
  * per episode: n_cubes / n_loaded / colors agree with episodes.jsonl; the drawer content at `closed` holds exactly the
    planned colours and is unchanged at `first_open`; nothing is left in the drawer at the end;
  * for --sample random episodes (plus the first and last): the mp4 has one frame per store frame, and the 8x8 box
    mean of each decoded 512 px frame matches the stored 64 px rgb up to H.264 loss (mean abs error <= 2 levels);
  * for --replay episodes: re-simulating from the stored seed reproduces proprio exactly and rgb within 2 levels.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import zarr  # noqa: E402


def box_down(v, size=64):
    k = v.shape[1] // size
    return (v.reshape(len(v), size, k, size, k, 3).astype(np.uint32).sum((2, 4)) + k * k // 2) // (k * k)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store")
    p.add_argument("--sample", type=int, default=60, help="episodes whose video is decoded and compared")
    p.add_argument("--replay", type=int, default=2, help="episodes re-simulated from their seed")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    st = Path(args.store)
    g = zarr.open_group(str(st), mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    L = [json.loads(l) for l in open(st / "episodes.jsonl")]
    problems = []
    E, N = len(ends), int(ends[-1])
    if len(L) != E:
        problems.append(f"episodes.jsonl has {len(L)} lines, store has {E} episodes")
    if not g.attrs.get("complete", False):
        problems.append("attrs['complete'] is not true")
    for k in ("rgb", "action", "proprio", "cube_pos", "drawer_slide", "content", "phase"):
        if g[k].shape[0] != N:
            problems.append(f"{k} has {g[k].shape[0]} frames, expected {N}")
    for k in ("episode_seeds", "n_cubes", "colors", "hidden_steps", "n_outside", "n_loaded"):
        if g[k].shape[0] != E:
            problems.append(f"{k} has {g[k].shape[0]} entries, expected {E}")
    content = g["content"][:, 0]
    colors, n_cubes, n_loaded = g["colors"][:], g["n_cubes"][:], g["n_loaded"][:]
    for i, d in enumerate(L):
        s0 = int(starts[i])
        if d["index"] != i:
            problems.append(f"line {i} has index {d['index']}")
        if not (ROOT / d["video"]).exists():
            problems.append(f"ep {i}: missing {d['video']}")
        if int(n_cubes[i]) != d["n"] or int(n_loaded[i]) != d["m"][0] or len(d["plan"]["drawer"]) != d["m"][0]:
            problems.append(f"ep {i}: counts disagree")
        m = d["marks"]
        planned = sorted(int(colors[i][c]) for c in d["plan"]["drawer"])
        at_close = content[s0 + m["closed"]]
        if sorted(int(x) for x in at_close if x >= 0) != planned:
            problems.append(f"ep {i}: content at closed {at_close.tolist()} != planned {planned}")
        if not (content[s0 + m["first_open"]] == at_close).all():
            problems.append(f"ep {i}: content changed between closed and first_open")
        if (content[int(ends[i]) - 1] >= 0).any():
            problems.append(f"ep {i}: drawer not empty at the end")
    # the drawer's colours must not be predictable from how many cubes were loaded (a shortcut around memory)
    loaded = [set(int(colors[i][c]) for c in L[i]["plan"]["drawer"]) for i in range(len(L))]
    used = sorted(set(int(c) for c in np.unique(colors) if c >= 0))
    if len(used) <= 1:
        print(f"colour/count independence check skipped: only colour(s) {used} occur "
              f"(cube_color = {g.attrs.get('cube_color')})", flush=True)
    for m in (range(1, 5) if len(used) > 1 else []):
        idx = [i for i in range(len(L)) if L[i]["m"][0] == m]
        if len(idx) >= 100:
            p_col = np.array([[c in loaded[i] for c in range(4)] for i in idx]).mean(0)
            if np.abs(p_col - p_col.mean()).max() > 0.15:
                problems.append(f"m={m}: P(colour in drawer) {np.round(p_col, 2).tolist()} is far from uniform")
            print(f"m={m} ({len(idx)} episodes): P(colour in drawer) {np.round(p_col, 2).tolist()}", flush=True)
    rng = np.random.default_rng(args.seed)
    sample = sorted(set([0, E - 1]) | set(rng.choice(E, size=min(args.sample, E), replace=False).tolist()))
    errs = []
    for i in sample:
        s0, e0 = int(starts[i]), int(ends[i])
        v = np.stack(imageio.mimread(str(ROOT / L[i]["video"]), memtest=False))
        if len(v) != e0 - s0:
            problems.append(f"ep {i}: video has {len(v)} frames, store {e0 - s0}")
            continue
        err = np.abs(box_down(v).astype(int) - g["rgb"][s0:e0].astype(int)).mean()
        errs.append(err)
        if err > 2.0:
            problems.append(f"ep {i}: video vs rgb mean abs error {err:.2f}")
    print(f"{E} episodes, {N:,} frames; videos checked {len(sample)}, mean abs error "
          f"{np.mean(errs) if errs else float('nan'):.3f} (max {np.max(errs) if errs else float('nan'):.3f})", flush=True)
    if args.replay:
        from drawercube import play
        for i in sample[:args.replay]:
            d = L[i]
            s0, e0 = int(starts[i]), int(ends[i])
            e = play.Episode(d["seed"], res=64, version="v3", plan_seed=d["seed"] - d["attempt"],
                             hires=(int(g.attrs["render_resolution"]), "/tmp/check_drawercube_v3_replay.mp4", 18),
                             cube_color=g.attrs.get("cube_color", g.attrs.get("config", {}).get("cube_color")))
            e.run()
            e.R.close_video()
            fr, pr = np.stack(e.R.frames), np.stack([l[2] for l in e.R.labels])
            if len(fr) != e0 - s0:
                problems.append(f"replay ep {i}: {len(fr)} frames vs {e0 - s0}")
                continue
            dr = int(np.abs(fr.astype(int) - g["rgb"][s0:e0].astype(int)).max())
            dp = float(np.abs(pr - g["proprio"][s0:e0]).max())
            print(f"replay ep {i}: max rgb diff {dr}, max proprio diff {dp}", flush=True)
            if dr > 2 or dp > 0:
                problems.append(f"replay ep {i}: rgb diff {dr}, proprio diff {dp}")
    print("PROBLEMS:" if problems else "ALL CHECKS PASSED")
    for q in problems[:50]:
        print("  ", q)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
