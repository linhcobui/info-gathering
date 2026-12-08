"""Generate the two-drawer cube play dataset into one flattened zarr store.

Per frame (episode_ends marks boundaries; frame t is observed *before* action t; the last frame's action is 0):
  rgb (N,R,R,3) uint8, action (N,5) float32 [dx,dy,dz,dyaw,grip] in [-1,1] (OGBench), proprio (N,5) float32
  [effector xyz, effector yaw, gripper closure]; labels (never for training): cube_pos (N,4,3) float32 (NaN = cube
  absent), drawer_slide (N,2) float32 (0 open .. 0.145 closed), content (N,2,4) int8 colour id in each drawer slot
  (-1 empty), phase (N,) uint8 (src/drawercube/play.py PHASES).
Per episode: episode_ends, episode_seeds, n_cubes, colors (E,4) int8 (-1 absent), hidden_steps, n_outside,
  plus episodes.jsonl (full plan and event log) inside the store directory.
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402
from numcodecs import Zstd  # noqa: E402


def contents(cube_pos, slides, colors, xs):
    """(T,D,4) int8: colour id of the cube resting in each drawer slot, -1 if empty (D drawers at x = xs)."""
    from drawercube import env as te
    T = cube_pos.shape[0]; D = len(xs); out = np.full((T, D, 4), -1, np.int8)
    offs = np.array([(-te.SLOT_X, -te.SLOT_Y), (te.SLOT_X, -te.SLOT_Y), (-te.SLOT_X, te.SLOT_Y), (te.SLOT_X, te.SLOT_Y)])
    for i, c in enumerate(colors):
        p = cube_pos[:, i]
        for k in range(D):
            cx, cy = np.full(T, xs[k]), te.TRAY_Y_OPEN + slides[:, k]
            inside = (np.abs(p[:, 0] - cx) < te.FLOOR_HX) & (np.abs(p[:, 1] - cy) < te.FLOOR_H) & \
                     (p[:, 2] > te.FLOOR_TOP + 0.01) & (p[:, 2] < te.FLOOR_TOP + 0.03)
            if not inside.any(): continue
            d = np.linalg.norm(p[:, None, :2] - np.stack([cx[:, None] + offs[None, :, 0], cy[:, None] + offs[None, :, 1]], -1), axis=-1)
            s = d.argmin(1); t = np.nonzero(inside)[0]
            out[t, k, s[t]] = c
    return out


def make_episode(task):
    i, cfg = task
    from drawercube.play import Episode
    hi = cfg.get("render_resolution")              # v3: render at hi px -> mp4 per episode; rgb = box mean to 64 px
    vdir = ROOT / cfg["video_dir"] if hi else None
    for a in range(cfg["max_attempts"]):
        seed = cfg["master_seed"] * 10_000_000 + i * 100 + a
        t0 = time.time()
        tmp = vdir / f"ep{i:05d}.a{a}.tmp.mp4" if hi else None
        ep = None
        try:
            ver = cfg.get("env_version", "v1")
            ep = Episode(seed, res=cfg["resolution"], version=ver,
                         plan_seed=(cfg["master_seed"] * 10_000_000 + i * 100) if ver == "v3" else None,
                         hires=(hi, str(tmp), cfg.get("video_crf", 18)) if hi else None,
                         cube_color=cfg.get("cube_color"))
            ep.run()
        except Exception as e:  # noqa: BLE001  (a crashed episode is just regenerated)
            print(f"episode {i} seed {seed} crashed: {e!r}", flush=True)
            if ep is not None: ep.R.close_video()
            if tmp is not None: tmp.unlink(missing_ok=True)
            continue
        ep.R.close_video()
        R = ep.R
        cube = np.stack([l[0] for l in R.labels]); slides = np.stack([l[1] for l in R.labels])
        xs = R.E.tray_xs; D = len(xs)
        cont = contents(cube, slides, ep.colors, xs)
        # outcome checks: every scripted step verified, and drawer contents identical while closed and at reveal
        ok = not ep.meta["failures"]
        m = R.marks
        for k in range(D):
            ok &= bool((cont[m["closed"], k] == cont[m["hidden_end"], k]).all())
        names = ["drawer"] if D == 1 else ["far", "near"]
        planned = {k: sorted(ep.colors[c] for c in ep.meta["plan"].get(names[k], [])) for k in range(D)}
        for k in range(D):
            ok &= sorted(int(x) for x in cont[m["closed"], k] if x >= 0) == planned[k]
        ok &= bool((cont[-1] == -1).all())          # everything unloaded at the end
        if not ok:
            print(f"episode {i} seed {seed} rejected: {ep.meta['failures']}", flush=True)
            if tmp is not None: tmp.unlink(missing_ok=True)
            continue
        if tmp is not None:
            final = vdir / f"ep{i:05d}.mp4"; tmp.replace(final); ep.meta["video"] = str(final.relative_to(ROOT) if final.is_relative_to(ROOT) else final)
        T = len(R.actions)
        act = np.zeros((T + 1, 5), np.float32); act[:T] = np.stack(R.actions)
        colors = np.full(4, -1, np.int8); colors[:len(ep.colors)] = ep.colors
        meta = dict(ep.meta, index=i, attempt=a, marks=m, gen_seconds=round(time.time() - t0, 1))
        return dict(i=i, seed=seed, rgb=np.stack(R.frames), action=act, proprio=np.stack([l[2] for l in R.labels]),
                    cube_pos=cube, drawer_slide=slides, content=cont,
                    phase=np.array([l[3] for l in R.labels], np.uint8), colors=colors, meta=meta)
    raise RuntimeError(f"episode {i}: no valid attempt in {cfg['max_attempts']}")


FRAME_KEYS = ["rgb", "action", "proprio", "cube_pos", "drawer_slide", "content", "phase"]
EP_KEYS = ["episode_ends", "episode_seeds", "n_cubes", "colors", "hidden_steps", "n_outside", "n_loaded"]


def open_store(path, cfg, resume):
    if resume and Path(path).exists():
        z = zarr.open_group(path, mode="r+"); n_ep = len(z["episode_ends"])
        n_fr = int(z["episode_ends"][-1]) if n_ep else 0
        for k in FRAME_KEYS:                         # drop a half-written episode left by an interrupted run
            if z[k].shape[0] != n_fr: z[k].resize((n_fr,) + z[k].shape[1:])
        for k in EP_KEYS:
            if k in z and z[k].shape[0] != n_ep: z[k].resize((n_ep,) + z[k].shape[1:])
        lines = open(Path(path) / "episodes.jsonl").read().splitlines()[:n_ep]
        open(Path(path) / "episodes.jsonl", "w").write("".join(l + "\n" for l in lines))
        return z, n_ep
    z = zarr.open_group(path, mode="w"); R = cfg["resolution"]
    from drawercube import env as te
    ver = cfg.get("env_version", "v1"); D = len(te.TRAY_XS_BY_VERSION[ver])
    # zstd 9 for images (22 was ~8 % smaller but too slow for the single writer), zstd 3 for the small arrays
    for name, shape, chunk, dt, lvl in [("rgb", (R, R, 3), 64, "uint8", cfg["rgb_zstd_level"]),
                                        ("action", (5,), 4096, "float32", 3), ("proprio", (5,), 4096, "float32", 3),
                                        ("cube_pos", (4, 3), 4096, "float32", 3), ("drawer_slide", (D,), 4096, "float32", 3),
                                        ("content", (D, 4), 4096, "int8", 3), ("phase", (), 4096, "uint8", 3)]:
        z.create_dataset(name, shape=(0,) + shape, chunks=(chunk,) + shape, dtype=dt, compressor=Zstd(level=lvl))
    for name, shape, dt in [("episode_ends", (), "int64"), ("episode_seeds", (), "int64"), ("n_cubes", (), "uint8"),
                            ("colors", (4,), "int8"), ("hidden_steps", (), "int32"), ("n_outside", (), "uint8"),
                            ("n_loaded", (), "uint8")]:
        z.create_dataset(name, shape=(0,) + shape, chunks=(4096,) + shape, dtype=dt)
    z.attrs.update(config=cfg, complete=False, color_names=te.COLOR_NAMES[ver], cube_color=cfg.get("cube_color"),
                   phases=["start", "load", "close", "hidden", "after", "end"], frame_action_alignment=
                   "rgb[t] is observed before action[t]; the last frame of an episode has action 0")
    if cfg.get("render_resolution"):
        k = cfg["render_resolution"] // R
        z.attrs.update(render_resolution=cfg["render_resolution"], video_dir=cfg["video_dir"],
                       video_format=f"H.264 mp4, 20 fps, yuv420p, CRF {cfg.get('video_crf', 18)}; ep<index:05d>.mp4 frame t = rgb[t]",
                       rgb_from=f"exact {k}x{k} box mean (integer, round half up) of the {cfg['render_resolution']} px render")
        (ROOT / cfg["video_dir"]).mkdir(parents=True, exist_ok=True)
    return z, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/drawercube/train.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes (test runs)")
    ap.add_argument("--out", default=None); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.out: cfg["out"] = args.out
    if args.workers: cfg["workers"] = args.workers
    n = args.limit or cfg["n_episodes"]; out = str(ROOT / cfg["out"])
    z, start = open_store(out, cfg, args.resume)
    print(f"{out}: episodes {start}..{n - 1}, {cfg['workers']} workers", flush=True)
    jl = open(Path(out) / "episodes.jsonl", "a"); t0 = time.time(); frames = int(z["episode_ends"][-1]) if start else 0
    buf, done, write_s = [], start, 0.0

    def flush():
        # one bulk append per array for a batch of episodes (far fewer re-encodes of partial chunks)
        nonlocal frames, write_s
        if not buf: return
        tw = time.time()
        for key in FRAME_KEYS:
            z[key].append(np.concatenate([e[key] for e in buf]))
        ends = frames + np.cumsum([len(e["rgb"]) for e in buf]); frames = int(ends[-1])
        z["episode_ends"].append(ends); z["episode_seeds"].append([e["seed"] for e in buf])
        z["n_cubes"].append([e["meta"]["n"] for e in buf]); z["colors"].append(np.stack([e["colors"] for e in buf]))
        z["hidden_steps"].append([e["meta"]["hidden_steps"] for e in buf])
        z["n_outside"].append([e["meta"]["outside"] for e in buf])
        z["n_loaded"].append([sum(e["meta"]["m"]) for e in buf])          # cubes loaded, over all drawers
        for e in buf: jl.write(json.dumps(e["meta"]) + "\n")
        jl.flush(); buf.clear(); write_s += time.time() - tw

    # bounded number of episodes in flight, written strictly in index order (the first run queued finished
    # episodes in RAM faster than the writer drained them: 52 GB)
    with mp.get_context("spawn").Pool(cfg["workers"]) as pool:
        todo = list(range(start, n)); pending = {}; ready = {}; nxt = start
        while todo or pending or ready:
            while todo and len(pending) + len(ready) < 3 * cfg["workers"]:
                i = todo.pop(0); pending[i] = (pool.apply_async(make_episode, ((i, cfg),)), time.time())
            for i in [i for i, (r, _) in pending.items() if r.ready()]:
                ready[i] = pending.pop(i)[0].get()
            # a worker killed without a Python exception (segfault, OOM killer) never returns its result: write what is
            # finished in order and stop, so a --resume run continues from the lost episode instead of hanging forever
            if any(time.time() - t > cfg.get("episode_timeout_s", 1800) for _, t in pending.values()):
                while nxt in ready:
                    buf.append(ready.pop(nxt)); nxt += 1; done += 1
                flush()
                raise SystemExit(f"worker lost: no result within {cfg.get('episode_timeout_s', 1800)} s; rerun with --resume")
            while nxt in ready:
                buf.append(ready.pop(nxt)); nxt += 1; done += 1
                if len(buf) >= cfg["write_batch"]: flush()
                if done % 50 == 0 or done == n:
                    el = time.time() - t0
                    print(f"{done}/{n} episodes, {frames + sum(len(e['rgb']) for e in buf)} frames, {el / 60:.1f} min "
                          f"(writing {write_s / 60:.1f}), ETA {(n - done) * el / max(done - start, 1) / 60:.0f} min", flush=True)
            time.sleep(0.05)
        flush()
    z.attrs["complete"] = (len(z["episode_ends"]) == cfg["n_episodes"]); z.attrs["n_episodes"] = len(z["episode_ends"])
    print("done", dict(z.attrs)["n_episodes"], "episodes", flush=True)


if __name__ == "__main__":
    main()
