"""Generate the shell-game training or eval store (docs/SHELLGAME_DATA.md).

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame.py --split train --out data/shellgame_train.zarr
    MUJOCO_GL=egl pixi run python scripts/generate_shellgame.py --split eval  --out data/shellgame_eval.zarr
    MUJOCO_GL=egl pixi run python scripts/generate_shellgame.py --split train --config configs/shellgame/train05.yaml \
        --out data/shellgame_train05.zarr          # 7,200 drawn without replacement from all 65,520 of 0-5 swaps
    ... --max-swaps N           override the config's max_swaps (train: the space is every tuple of 0..N swaps)
    ... --n-episodes N          train: draw N tuples uniformly without replacement from that whole space
                                (config key n_episodes; null = every tuple, shuffled: the 0-3 store)
    ... --limit N               only the first N episodes of the list (pilot); split-wide count checks are skipped
    ... --check                 run the checks on an existing store (and mark it complete if they pass)
    ... --videos                write the preview MP4s for the split to the config's video_dir, no store
    MUJOCO_GL=egl pixi run python scripts/generate_shellgame.py --split train_k --config configs/shellgame5/train_k3.yaml \
        --out data/shellgame5_train_k3.zarr        # 5 cups, exactly k swaps per episode (docs/SHELLGAME5_DATA.md)

Train_k (5 cups; shellgame.fixed_swap_episode_list): n_episodes episodes with EXACTLY `swaps` swaps each; every
(ball_start, swap sequence) once if n_episodes is all of them, else drawn without replacement; start type (lift all /
the ball's cup / an empty cup) and end sequence (85) by balanced assignment; order shuffled. Checks: n_episodes, all
with k swaps, (ball, sequence) distinct (and complete when n_episodes = n * C(n, 2)^k), exact start-type split,
balanced empty-cup offsets and end sequences; overlap with the eval list (eval_config) recorded; then labels, ball
pixels and replay as below, for n cups.

Train: every (ball, start, swap sequence, end sequence) with 0..max_swaps swaps, order shuffled with the master
seed (n_episodes null: the 0-3 store); or n_episodes of them drawn uniformly without replacement from that whole
space with the master seed, in draw order (the 0-5 store, configs/shellgame/train05.yaml).
Eval: 64 distinct episodes per swap count 0-30, start shows the ball, drawn with the master seed, ordered by n.
Frames are rendered with EGL, buffered into whole rgb chunks and compressed + written by a process pool; each
chunk is read back and compared with the rendered frames before it counts as written. The store gets
`complete: true` only after every check below passes:
  - counts: train (full space) 7,200, every tuple once, 180 * 3^n per n; train (sampled) n_episodes distinct
    tuples of the space, the planned draw, and every marginal (n, start action, end sequence, ball start) within
    4 standard deviations of its expected count under sampling without replacement; eval 64 per n, distinct,
    start_shown all 1
  - labels: every stored per-frame and per-episode array, and lifts/, equals a rebuild from build_episode
  - ball pixels: at every lift's shown frames, ball pixels in the lifted slot's columns iff the ball is there
    (end lifts against lifts/ball_here, start lifts against the start action), none outside the lifted
    columns, and none at all while every cup is down (settle, swaps, tail)
  - replay: 20 random episodes rebuilt from the stored metadata and re-rendered equal the stored rgb bit for bit
"""
import argparse
import hashlib
from collections import Counter
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")   # the 4090; renders are pinned to one GPU
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numcodecs  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402
from numcodecs import Blosc, Zstd  # noqa: E402

from info_gathering.shellgame import (END_SEQUENCES, PHASES, START_ACTIONS, ShellgameRecorder,  # noqa: E402
                                      ball_mask, build_episode, decode_pair_index, end_sequences, episode_length,
                                      eval_episodes, eval_v2_episodes, fixed_swap_episode_list, n_cups_of,
                                      pair_count, read_episode_spec, slot_column_fracs, train_episode_list, train_episodes,
                                      train_space_size, allowed_sequences, episode_variations, read_variation)
from info_gathering.shellgame import start_type as start_type_of  # noqa: E402

COMPRESSORS = {
    "blosc_zstd9_bitshuffle": lambda: Blosc(cname="zstd", clevel=9, shuffle=Blosc.BITSHUFFLE),
    "zstd19": lambda: Zstd(level=19),
    "zstd22": lambda: Zstd(level=22),
}
N_REPLAY = 20
REPLAY_MAX_ABS = 1        # EGL multisampling noise, see check_store
REPLAY_MAX_FRAC = 0.01
MARGINAL_MAX_Z = 4.0      # sampled train store: every marginal count within 4 sd of its expectation


class CheckFailed(AssertionError):
    pass


def require(ok, msg):
    if not ok:
        raise CheckFailed(msg)
    print(f"  ok  {msg}", flush=True)


# ---------------------------------------------------------------- episode list

def episode_list(cfg):
    """The split's episodes, in store order: (ball, start, swap sequence, end sequence)."""
    if cfg["split"] == "train":
        return train_episode_list(int(cfg["seed"]), int(cfg["max_swaps"]), cfg.get("n_episodes"), cfg.get("swap_subset"))
    if cfg["split"] == "eval":
        return eval_episodes(int(cfg["seed"]), int(cfg["per_n"]), int(cfg["max_swaps"]))
    if cfg["split"] == "train_k":
        return fixed_swap_episode_list(int(cfg["seed"]), int(cfg["swaps"]), int(cfg["n_episodes"]), n_cups_of(cfg))
    raise ValueError(f"unknown split {cfg['split']}")


def load_cfg(args):
    path = Path(args.config or ROOT / "configs" / "shellgame" / f"{args.split}.yaml")
    cfg = yaml.safe_load(open(path))
    if cfg["split"] != args.split:
        raise ValueError(f"{path} is the {cfg['split']} config, not {args.split}")
    if args.compressor:
        cfg["compressor"] = args.compressor
    if args.max_swaps is not None:
        cfg["max_swaps"] = args.max_swaps
    if args.n_episodes is not None:
        if cfg["split"] != "train":
            raise ValueError("--n-episodes applies to the train split only")
        cfg["n_episodes"] = args.n_episodes
    if cfg["split"] == "train_k":
        cfg["max_swaps"] = int(cfg["swaps"])                    # swap_pairs padded to the (only) swap count
        space = pair_count(int(cfg["swaps"]), n_cups_of(cfg))
        cfg["sampling"] = ("every (ball_start, swap sequence) once" if int(cfg["n_episodes"]) == space else
                           f"{cfg['n_episodes']} of {space} (ball_start, swap sequence) pairs drawn uniformly "
                           f"without replacement")
    if cfg["split"] == "train":
        cfg.setdefault("n_episodes", None)
        space = train_space_size(int(cfg["max_swaps"]), cfg.get("swap_subset"))
        if cfg["n_episodes"] in (None, space):
            cfg["sampling"] = "every tuple, shuffled"
        elif int(cfg["n_episodes"]) > space:
            c, r = divmod(int(cfg["n_episodes"]), space)
            cfg["sampling"] = (f"every one of the {space} tuples {c} times + {r} drawn uniformly without replacement, "
                               f"shuffled")
        else:
            cfg["sampling"] = f"{cfg['n_episodes']} of {space} drawn uniformly without replacement"
        if varied(cfg):
            cfg["sampling"] += (f"; per episode, slack between consecutive swaps uniform in "
                                f"{cfg.get('slack_range', [0, 0])} frames and camera yaw uniform in "
                                f"{cfg.get('camera_yaw_range_deg', [0, 0])} deg (rng [seed, 1])")
        if cfg.get("swap_subset"):
            ss = cfg["swap_subset"]
            cfg["sampling"] += (f"; only {ss['k']} of the {3 ** int(ss['n'])} sequences with {ss['n']} swaps "
                                f"(seed {ss['seed']}): {[list(map(list, q)) for q in allowed_sequences(int(ss['n']), ss)]}")
    return cfg, path


def varied(cfg):
    """Variable-slack / camera-yaw store (per-episode gaps and yaw are drawn, stored and replayed)."""
    return "slack_range" in cfg or "camera_yaw_range_deg" in cfg


def train_marginals(episodes, max_swaps, subset=None):
    """Realised vs expected counts of each marginal of a sampled train list (expected = N * share of the space;
    sd from the hypergeometric: sampling without replacement). Returns {name: [rows]}, max |z|."""
    space = train_episodes(max_swaps, subset)
    M, N = len(space), len(episodes)
    keys = {"n_swaps": lambda e: len(e[2]), "start_action": lambda e: "".join(map(str, e[1])),
            "end_lifts": lambda e: "".join(map(str, e[3])), "ball_start": lambda e: e[0]}
    order = {"n_swaps": list(range(max_swaps + 1)), "start_action": ["".join(map(str, s)) for s in START_ACTIONS],
             "end_lifts": ["".join(map(str, t)) for t in END_SEQUENCES], "ball_start": [0, 1, 2]}
    out, zmax = {}, 0.0
    for name, key in keys.items():
        pop = {v: 0 for v in order[name]}
        got = {v: 0 for v in order[name]}
        for e in space:
            pop[key(e)] += 1
        for e in episodes:
            got[key(e)] += 1
        rows = []
        for v in order[name]:
            p = pop[v] / M
            exp = N * p
            sd = (N * p * (1 - p) * (M - N) / (M - 1)) ** 0.5
            z = (got[v] - exp) / sd if sd > 0 else 0.0
            zmax = max(zmax, abs(z))
            rows.append({"value": v, "count": got[v], "expected": round(exp, 2), "share": got[v] / N,
                         "space_share": p, "z": round(z, 2)})
        out[name] = rows
    return out, zmax


def provenance(cfg_path):
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    files = [ROOT / "src/info_gathering/shellgame.py", Path(__file__).resolve(), Path(cfg_path).resolve()]
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "configs")),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def renderer_for(cfg):
    import mujoco
    from info_gathering.rendering import build_model

    model, data, handles = build_model(cfg, str(ROOT / "submodules" / "object_sim"))
    return model, data, handles, mujoco.Renderer(model, height=cfg["resolution"], width=cfg["resolution"])


# ---------------------------------------------------------------- pool workers

_ARRAYS = {}


def _array(path, mode):
    key = (path, mode)
    if key not in _ARRAYS:
        numcodecs.blosc.use_threads = False          # one process per chunk already fills the cores
        _ARRAYS[key] = zarr.open_array(path, mode=mode)
    return _ARRAYS[key]


def write_chunk(rgb_path, start, frames):
    """Compress + write frames at [start, start + len); read back and compare. Returns (start, seconds, bytes)."""
    t0 = time.time()
    arr = _array(rgb_path, "r+")
    end = start + len(frames)
    arr[start:end] = frames
    t_write = time.time() - t0
    back = zarr.open_array(rgb_path, mode="r")[start:end]
    if not np.array_equal(back, frames):
        raise CheckFailed(f"rgb chunk at frame {start} does not read back bit for bit")
    chunk_file = Path(rgb_path) / f"{start // arr.chunks[0]}.0.0.0"
    return start, t_write, chunk_file.stat().st_size


def ball_counts(rgb_path, start, end, columns, threshold):
    """Per frame in [start, end): ball pixels in each slot's columns (N, 3) and in the whole frame (N,).
    columns None: the per-image-column counts (N, W) uint16 instead of per-slot, for stores whose slot columns
    differ per episode (camera yaw)."""
    t0 = time.time()
    frames = _array(rgb_path, "r")[start:end]
    t_read = time.time() - t0
    mask = ball_mask(frames, threshold)
    if columns is None:
        per_slot = mask.sum(axis=1).astype(np.uint16)
    else:
        per_slot = np.stack([mask[:, :, lo:hi].sum(axis=(1, 2)) for lo, hi in columns], axis=1)
    return start, per_slot, mask.sum(axis=(1, 2)), t_read


# ---------------------------------------------------------------- generate

def generate(args, cfg, cfg_path, episodes):
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise SystemExit(f"{out} exists; this script never overwrites or appends to a store")
    out.parent.mkdir(parents=True, exist_ok=True)
    res, C = int(cfg["resolution"]), int(cfg["chunk_frames"])
    variations = episode_variations(cfg, episodes)
    lengths = [episode_length(cfg, len(e[2]), len(e[3]), gaps=v[0]) for e, v in zip(episodes, variations)]
    total = int(sum(lengths))
    max_swaps = int(cfg["max_swaps"])
    print(f"{cfg['split']}: {len(episodes)} episodes, {total} frames, compressor {cfg['compressor']} -> {out}",
          flush=True)

    pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    model, data, handles, renderer = renderer_for(cfg)
    from info_gathering.rendering import render_episode, set_camera_yaw

    n_cups = n_cups_of(cfg)
    rec = ShellgameRecorder(out, res, total, max_swaps, COMPRESSORS[cfg["compressor"]](), C, n_cups=n_cups)
    # n-cup stores carry the scoring detector's column bands (the 3-cup stores use shellgame_score.SLOT_COLS)
    det_cols = {"detector_slot_cols": slot_column_fracs(model, data, cfg)} if n_cups != 3 else {}
    rgb_path = str(out / "rgb")
    buf = np.empty((C, res, res, 3), dtype=np.uint8)
    filled, chunk_start = 0, 0
    pending, stats = [], {"write_seconds": 0.0, "bytes": 0, "chunks": 0}
    t0 = time.time()

    def collect(block):
        while pending and (block or pending[0].done()):
            _, sec, nbytes = pending.pop(0).result()
            stats["write_seconds"] += sec
            stats["bytes"] += nbytes
            stats["chunks"] += 1

    try:
        for i, (spec, (gaps, yaw)) in enumerate(zip(episodes, variations)):
            ep = build_episode(cfg, *spec, gaps=gaps)
            set_camera_yaw(model, cfg, yaw)
            rgb = render_episode(model, data, handles, ep, cfg, renderer=renderer)
            rec.add_episode(ep, yaw if varied(cfg) else None)
            pos = 0
            while pos < len(rgb):
                take = min(C - filled, len(rgb) - pos)
                buf[filled:filled + take] = rgb[pos:pos + take]
                filled, pos = filled + take, pos + take
                if filled == C:
                    pending.append(pool.submit(write_chunk, rgb_path, chunk_start, buf.copy()))
                    chunk_start, filled = chunk_start + C, 0
                    while len(pending) >= 2 * args.workers:
                        collect(block=False)
                        if len(pending) >= 2 * args.workers:
                            pending[0].result()
            if (i + 1) % 500 == 0 or i + 1 == len(episodes):
                collect(block=False)
                dt = time.time() - t0
                print(f"  {i + 1}/{len(episodes)} episodes, {rec.frames} frames, {rec.frames / dt:.0f} frames/s, "
                      f"{stats['chunks']} chunks written ({stats['bytes'] / max(1, stats['chunks'] * C) / 1e3:.1f} "
                      f"KB/frame)", flush=True)
        if filled:
            pending.append(pool.submit(write_chunk, rgb_path, chunk_start, buf[:filled].copy()))
        collect(block=True)
    finally:
        renderer.close()
    wall = time.time() - t0
    rec.finalize({"split": cfg["split"], "config": json.dumps(cfg, sort_keys=True), "master_seed": int(cfg["seed"]),
                  "resolution": res, "fps": cfg["fps"], "compressor": cfg["compressor"],
                  "compressor_repr": repr(COMPRESSORS[cfg["compressor"]]()), "limit": args.limit,
                  "max_swaps": max_swaps, **({"sampling": cfg["sampling"], "n_episodes": cfg["n_episodes"],
                                               "space_size": train_space_size(max_swaps, cfg.get("swap_subset")),
                                               "swap_subset": cfg.get("swap_subset")}
                                              if cfg["split"] == "train" else {}),
                  **({"sampling": cfg["sampling"], "n_episodes": cfg["n_episodes"], "swaps": int(cfg["swaps"]),
                      "pair_space_size": pair_count(int(cfg["swaps"]), n_cups)} if cfg["split"] == "train_k" else {}),
                  "n_cups": n_cups, **det_cols,
                  "frame_counts": {k: int(cfg[f"{k}_frames"]) for k in
                                   ("settle", "lift_up", "lift_shown", "lift_down", "swap", "tail")},
                  "action_bits": ("one per slot, left to right; [1,1,1] lifts all" if n_cups == 3 else
                                  f"one per slot, left to right ({n_cups} bits); all ones lifts all"),
                  "onset_frame": "relative to the episode start; the frame the lift action lands on, cup still down",
                  "swap_pairs": "slot pairs (a < b), padded with -1; end_lifts: slots, padded with -1",
                  "generation_seconds": wall, "egl_device": os.environ["MUJOCO_EGL_DEVICE_ID"],
                  **provenance(cfg_path)})
    print(f"wrote {total} frames in {wall:.0f} s ({total / wall:.0f} frames/s); rgb chunks "
          f"{stats['bytes'] / 1e9:.2f} GB = {stats['bytes'] / total / 1e3:.2f} KB/frame", flush=True)
    return out, pool


# ---------------------------------------------------------------- checks

def eval_pairs(cfg):
    """(ball_start, swap sequence) and (ball_start, start action, swap sequence) of the eval list named by
    cfg['eval_config'] (the n-cup eval store's config), or None if there is none."""
    path = cfg.get("eval_config")
    if not path:
        return None
    ecfg = yaml.safe_load(open(ROOT / path))
    eps = eval_v2_episodes(int(ecfg["seed"]), int(ecfg["per_n"]), int(ecfg["max_swaps"]), n_cups_of(ecfg),
                           ecfg.get("start_split", "coin"))
    return eps


def overlap_with_eval(stored, cfg):
    """How many eval episodes' (ball_start, swap sequence) [and (ball_start, start action, swap sequence)] are in
    this training list, per eval swap count (only counts with any overlap are listed)."""
    eps = eval_pairs(cfg)
    if eps is None:
        return None
    pairs = {(b, tuple(q)) for b, _, q, _ in stored}
    triples = {(b, tuple(s), tuple(q)) for b, s, q, _ in stored}
    by_n, by_n_start = {}, {}
    for b, s, q in eps:
        if (b, tuple(q)) in pairs:
            by_n[len(q)] = by_n.get(len(q), 0) + 1
        if (b, tuple(s), tuple(q)) in triples:
            by_n_start[len(q)] = by_n_start.get(len(q), 0) + 1
    return {"eval_config": cfg["eval_config"], "eval_episodes": len(eps),
            "pairs_in_train": int(sum(by_n.values())), "pairs_in_train_by_n": by_n,
            "with_start_in_train": int(sum(by_n_start.values())), "with_start_in_train_by_n": by_n_start}


def check_train_k(stored, cfg, limited):
    """Counts, uniqueness and the balanced assignments of a fixed-swap-count (train_k) store; returns results."""
    n_cups, k, E = n_cups_of(cfg), int(cfg["swaps"]), len(stored)
    space = pair_count(k, n_cups)
    res = {"swaps": k, "pair_space": space}
    require(all(len(q) == k for _, _, q, _ in stored), f"every episode has exactly {k} swaps")
    pairs = [(b, q) for b, _, q, _ in stored]
    require(len(set(pairs)) == E, f"(ball_start, swap sequence) distinct ({E})")
    require(all(0 <= b < n_cups and all(0 <= a < c < n_cups for a, c in q) for b, q in pairs),
            f"ball starts and swap pairs are slots / slot pairs (a < b) of {n_cups} cups")
    if limited:
        return res
    require(E == int(cfg["n_episodes"]), f"{E:,} episodes = n_episodes")
    if E == space:
        require(set(pairs) == {decode_pair_index(k, i, n_cups) for i in range(space)},
                f"every one of the {space:,} (ball_start, {k}-swap sequence) pairs exactly once")
    types = Counter(start_type_of(b, s) for b, s, _, _ in stored)
    res["start_types"] = dict(types)
    want = {t: E // 3 + (1 if i < E % 3 else 0) for i, t in enumerate(("all", "ball", "empty"))}
    require(dict(types) == want, f"start types exactly {want} (2/3 show the ball's start, 1/3 an empty cup)")
    starts_ok = all((t == "all" and s == (1,) * n_cups) or (t != "all" and sum(s) == 1)
                    for (b, s, _, _), t in zip(stored, (start_type_of(b, s) for b, s, _, _ in stored)))
    require(starts_ok, "start actions: all ones, or a one-hot")
    offs = Counter((int(np.argmax(s)) - b) % n_cups for b, s, _, _ in stored if start_type_of(b, s) == "empty")
    res["empty_offsets"] = {int(o): c for o, c in sorted(offs.items())}
    m = types["empty"]
    require(set(offs) == set(range(1, n_cups)) and max(offs.values()) - min(offs.values()) <= 1,
            f"empty single lifts: cup ball + offset, offsets 1..{n_cups - 1} balanced ({res['empty_offsets']} of {m})")
    empty_slots = Counter(int(np.argmax(s)) for b, s, _, _ in stored if start_type_of(b, s) == "empty")
    res["empty_slots"] = {int(o): c for o, c in sorted(empty_slots.items())}
    ends = Counter(tuple(t) for _, _, _, t in stored)
    seqs = end_sequences(n_cups)
    require(set(ends) == set(seqs) and max(ends.values()) - min(ends.values()) <= 1,
            f"end sequences: all {len(seqs)} used, counts {min(ends.values())}-{max(ends.values())} (balanced)")
    res["end_lifts_per_episode"] = dict(Counter(len(t) for _, _, _, t in stored))
    balls = Counter(b for b, _, _, _ in stored)
    res["ball_start"] = {int(b): c for b, c in sorted(balls.items())}
    if E == space:
        require(set(balls.values()) == {E // n_cups}, f"ball starts exactly {E // n_cups} each")
    print(f"  start types {res['start_types']}, empty offsets {res['empty_offsets']}, empty slots "
          f"{res['empty_slots']}, ball starts {res['ball_start']}, end lifts {res['end_lifts_per_episode']}", flush=True)
    ov = overlap_with_eval(stored, cfg)
    if ov is not None:
        res["eval_overlap"] = ov
        print(f"  eval overlap: {ov}", flush=True)
    return res


def check_store(out, cfg, episodes, limited, pool):
    z = zarr.open_group(str(out), mode="r")
    E = len(episodes)
    max_n = int(cfg["max_swaps"])
    n_cups = n_cups_of(cfg)
    results = {"n_cups": n_cups}
    print("checks:", flush=True)
    require(z["action"].shape[1:] == (n_cups,) and z["start_action"].shape[1:] == (n_cups,)
            and int(z.attrs.get("n_cups", 3)) == n_cups, f"action and start_action have {n_cups} lift bits; attrs n_cups")

    # counts and uniqueness, from the stored metadata
    stored = [read_episode_spec(z, e) for e in range(len(z["episode_ends"]))]
    require(len(stored) == E, f"{E} episodes stored")
    require(stored == [(b, tuple(s), tuple(map(tuple, q)), tuple(t)) for b, s, q, t in episodes],
            "stored episodes are the planned list, in order")
    planned_var = episode_variations(cfg, episodes)
    stored_var = [read_variation(z, e) for e in range(E)]
    if varied(cfg):
        require(stored_var == planned_var, "stored gaps and camera yaw are the planned draws, in order")
        g = [x for v in stored_var for x in v[0]]
        y = np.array([v[1] for v in stored_var])
        lo, hi = cfg.get("slack_range", [0, 0])
        ylo, yhi = cfg.get("camera_yaw_range_deg", [0, 0])
        require((not g or (min(g) >= lo and max(g) <= hi)) and y.min() >= ylo and y.max() <= yhi,
                f"gaps in [{lo}, {hi}] (mean {np.mean(g) if g else 0:.2f}), yaw in [{ylo}, {yhi}] "
                f"(min {y.min():.2f}, max {y.max():.2f}, mean {y.mean():.2f})")
        results["variation"] = {"gap_count": len(g), "gap_mean": float(np.mean(g)) if g else None,
                                "gap_hist": np.bincount(g, minlength=hi + 1).tolist() if g else [],
                                "yaw_min": float(y.min()), "yaw_max": float(y.max()), "yaw_mean": float(y.mean())}
    else:
        require("gaps" not in z, "no variation arrays in a fixed-timing store")
    n_of = np.array([len(s[2]) for s in stored])
    require((z["n_swaps"][:] == n_of).all(), "n_swaps matches swap_pairs")
    per_n = {int(n): int((n_of == n).sum()) for n in np.unique(n_of)}
    results["per_n"] = per_n
    if cfg["split"] == "train" and cfg.get("n_episodes") is not None \
            and int(cfg["n_episodes"]) > train_space_size(max_n, cfg.get("swap_subset")):
        sub = cfg.get("swap_subset")
        space = train_space_size(max_n, sub)
        copies = Counter(stored)
        require(set(copies) <= set(train_episodes(max_n, sub)), f"every episode is a tuple of 0..{max_n} swaps"
                + (" (restricted by swap_subset)" if sub else ""))
        if not limited:
            c = int(cfg["n_episodes"]) // space
            require(E == int(cfg["n_episodes"]) and len(copies) == space and set(copies.values()) <= {c, c + 1}
                    and sum(v == c + 1 for v in copies.values()) == E - c * space,
                    f"{E:,} episodes: every one of the {space:,} tuples {c} or {c + 1} times")
        require(len(set(zip(stored, stored_var))) == E, "no two episodes identical (tuple + gaps + yaw)")
    elif cfg["split"] == "train":
        require(len(set(stored)) == E, "every (ball, start, sequence, end) tuple at most once")
        sub = cfg.get("swap_subset")
        space = train_space_size(max_n, sub)
        if cfg.get("n_episodes") in (None, space):
            if not limited:
                require(set(stored) == set(train_episodes(max_n, sub)),
                        f"every tuple of 0..{max_n} swaps present exactly once")
                require(per_n == {n: 180 * 3 ** n for n in range(max_n + 1)}, f"per-n counts {per_n}")
                require(E == space, f"{space:,} episodes")
        else:
            require(set(stored) <= set(train_episodes(max_n, sub)), f"every episode is a tuple of 0..{max_n} swaps"
                    + (" (restricted by swap_subset)" if sub else ""))
            if not limited:
                require(E == int(cfg["n_episodes"]), f"{E:,} episodes = n_episodes, drawn from {space:,}")
                marg, zmax = train_marginals(stored, max_n, sub)
                results["marginals"], results["marginal_max_abs_z"] = marg, zmax
                for name, rows in marg.items():
                    print(f"  {name}: " + ", ".join(f"{r['value']}: {r['count']} ({r['expected']:.1f})"
                                                  for r in rows), flush=True)
                require(zmax <= MARGINAL_MAX_Z, f"every marginal (n, start, end sequence, ball) within "
                                                f"{MARGINAL_MAX_Z} sd of proportional (max |z| = {zmax:.2f})")
    elif cfg["split"] == "train_k":
        results.update(check_train_k(stored, cfg, limited))
    else:
        dupes = [n for n in per_n if len({s for s in stored if len(s[2]) == n}) != per_n[n]]
        require(not dupes, f"episodes distinct within each n (duplicates at n = {dupes})")
        if not limited:
            require(per_n == {n: int(cfg["per_n"]) for n in range(max_n + 1)}, "64 per n for n = 0..30")
            require(E == 1984, "1,984 episodes")
        require((z["start_shown"][:] == 1).all(), "start_shown is 1 for every episode")

    # labels: rebuild every episode and compare every stored array
    rebuilt = [build_episode(cfg, *s, gaps=v[0]) for s, v in zip(stored, stored_var)]
    for key in ("action", "phase", "ball_slot"):
        require(np.array_equal(z[key][:], np.concatenate([ep[key] for ep in rebuilt])), f"per-frame {key} rebuilds")
    ends = np.cumsum([len(ep["action"]) for ep in rebuilt])
    require(np.array_equal(z["episode_ends"][:], ends), "episode_ends rebuild")
    require(np.array_equal(z["start_shown"][:], [ep["start_shown"] for ep in rebuilt]), "start_shown rebuilds")
    L = {k: z["lifts"][k][:] for k in ("episode", "k", "slot", "onset_frame", "ball_here")}
    want = [(e, l["k"], l["slot"], l["onset_frame"], l["ball_here"]) for e, ep in enumerate(rebuilt) for l in ep["lifts"]]
    require(list(zip(*[L[k].tolist() for k in ("episode", "k", "slot", "onset_frame", "ball_here")])) == want,
            f"lifts/ rebuilds ({len(want)} scored lifts, {int(L['ball_here'].sum())} with the ball)")
    results["n_lifts"], results["n_lifts_ball_here"] = len(want), int(L["ball_here"].sum())
    action = z["action"][:]
    starts = np.concatenate([[0], ends[:-1]])
    onsets_ok = all((action[starts[e] + l["onset_frame"]] == np.eye(n_cups, dtype=np.uint8)[l["slot"]]).all()
                    and (action[starts[e] + l["onset_frame"] - 1] == 0).all()
                    for e, ep in enumerate(rebuilt) for l in ep["lifts"])
    require(onsets_ok, "each end lift's action starts at onset_frame (no-op on the frame before)")

    # ball pixels, every frame of the store
    model, data, handles, renderer = renderer_for(cfg)
    from info_gathering.rendering import render_episode, set_camera_yaw
    from info_gathering.shellgame import slot_columns

    per_episode_cols = varied(cfg)
    columns = None if per_episode_cols else slot_columns(model, data, cfg)
    if per_episode_cols:
        ep_columns = []
        for _, yaw in stored_var:
            set_camera_yaw(model, cfg, yaw)
            ep_columns.append(slot_columns(model, data, cfg))
        set_camera_yaw(model, cfg, 0.0)
        results["slot_columns"] = {"yaw0": slot_columns(model, data, cfg),
                                   "boundary_range": [[min(c[s][1] for c in ep_columns), max(c[s][1] for c in ep_columns)]
                                                      for s in range(n_cups - 1)]}
    else:
        results["slot_columns"] = columns
    N, C = z["rgb"].shape[0], int(cfg["chunk_frames"])
    per_slot = np.zeros((N, int(cfg["resolution"]) if per_episode_cols else n_cups),
                        np.uint16 if per_episode_cols else np.int64)
    total = np.zeros(N, np.int64)
    t0 = time.time()
    read_seconds = 0.0
    futs = [pool.submit(ball_counts, str(out / "rgb"), s, min(s + C, N), columns, int(cfg["ball_threshold"]))
            for s in range(0, N, C)]
    for f in futs:
        s, ps, tot, tr = f.result()
        per_slot[s:s + len(tot)], total[s:s + len(tot)] = ps, tot
        read_seconds += tr
    results["ball_scan_seconds"] = time.time() - t0
    results["read_frames_per_second_per_process"] = N / read_seconds
    print(f"  ball-pixel scan of {N} frames: {results['ball_scan_seconds']:.0f} s "
          f"(decode {N / read_seconds:.0f} frames/s per process)", flush=True)
    up, shown, mn = int(cfg["lift_up_frames"]), int(cfg["lift_shown_frames"]), int(cfg["ball_min_pixels"])
    shown_off = np.arange(up, up + shown)
    bad, present_min, absent_max, stray_max = [], [], [], []
    for e, ep in enumerate(rebuilt):
        g0 = starts[e]
        if per_episode_cols:
            hist = per_slot[g0:ends[e]].astype(np.int64)
            ep_slot = np.stack([hist[:, lo:hi].sum(axis=1) for lo, hi in ep_columns[e]], axis=1)
        checks = [(l["onset_frame"], [l["slot"]], bool(l["ball_here"]), f"end lift {l['k']}") for l in ep["lifts"]]
        lifted = [s for s in range(n_cups) if ep["start_action"][s]]
        st_onset = int(np.flatnonzero(ep["phase"] == PHASES["start_lift"])[0])
        checks.append((st_onset, lifted, ep["ball_start"] in lifted, "start lift"))
        for onset, slots, here, name in checks:
            f = g0 + onset + shown_off
            inside = (ep_slot[f - g0] if per_episode_cols else per_slot[f])[:, slots].sum(axis=1)
            stray = total[f] - inside
            (present_min if here else absent_max).append(int(inside.min() if here else inside.max()))
            stray_max.append(int(stray.max()))
            if (here and inside.min() < mn) or (not here and inside.max() > 0) or stray.max() > 0:
                bad.append((e, name, slots, here, inside.tolist(), stray.tolist()))
    down = np.isin(z["phase"][:], [PHASES["settle"], PHASES["swap"], PHASES["slack"], PHASES["tail"]])
    results["ball_pixels"] = {"present_min": min(present_min) if present_min else None,
                              "absent_max": max(absent_max) if absent_max else None,
                              "stray_max": max(stray_max), "cups_down_max": int(total[down].max()),
                              "lifts_checked": len(present_min) + len(absent_max)}
    print(f"  ball pixels: {results['ball_pixels']}", flush=True)
    require(not bad, f"ball pixels in the lifted slot iff the ball is there, none elsewhere, at all "
                     f"{len(present_min) + len(absent_max)} lifts (end + start); first failures: {bad[:5]}")
    require(total[down].max() == 0, "no ball pixels while every cup is down (settle, swaps, slack, tail)")

    # replay. EGL rendering with the scene's 16x multisampling is not deterministic on this GPU: rendering the
    # same scene twice in one process differs by +-1 in a few dozen pixels (shadow and reflection edges; without
    # multisampling it is exact). So the replay allows exactly that and reports how many episodes are identical.
    rng = np.random.default_rng(12345)
    picks = sorted(rng.choice(E, size=min(N_REPLAY, E), replace=False).tolist())
    rep = {"episodes": picks, "bit_identical": 0, "max_abs_diff": 0, "max_frac_pixels_differing": 0.0}
    try:
        for e in picks:
            spec = read_episode_spec(z, e)
            gaps, yaw = read_variation(z, e)
            set_camera_yaw(model, cfg, yaw)
            rgb = render_episode(model, data, handles, build_episode(cfg, *spec, gaps=gaps), cfg, renderer=renderer)
            stored_rgb = z["rgb"][starts[e]:ends[e]]
            if rgb.shape != stored_rgb.shape:
                raise CheckFailed(f"episode {e}: replay has shape {rgb.shape}, store {stored_rgb.shape}")
            diff = np.abs(rgb.astype(np.int16) - stored_rgb)
            frac = float((diff.max(-1) > 0).mean(axis=(1, 2)).max())
            rep["bit_identical"] += int(diff.max() == 0)
            rep["max_abs_diff"] = max(rep["max_abs_diff"], int(diff.max()))
            rep["max_frac_pixels_differing"] = max(rep["max_frac_pixels_differing"], frac)
    finally:
        renderer.close()
    print(f"  replay: {rep}", flush=True)
    require(rep["max_abs_diff"] <= REPLAY_MAX_ABS and rep["max_frac_pixels_differing"] <= REPLAY_MAX_FRAC,
            f"replay: {len(picks)} random episodes rebuilt from stored metadata and re-rendered match rgb "
            f"(labels exactly; pixels within +-{REPLAY_MAX_ABS} on <= {REPLAY_MAX_FRAC:.0%} of any frame, "
            f"the renderer's own run-to-run noise; {rep['bit_identical']}/{len(picks)} bit identical)")
    results["replay"] = rep
    return results


def mark_complete(out, results):
    z = zarr.open_group(str(out), mode="r+")
    z.attrs.update({"checks": json.loads(json.dumps(results, default=int)), "complete": True})
    print(f"{out}: all checks passed, complete: true", flush=True)


# ---------------------------------------------------------------- previews

def start_type(ball, start):
    if start == (1, 1, 1):
        return "all"
    return "single_ball" if start[ball] else "single_empty"


def write_video(path, rgb, ep, title, fps):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    inv = {v: k for k, v in PHASES.items()}
    lifts = {l["onset_frame"]: l for l in ep["lifts"]}
    cur = None
    frames = []
    for t, frame in enumerate(rgb):
        cur = lifts.get(t, cur) if inv[int(ep["phase"][t])] in ("end_lift", "end_lower") else None
        img = Image.new("RGB", (448, 448 + 64), (0, 0, 0))
        img.paste(Image.fromarray(frame).resize((448, 448), Image.NEAREST), (0, 0))
        d = ImageDraw.Draw(img)
        d.text((4, 452), title, fill=(255, 255, 255))
        d.text((4, 468), f"t={t:3d} {inv[int(ep['phase'][t])]:<11s} a={ep['action'][t].tolist()} "
                         f"ball_slot={int(ep['ball_slot'][t])}", fill=(255, 255, 255))
        if cur is not None:
            d.text((4, 484), f"end lift {cur['k']}: slot {cur['slot']}  ball_here={cur['ball_here']}",
                   fill=(255, 220, 0) if cur["ball_here"] else (160, 160, 160))
        frames.append(np.asarray(img))
    imageio.mimwrite(path, frames, fps=fps, quality=8, macro_block_size=16)


def videos(cfg, episodes):
    out_dir = ROOT / cfg["video_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = []
    if cfg["split"] == "train":
        for n in range(int(cfg["max_swaps"]) + 1):
            for ti, typ in enumerate(("all", "single_ball", "single_empty")):
                L = (n + ti) % 3 + 1
                match = [i for i, (b, s, q, t) in enumerate(episodes) if len(q) == n and start_type(b, s) == typ]
                exact = [i for i in match if len(episodes[i][3]) == L]
                if exact or match:                      # a sampled list may lack a combination
                    picks.append((exact or match)[0])
    else:
        for n in (0, 5, 10, 20, 30):
            picks.append(next(i for i, (b, s, q, t) in enumerate(episodes) if len(q) == n))
    model, data, handles, renderer = renderer_for(cfg)
    from info_gathering.rendering import render_episode
    written = []
    try:
        for e in picks:
            b, s, q, t = episodes[e]
            ep = build_episode(cfg, b, s, q, t)
            rgb = render_episode(model, data, handles, ep, cfg, renderer=renderer)
            name = f"{cfg['split']}_ep{e:05d}_n{len(q):02d}_{start_type(b, s)}_L{len(t)}.mp4"
            title = (f"{cfg['split']} ep {e}: ball {b}, start {list(s)}, {len(q)} swaps "
                     f"{''.join(f'{a}{c} ' for a, c in q)[:40]}, ends {list(t)}")
            write_video(out_dir / name, rgb, ep, title, cfg["fps"])
            written.append(out_dir / name)
            print(f"  {out_dir / name}", flush=True)
    finally:
        renderer.close()
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "eval", "train_k"), required=True)
    ap.add_argument("--out", help="new store path (required unless --videos)")
    ap.add_argument("--config", default=None, help="default configs/shellgame/<split>.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes of the list")
    ap.add_argument("--compressor", choices=sorted(COMPRESSORS), default=None, help="override the config's")
    ap.add_argument("--max-swaps", type=int, default=None, help="override the config's max_swaps")
    ap.add_argument("--n-episodes", type=int, default=None,
                    help="train: draw this many tuples uniformly without replacement from the whole 0..max_swaps "
                         "space (override the config's n_episodes; default: every tuple)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true", help="only run the checks on an existing store")
    ap.add_argument("--videos", action="store_true", help="only write the preview MP4s")
    args = ap.parse_args()
    cfg, cfg_path = load_cfg(args)
    episodes = episode_list(cfg)
    if args.videos:
        videos(cfg, episodes)
        return
    if not args.out:
        ap.error("--out is required")
    if args.limit:
        episodes = episodes[:args.limit]
    t0 = time.time()
    if args.check:
        out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
        z = zarr.open_group(str(out), mode="r")
        cfg = json.loads(z.attrs["config"])
        limited = z.attrs.get("limit") is not None
        episodes = episode_list(cfg)[:z.attrs["limit"]] if limited else episode_list(cfg)
        pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    else:
        out, pool = generate(args, cfg, cfg_path, episodes)
        limited = args.limit is not None
    try:
        results = check_store(out, cfg, episodes, limited, pool)
    finally:
        pool.shutdown()
    results["wall_seconds_total"] = time.time() - t0
    mark_complete(out, results)


if __name__ == "__main__":
    main()
