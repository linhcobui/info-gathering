"""Generate the shell-game eval store v2 (docs/SHELLGAME_DATA.md sections 3 and 4).

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_eval_v2.py --out data/shellgame_eval_v2.zarr
    ... --limit N      only the first N episodes of the list (pilot); split-wide count checks are skipped
    ... --check        run the checks on an existing store (and mark it complete if they pass)
    ... --config configs/shellgame/fit3.yaml --out data/shellgame_fit3.zarr     the fit3 store (section 6)

5 cups (configs/shellgame5/eval.yaml, n_cups 5; docs/SHELLGAME5_DATA.md): same split 'eval_v2', same code, with
5 branches per episode (5-bit actions), counts 5, 50, then 64 per n (1,911), start split exactly half each per n
(start_split: balanced), the training reference = the four 5-cup training stores (train_reference), and the overlap
of every eval (ball_start, swap sequence) with each 5-cup training list (train_configs) recorded in attrs.

fit3 (split 'fit3'): same layout and checks, but the episodes are every (ball_start, 3-swap sequence) pair (81) x
both revealing starts ([1,1,1] and the ball's one-hot) = 162, all training prefixes (shellgame.fit3_episodes).

Episodes: unique (ball_start, swap sequence) pairs, all of them when there are <= 64 (n = 0, 1, 2), else 64 drawn
without replacement with the master seed; n = 0..30, 1,831 episodes. The start lift is noise: [1,1,1] or the
one-hot of the ball's slot (always shows the ball). Real context = settle + start lift + start lower + every swap,
ending on the last swap frame. Then three branches, one per cup, each exactly a training end lift (one-hot for
8 frames, [0,0,0] for 4); their real frames are stored in branches/.

Same renderer, render settings and compressor (Zstd level 22) as scripts/generate_shellgame.py, whose chunk
writer and helpers this reuses. `complete: true` only after every check passes:
  - counts: 3, 9, 27, then 64 per n; unique (ball, sequence) within n; every pair present for n <= 2;
    start action [1,1,1] or the ball's one-hot
  - labels: every stored array equals a rebuild from build_episode; exactly one ball_here per episode, = final_slot
  - context: ends at 14 + 6 n, on a swap frame (start_lower for n = 0); in the TRAINING store every first end lift
    starts on exactly that frame and its 12 actions are the branch's actions
  - ball pixels (224 px): none while every cup is down; the start lift shows the ball in its slot; at each branch's
    shown frames ball pixels in the lifted cup's columns iff ball_here, none elsewhere
  - detector (64 px, the loader's resize): correct on every one of the 3 E real-branch questions; exact find 1.0
  - replay: 20 random episodes rebuilt and re-rendered match (within the renderer's +-1 multisampling noise)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402

from generate_shellgame import (COMPRESSORS, REPLAY_MAX_ABS, REPLAY_MAX_FRAC, CheckFailed, _array,  # noqa: E402
                                ball_counts, provenance, renderer_for, require, write_chunk)
from info_gathering.shellgame import (PHASES, ShellgameEvalV2Recorder, ball_mask,  # noqa: E402
                                      branch_length, build_eval_v2_episode, context_length, decode_v2_index,
                                      eval_v2_episodes, fit3_episodes, n_cups_of, one_hot, read_v2_spec,
                                      slot_column_fracs, track_ball, v2_pair_count)

N_REPLAY = 20


def write_branch_chunk(path, e0, frames):
    """Write branches/rgb[e0:e0 + len] and read it back. Returns (e0, seconds, bytes)."""
    t0 = time.time()
    arr = _array(path, "r+")
    arr[e0:e0 + len(frames)] = frames
    sec = time.time() - t0
    if not np.array_equal(zarr.open_array(path, mode="r")[e0:e0 + len(frames)], frames):
        raise CheckFailed(f"branches/rgb chunk at episode {e0} does not read back bit for bit")
    return e0, sec, (Path(path) / f"{e0 // arr.chunks[0]}.0.0.0.0.0").stat().st_size


def branch_ball_counts(path, e0, e1, columns, threshold):
    """Ball pixels per (episode, branch, frame) in each slot's columns (.., n) and in the whole frame, 224 px."""
    frames = _array(path, "r")[e0:e1]
    mask = ball_mask(frames, threshold)
    per_slot = np.stack([mask[..., lo:hi].sum(axis=(-2, -1)) for lo, hi in columns], axis=-1)
    return e0, per_slot, mask.sum(axis=(-2, -1))


def slice_ep(part):
    return {"cup_xyz": part["cup_xyz"], "ball_xyz": part["ball_xyz"]}


def render_v2(model, data, handles, renderer, v, cfg):
    from info_gathering.rendering import render_episode

    ctx = render_episode(model, data, handles, slice_ep(v["context"]), cfg, renderer=renderer)
    br = np.stack([render_episode(model, data, handles, slice_ep(b), cfg, renderer=renderer) for b in v["branches"]])
    return ctx, br


# ---------------------------------------------------------------- generate

def generate(args, cfg, cfg_path, episodes):
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; this script never overwrites or appends to a store")
    out.parent.mkdir(parents=True, exist_ok=True)
    res, C, BC = int(cfg["resolution"]), int(cfg["chunk_frames"]), int(cfg["branch_chunk_episodes"])
    L = branch_length(cfg)
    total = int(sum(context_length(cfg, len(sp[2]), *sp[3:]) for sp in episodes))   # sp[3] = wait (eval-wait)
    E = len(episodes)
    print(f"{cfg['split']}: {E} episodes, {total} context frames + {E * n_cups_of(cfg) * L} branch frames -> {out}",
          flush=True)

    pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    model, data, handles, renderer = renderer_for(cfg)
    n_cups = n_cups_of(cfg)
    rec = ShellgameEvalV2Recorder(out, res, total, E, L, int(cfg["max_swaps"]), COMPRESSORS[cfg["compressor"]](),
                                  C, BC, n_cups=n_cups)
    det_cols = {"detector_slot_cols": slot_column_fracs(model, data, cfg)} if n_cups != 3 else {}
    rgb_path, br_path = str(out / "rgb"), str(out / "branches" / "rgb")
    buf = np.empty((C, res, res, 3), np.uint8)
    bbuf = np.empty((BC, n_cups_of(cfg), L, res, res, 3), np.uint8)
    filled, chunk_start, bfilled, bstart = 0, 0, 0, 0
    pending, stats = [], {"bytes": 0, "chunks": 0}
    t0 = time.time()

    def collect(block):
        while pending and (block or pending[0].done()):
            _, _, nbytes = pending.pop(0).result()
            stats["bytes"] += nbytes
            stats["chunks"] += 1

    def submit(fn, *a):
        pending.append(pool.submit(fn, *a))
        while len(pending) >= 2 * args.workers:
            collect(block=False)
            if len(pending) >= 2 * args.workers:
                pending[0].result()

    try:
        for i, spec in enumerate(episodes):
            v = build_eval_v2_episode(cfg, *spec)
            ctx, br = render_v2(model, data, handles, renderer, v, cfg)
            rec.add_episode(v)
            pos = 0
            while pos < len(ctx):
                take = min(C - filled, len(ctx) - pos)
                buf[filled:filled + take] = ctx[pos:pos + take]
                filled, pos = filled + take, pos + take
                if filled == C:
                    submit(write_chunk, rgb_path, chunk_start, buf.copy())
                    chunk_start, filled = chunk_start + C, 0
            bbuf[bfilled] = br
            bfilled += 1
            if bfilled == BC:
                submit(write_branch_chunk, br_path, bstart, bbuf.copy())
                bstart, bfilled = bstart + BC, 0
            if (i + 1) % 200 == 0 or i + 1 == E:
                collect(block=False)
                print(f"  {i + 1}/{E} episodes, {rec.frames} context frames, {time.time() - t0:.0f} s", flush=True)
        if filled:
            submit(write_chunk, rgb_path, chunk_start, buf[:filled].copy())
        if bfilled:
            submit(write_branch_chunk, br_path, bstart, bbuf[:bfilled].copy())
        collect(block=True)
    finally:
        renderer.close()
    wall = time.time() - t0
    rec.finalize({
        "split": cfg["split"], "config": json.dumps(cfg, sort_keys=True), "master_seed": int(cfg["seed"]),
        "resolution": res, "fps": cfg["fps"], "compressor": cfg["compressor"],
        "compressor_repr": repr(COMPRESSORS[cfg["compressor"]]()), "limit": args.limit,
        "frame_counts": {k: int(cfg[f"{k}_frames"]) for k in
                         ("settle", "lift_up", "lift_shown", "lift_down", "swap", "tail")},
        "action_bits": ("one per slot, left to right; [1,1,1] lifts all" if n_cups == 3 else
                        f"one per slot, left to right ({n_cups} bits); all ones lifts all"),
        "context": "settle + start lift + start lower + all swaps; ends on the last swap frame (start_lower for "
                   "n = 0); a training episode's first end lift starts on the next frame",
        "branches": ("branch s = frames [context_len, context_len + 12) of build_episode(..., end_lifts=(s,)): "
                     "one-hot of s for 8 frames (4 up + 4 shown), [0,0,0] for 4 (down); axes (episode, slot, frame)"
                     if n_cups == 3 else
                     f"one branch per cup ({n_cups}); branch s = frames [context_len, context_len + 12) of "
                     f"build_episode(..., end_lifts=(s,)): one-hot of s for 8 frames (4 up + 4 shown), zeros for 4 "
                     f"(down); axes (episode, slot, frame)"),
        **({"n_cups": n_cups, "start_split": cfg.get("start_split", "coin")} if n_cups != 3 else {}), **det_cols,
        "swap_pairs": "slot pairs (a < b), padded with -1",
        "generator": "scripts/generate_shellgame_eval_v2.py",
        "generation_seconds": wall, "egl_device": os.environ["MUJOCO_EGL_DEVICE_ID"], **provenance(cfg_path)})
    nbf = E * n_cups * L
    print(f"wrote {total} context + {nbf} branch frames in {wall:.0f} s; {stats['chunks']} chunks, "
          f"{stats['bytes'] / 1e9:.3f} GB = {stats['bytes'] / (total + nbf) / 1e3:.2f} KB/frame", flush=True)
    return out, pool, stats


# ---------------------------------------------------------------- checks

def train_overlap(stored, train_configs):
    """Per training config: how many eval episodes' (ball_start, swap sequence) appear in that training list, and how
    many with the same start action too; by eval swap count (only counts with any overlap are listed)."""
    from generate_shellgame import episode_list
    from info_gathering.shellgame import pair_count

    out = {}
    for path in train_configs:
        tcfg = yaml.safe_load(open(ROOT / path))
        train = episode_list(tcfg)
        pairs = {(b, tuple(q)) for b, _, q, _ in train}
        triples = {(b, tuple(s), tuple(q)) for b, s, q, _ in train}
        by_n, by_n_start = {}, {}
        for b, s, q in stored:
            if (b, tuple(q)) in pairs:
                by_n[len(q)] = by_n.get(len(q), 0) + 1
            if (b, tuple(s), tuple(q)) in triples:
                by_n_start[len(q)] = by_n_start.get(len(q), 0) + 1
        k = tcfg.get("swaps")
        out[Path(path).stem] = {"config": path, "train_episodes": len(train), "swaps": k,
                                "train_pairs_of_space": [len(pairs), pair_count(int(k), n_cups_of(tcfg))] if k is not None else None,
                                "eval_pairs_in_train": int(sum(by_n.values())), "by_n": by_n,
                                "eval_with_start_in_train": int(sum(by_n_start.values())), "by_n_with_start": by_n_start}
    return out


def check_store(out, cfg, episodes, limited, pool):
    z = zarr.open_group(str(out), mode="r")
    E, max_n, per_n_cfg = len(episodes), int(cfg["max_swaps"]), int(cfg.get("per_n", 0))
    L, up, shown = branch_length(cfg), int(cfg["lift_up_frames"]), int(cfg["lift_shown_frames"])
    nc = n_cups_of(cfg)
    slots = tuple(range(nc))
    results = {"n_cups": nc}
    print("checks:", flush=True)
    require(z["action"].shape[1:] == (nc,) and z["start_action"].shape[1:] == (nc,)
            and z["branches"]["rgb"].shape[1] == nc and int(z.attrs.get("n_cups", 3)) == nc,
            f"{nc}-bit actions, {nc} branches per episode, attrs n_cups = {nc}")

    stored = [read_v2_spec(z, e) for e in range(len(z["episode_ends"]))]
    require(stored == [(b, tuple(s), tuple(map(tuple, q))) for b, s, q in episodes],
            f"{E} stored episodes are the planned list, in order")
    n_of = np.array([len(q) for _, _, q in stored])
    require((z["n_swaps"][:] == n_of).all(), "n_swaps matches swap_pairs")
    per_n = {int(n): int((n_of == n).sum()) for n in np.unique(n_of)}
    results["per_n"] = per_n
    keys = [(b, q) for b, _, q in stored]
    if cfg["split"] != "fit3":      # fit3 has each pair twice (once per start); checked below
        dupes = [n for n in per_n if len({k for k in keys if len(k[1]) == n}) != per_n[n]]
        require(not dupes, f"(ball_start, swap sequence) unique within each n (duplicates at n = {dupes})")
    if cfg["split"] == "fit3":
        dupes = [k for k, c in __import__("collections").Counter(keys).items() if c != 2]
        require(not dupes, "fit3: every (ball_start, swap sequence) pair appears exactly twice")
        starts_of = {}
        for b, s, q in stored:
            starts_of.setdefault((b, q), set()).add(s)
        require(all(v == {(1, 1, 1), one_hot(b)} for (b, _), v in starts_of.items()),
                "fit3: each pair once with [1,1,1] and once with the ball's one-hot start")
        if not limited:
            n = int(cfg["fit_swaps"])
            require(per_n == {n: 2 * v2_pair_count(n)} and E == 162, f"fit3: {2 * v2_pair_count(n)} episodes, "
                                                                      f"all with {n} swaps")
            require(set(keys) == {decode_v2_index(n, i) for i in range(v2_pair_count(n))},
                    f"fit3: all {v2_pair_count(n)} (ball_start, {n}-swap sequence) pairs present")
    elif not limited:
        want = {n: min(per_n_cfg, v2_pair_count(n, nc)) for n in range(max_n + 1)}
        small = [want[n] for n in range(max_n + 1) if want[n] < per_n_cfg]
        require(per_n == want, f"per-n counts {', '.join(map(str, small))}, then {per_n_cfg} per n up to n = {max_n}")
        require(E == sum(want.values()), f"{sum(want.values()):,} episodes")
        for n in range(max_n + 1):
            if v2_pair_count(n, nc) <= per_n_cfg:
                full = {decode_v2_index(n, i, nc) for i in range(v2_pair_count(n, nc))}
                require({k for k in keys if len(k[1]) == n} == full, f"n = {n}: all {len(full)} pairs present")
    all_up = (1,) * nc
    starts_ok = all(s == all_up or s == one_hot(b, nc) for b, s, _ in stored)
    require(starts_ok, "start action is all ones or the one-hot of the ball's start slot")
    require((z["start_shown"][:] == 1).all(), "start_shown is 1 for every episode")
    results["start_all"] = int(sum(s == all_up for _, s, _ in stored))
    results["start_single"] = E - results["start_all"]
    if cfg.get("start_split") == "balanced":
        bad_n = [n for n in per_n if abs(sum(s == all_up for _, s, q in stored if len(q) == n) * 2 - per_n[n]) > 1]
        require(not bad_n, f"start split exactly half lift-all / half the ball's cup within every n "
                           f"({results['start_all']} / {results['start_single']})")

    # labels: rebuild every episode
    rebuilt = [build_eval_v2_episode(cfg, *s) for s in stored]
    for key in ("action", "phase", "ball_slot"):
        require(np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in rebuilt])),
                f"per-frame context {key} rebuilds")
    ctx_len = np.array([v["context_len"] for v in rebuilt])
    require(np.array_equal(z["episode_ends"][:], np.cumsum(ctx_len)), "episode_ends rebuild")
    require(np.array_equal(z["context_len"][:], ctx_len), "context_len rebuilds")
    final = np.array([v["final_slot"] for v in rebuilt])
    require(np.array_equal(z["final_slot"][:], final), "final_slot rebuilds")
    require(all(f == track_ball(b, q) for f, (b, _, q) in zip(final, stored)), "final_slot = ball tracked through swaps")
    for key in ("action", "phase", "ball_slot", "ball_here", "slot"):
        want = np.stack([np.stack([np.asarray(b[key]) for b in v["branches"]]) for v in rebuilt])
        require(np.array_equal(z["branches"][key][:], want), f"branches/{key} rebuilds")
    here = z["branches"]["ball_here"][:]
    require((here.sum(1) == 1).all() and (here.argmax(1) == z["final_slot"][:]).all(),
            "exactly one ball_here per episode, at final_slot")
    ba = z["branches"]["action"][:]
    want_a = np.zeros((nc, L, nc), np.uint8)
    for s in slots:
        want_a[s, :up + shown, s] = 1
    require((ba == want_a).all(), f"branch actions: one-hot of the cup for {up + shown} frames, then "
                                  f"zeros for {L - up - shown}")
    require((z["branches"]["phase"][:][:, :, :up + shown] == PHASES["end_lift"]).all()
            and (z["branches"]["phase"][:][:, :, up + shown:] == PHASES["end_lower"]).all(),
            "branch phases: end_lift then end_lower")

    # context ends where specified, and matches the training layout
    require(all(c == context_length(cfg, len(q)) == 14 + 6 * len(q) for c, (_, _, q) in zip(ctx_len, stored)),
            "context_len = settle + start lift + start lower + 6 n = 14 + 6 n")
    ends = z["episode_ends"][:]
    last_phase = z["phase"][:][ends - 1]
    want_last = np.where(n_of > 0, PHASES["swap"], PHASES["start_lower"])
    require((last_phase == want_last).all(), "the context's last frame is the last swap frame (start_lower for n = 0)")
    refs = cfg.get("train_reference", "data/shellgame_train.zarr")
    for ref in ([refs] if isinstance(refs, str) else refs):
        tr = zarr.open_group(str(ROOT / ref), mode="r")
        require(bool(tr.attrs.get("complete")) and int(tr.attrs.get("n_cups", 3)) == nc,
                f"training store {ref}: complete, {nc} cups")
        lifts = {k: tr["lifts"][k][:] for k in ("episode", "k", "slot", "onset_frame")}
        tr_ends = tr["episode_ends"][:]
        tr_starts = np.concatenate([[0], tr_ends[:-1]])
        tr_n = tr["n_swaps"][:]
        first = lifts["k"] == 1
        e1, o1, s1 = lifts["episode"][first], lifts["onset_frame"][first], lifts["slot"][first]
        require(len(e1) == len(tr_ends) and np.array_equal(o1, 14 + 6 * tr_n[e1].astype(np.int64)),
                f"{ref}: every first end lift ({len(e1)}) starts on frame 14 + 6 n, right after the context")
        tr_phase, tr_action = tr["phase"][:], tr["action"][:]
        g = tr_starts[e1] + o1
        require((tr_phase[g - 1] == np.where(tr_n[e1] > 0, PHASES["swap"], PHASES["start_lower"])).all()
                and (tr_phase[g] == PHASES["end_lift"]).all(),
                f"{ref}: the frame before the first end lift is a swap (start_lower for n = 0); no idle frames")
        tr_branch = np.stack([tr_action[g + j] for j in range(L)], axis=1)                 # (episodes, L, n)
        require((tr_branch == want_a[s1]).all(), f"{ref}: the first end lift's 12 actions equal the branch's")
    results["context_len_range"] = [int(ctx_len.min()), int(ctx_len.max())]
    if cfg.get("train_configs"):
        results["train_overlap"] = train_overlap(stored, cfg["train_configs"])
        for name, ov in results["train_overlap"].items():
            print(f"  overlap with {name}: {ov}", flush=True)

    # ball pixels at 224 px
    from info_gathering.shellgame import slot_columns
    model, data, handles, renderer = renderer_for(cfg)
    columns = slot_columns(model, data, cfg)
    results["slot_columns"] = columns
    thr, mn = int(cfg["ball_threshold"]), int(cfg["ball_min_pixels"])
    N, C = z["rgb"].shape[0], int(cfg["chunk_frames"])
    per_slot, total = np.zeros((N, nc), np.int64), np.zeros(N, np.int64)
    for f in [pool.submit(ball_counts, str(out / "rgb"), s, min(s + C, N), columns, thr) for s in range(0, N, C)]:
        s, ps, tot, _ = f.result()
        per_slot[s:s + len(tot)], total[s:s + len(tot)] = ps, tot
    phase = z["phase"][:]
    down = np.isin(phase, [PHASES["settle"], PHASES["swap"]])
    require(total[down].max() == 0, "context: no ball pixels while every cup is down (settle, swaps)")
    starts = np.concatenate([[0], ends[:-1]])
    bad = []
    for e, (b, s, _) in enumerate(stored):
        f = starts[e] + int(cfg["settle_frames"]) + up + np.arange(shown)
        lifted = [k for k in range(nc) if s[k]]
        inside = per_slot[f][:, lifted].sum(1)
        if per_slot[f][:, b].min() < mn or (total[f] - inside).max() > 0:
            bad.append((e, "start", per_slot[f].tolist()))
    BC = int(z["branches"]["rgb"].chunks[0])
    bps, btot = np.zeros((E, nc, L, nc), np.int64), np.zeros((E, nc, L), np.int64)
    for f in [pool.submit(branch_ball_counts, str(out / "branches" / "rgb"), s, min(s + BC, E), columns, thr)
              for s in range(0, E, BC)]:
        s, ps, tot = f.result()
        bps[s:s + len(tot)], btot[s:s + len(tot)] = ps, tot
    sh = slice(up, up + shown)
    pmin, amax = [], []
    for e in range(E):
        for s in slots:
            inside, stray = bps[e, s, sh, s], btot[e, s, sh] - bps[e, s, sh, s]
            if here[e, s]:
                pmin.append(int(inside.min()))
            else:
                amax.append(int(inside.max()))
            if (here[e, s] and inside.min() < mn) or (not here[e, s] and inside.max() > 0) or stray.max() > 0:
                bad.append((e, f"branch {s}", inside.tolist(), stray.tolist()))
    results["ball_pixels_224"] = {"branch_present_min": min(pmin), "branch_absent_max": max(amax),
                                  "context_cups_down_max": int(total[down].max())}
    print(f"  ball pixels 224: {results['ball_pixels_224']}", flush=True)
    require(not bad, f"224 px: start lifts show the ball; each branch's shown frames have ball pixels in the "
                     f"lifted cup's columns iff ball_here, none elsewhere ({nc * E} branches); first: {bad[:5]}")

    # detector at 64 px (the Dreamer loader's resize) on the real branches
    import torch
    from info_gathering.dataset_shellgame import load_branch_frames
    from info_gathering.shellgame_score import DETECTOR, detect_branches, exact_find, f1_from_counts, store_slot_cols

    real = load_branch_frames(out, 64)
    cols = store_slot_cols(z.attrs)
    results["detector_slot_cols"] = [list(c) for c in cols]
    px = np.concatenate([detect_branches(torch.from_numpy(real[i:i + 256]).float() / 255.0, up, shown,
                                         cols=cols).numpy() for i in range(0, len(real), 256)])
    pred = px >= DETECTOR["min_pixels"]
    lab = here.astype(bool)
    correct = int((pred == lab).sum())
    results["detector_64px"] = {
        "questions": int(pred.size), "correct": correct, "accuracy": correct / pred.size,
        "f1": float(f1_from_counts((pred & lab).sum(), (pred & ~lab).sum(), (~pred & lab).sum())),
        "exact_find": float(exact_find(pred, lab).mean()),
        "ball_min_mean_pixels": float(px[lab].min()), "empty_max_mean_pixels": float(px[~lab].max()),
        "detector": DETECTOR}
    print(f"  detector 64 px: {results['detector_64px']}", flush=True)
    require(correct == pred.size, f"detector on the real branches at 64 px: {correct}/{pred.size} questions correct")

    # replay
    rng = np.random.default_rng(12345)
    picks = sorted(rng.choice(E, size=min(N_REPLAY, E), replace=False).tolist())
    rep = {"episodes": picks, "bit_identical": 0, "max_abs_diff": 0, "max_frac_pixels_differing": 0.0}
    try:
        for e in picks:
            ctx, br = render_v2(model, data, handles, renderer, build_eval_v2_episode(cfg, *stored[e]), cfg)
            for new, old in ((ctx, z["rgb"][starts[e]:ends[e]]), (br, z["branches"]["rgb"][e])):
                if new.shape != old.shape:
                    raise CheckFailed(f"episode {e}: replay shape {new.shape}, store {old.shape}")
                diff = np.abs(new.astype(np.int16) - old)
                frac = float((diff.max(-1) > 0).reshape(-1, *diff.shape[-3:-1]).mean(axis=(1, 2)).max())
                rep["max_abs_diff"] = max(rep["max_abs_diff"], int(diff.max()))
                rep["max_frac_pixels_differing"] = max(rep["max_frac_pixels_differing"], frac)
            rep["bit_identical"] += int(np.array_equal(ctx, z["rgb"][starts[e]:ends[e]])
                                        and np.array_equal(br, z["branches"]["rgb"][e]))
    finally:
        renderer.close()
    print(f"  replay: {rep}", flush=True)
    require(rep["max_abs_diff"] <= REPLAY_MAX_ABS and rep["max_frac_pixels_differing"] <= REPLAY_MAX_FRAC,
            f"replay: {len(picks)} episodes (context + {nc} branches) re-rendered match within +-{REPLAY_MAX_ABS} on "
            f"<= {REPLAY_MAX_FRAC:.0%} of any frame ({rep['bit_identical']}/{len(picks)} bit identical)")
    results["replay"] = rep
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "shellgame" / "eval_v2.yaml"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if cfg["split"] not in ("eval_v2", "fit3"):
        raise SystemExit(f"{args.config} is not an eval_v2 or fit3 config")
    if cfg["split"] == "fit3":
        episodes = fit3_episodes(int(cfg["fit_swaps"]))
    else:
        episodes = eval_v2_episodes(int(cfg["seed"]), int(cfg["per_n"]), int(cfg["max_swaps"]), n_cups_of(cfg),
                                    cfg.get("start_split", "coin"))
    t0 = time.time()
    if args.check:
        out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
        z = zarr.open_group(str(out), mode="r")
        cfg = json.loads(z.attrs["config"])
        limit = z.attrs.get("limit")
        episodes = episodes[:limit] if limit else episodes
        pool, stats = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")), None
    else:
        episodes = episodes[:args.limit] if args.limit else episodes
        out, pool, stats = generate(args, cfg, args.config, episodes)
        limit = args.limit
    try:
        results = check_store(out, cfg, episodes, bool(limit), pool)
    finally:
        pool.shutdown()
    results["wall_seconds_total"] = time.time() - t0
    if stats:
        results["rgb_chunk_bytes"] = stats["bytes"]
    z = zarr.open_group(str(out), mode="r+")
    z.attrs.update({"checks": json.loads(json.dumps(results, default=int)), "complete": True})
    print(f"{out}: all checks passed, complete: true", flush=True)


if __name__ == "__main__":
    main()
