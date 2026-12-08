"""Generate the shell-game inference store (docs/SHELLGAME_DATA.md section 7): the ball is never shown at the start.

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_infer.py --out data/shellgame_infer.zarr
    ... --check        run the checks on an existing store (and mark it complete if they pass)

Every episode: settle, a start lift of ONE cup that does not hold the ball (one-hot, empty), start lower, n swaps
(n = 0..3). The eliminated cup is tracked through the swaps (elim_slot).

  A  (a/ group, 240 episodes: every (ball_start, elim_start != ball_start, sequence), 6, 18, 54, 162 per n)
     context = settle + start lift + start lower + swaps, ending on the last swap frame (as eval v2); three
     single-cup branches, stored real frames in a/branches/ (E_A, 3, 12, ...).
  B  (root, 480 episodes: every A episode x the 2 end slots != elim_slot, 12, 36, 108, 324 per n)
     context continues with ONE real end lift of end_slot (12 frames, a training end lift) and ends on its last
     frame; two branches, the slots not just lifted (elim_slot and the remaining one), real frames in branches/
     (E_B, 2, 12, ...). case "seen" (end lift shows the ball) or "inferred" (it is empty: ball under the remaining
     slot); half each by construction.
A's context is a prefix of B's: A episode a cuts B episode a/episode[a] = 2a at a_context_len = 14 + 6 n (B episodes
2a and 2a + 1 share it). Only B's context frames are stored.

Same renderer, render settings and compressor (Zstd level 22) as the other shell-game stores. `complete: true` only
after every check passes (listed in check_store).
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import Counter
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

from generate_shellgame import (COMPRESSORS, REPLAY_MAX_ABS, REPLAY_MAX_FRAC, CheckFailed, ball_counts,  # noqa: E402
                                provenance, renderer_for, require, write_chunk)
from generate_shellgame_eval_v2 import branch_ball_counts, slice_ep, write_branch_chunk  # noqa: E402
from info_gathering.shellgame import (CASES, PHASES, SLOT_PAIRS, ShellgameInferRecorder, branch_length,  # noqa: E402
                                      build_infer_a_episode, build_infer_episode, context_length, infer_a_episodes,
                                      infer_b_episodes, one_hot, read_infer_spec, track_ball, train_episodes)

N_REPLAY_B, N_REPLAY_A = 20, 10
WANT_A = {0: 6, 1: 18, 2: 54, 3: 162}
WANT_B = {0: 12, 1: 36, 2: 108, 3: 324}


def render_parts(model, data, handles, renderer, cfg, context=None, branches=()):
    from info_gathering.rendering import render_episode

    ctx = None if context is None else render_episode(model, data, handles, slice_ep(context), cfg, renderer=renderer)
    br = np.stack([render_episode(model, data, handles, slice_ep(b), cfg, renderer=renderer) for b in branches])
    return ctx, br


def plan(cfg):
    a_eps, b_eps = infer_a_episodes(int(cfg["max_swaps"])), infer_b_episodes(int(cfg["max_swaps"]))
    if any(b_eps[2 * a + j][:3] != a_eps[a] for a in range(len(a_eps)) for j in (0, 1)):
        raise AssertionError("B episodes 2a, 2a + 1 must extend A episode a")
    return a_eps, b_eps


# ---------------------------------------------------------------- generate

class ChunkWriter:
    """Buffer items (frames or episodes) for one preallocated array and submit whole chunks to the pool."""

    def __init__(self, submit, fn, path, shape, chunk):
        self.submit, self.fn, self.path, self.chunk = submit, fn, path, chunk
        self.buf = np.empty((chunk, *shape), np.uint8)
        self.filled, self.start = 0, 0

    def add(self, items):
        pos = 0
        while pos < len(items):
            take = min(self.chunk - self.filled, len(items) - pos)
            self.buf[self.filled:self.filled + take] = items[pos:pos + take]
            self.filled, pos = self.filled + take, pos + take
            if self.filled == self.chunk:
                self.submit(self.fn, self.path, self.start, self.buf.copy())
                self.start, self.filled = self.start + self.chunk, 0

    def flush(self):
        if self.filled:
            self.submit(self.fn, self.path, self.start, self.buf[:self.filled].copy())
            self.start, self.filled = self.start + self.filled, 0


def generate(args, cfg, cfg_path, a_eps, b_eps):
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; this script never overwrites or appends to a store")
    out.parent.mkdir(parents=True, exist_ok=True)
    res, C, BC = int(cfg["resolution"]), int(cfg["chunk_frames"]), int(cfg["branch_chunk_episodes"])
    L = branch_length(cfg)
    total = int(sum(context_length(cfg, len(q)) + L for _, _, q, _ in b_eps))
    Ea, Eb = len(a_eps), len(b_eps)
    print(f"infer: {Eb} B episodes ({total} context frames + {Eb * 2 * L} branch frames), {Ea} A episodes "
          f"({Ea * 3 * L} branch frames) -> {out}", flush=True)

    pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    model, data, handles, renderer = renderer_for(cfg)
    rec = ShellgameInferRecorder(out, res, total, Eb, Ea, L, int(cfg["max_swaps"]), COMPRESSORS[cfg["compressor"]](),
                                 C, BC)
    pending, stats = [], {"bytes": 0, "chunks": 0}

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

    w_ctx = ChunkWriter(submit, write_chunk, str(out / "rgb"), (res, res, 3), C)
    w_b = ChunkWriter(submit, write_branch_chunk, str(out / "branches" / "rgb"), (2, L, res, res, 3), BC)
    w_a = ChunkWriter(submit, write_branch_chunk, str(out / "a" / "branches" / "rgb"), (3, L, res, res, 3), BC)
    t0 = time.time()
    try:
        for a, spec in enumerate(a_eps):
            va = build_infer_a_episode(cfg, *spec)
            _, br = render_parts(model, data, handles, renderer, cfg, branches=va["branches"])
            rec.add_a(va, 2 * a)
            w_a.add(br[None])
            for j in (0, 1):
                vb = build_infer_episode(cfg, *b_eps[2 * a + j])
                if not all(np.array_equal(vb["context"][k][:va["context_len"]], va["context"][k])
                           for k in va["context"]):
                    raise CheckFailed(f"A episode {a}: its context is not a prefix of B episode {2 * a + j}'s")
                ctx, bbr = render_parts(model, data, handles, renderer, cfg, vb["context"], vb["branches"])
                rec.add_b(vb, a)
                w_ctx.add(ctx)
                w_b.add(bbr[None])
            if (a + 1) % 40 == 0 or a + 1 == Ea:
                collect(block=False)
                print(f"  {a + 1}/{Ea} A episodes, {rec.frames} context frames, {time.time() - t0:.0f} s", flush=True)
        for w in (w_ctx, w_b, w_a):
            w.flush()
        collect(block=True)
    finally:
        renderer.close()
    wall = time.time() - t0
    rec.finalize({
        "split": "infer", "config": json.dumps(cfg, sort_keys=True), "master_seed": int(cfg["seed"]),
        "resolution": res, "fps": cfg["fps"], "compressor": cfg["compressor"],
        "compressor_repr": repr(COMPRESSORS[cfg["compressor"]]()),
        "frame_counts": {k: int(cfg[f"{k}_frames"]) for k in
                         ("settle", "lift_up", "lift_shown", "lift_down", "swap", "tail")},
        "action_bits": "one per slot, left to right",
        "start": "one-hot lift of elim_start_slot, a cup that does not hold the ball (start_shown 0)",
        "context": "B (root): settle + start lift + start lower + all swaps + ONE real end lift of end_slot (12 frames);"
                   " ends on that end lift's last frame (a training episode's second end lift starts on the next "
                   "frame). A (a/): the first a_context_len = 14 + 6 n frames of B episode a/episode (= 2a)",
        "branches": "B: branch j = frames [context_len, context_len + 12) of build_episode(..., end_lifts=(end_slot, "
                    "slot_j)), slots = the two != end_slot ascending; A: as eval v2 (slot s = branch s)",
        "cases": "case 0 inferred (end lift empty: ball under the remaining slot), 1 seen (end lift shows the ball)",
        "swap_pairs": "slot pairs (a < b), padded with -1",
        "generator": "scripts/generate_shellgame_infer.py",
        "generation_seconds": wall, "egl_device": os.environ["MUJOCO_EGL_DEVICE_ID"], **provenance(cfg_path)})
    nb = total + Eb * 2 * L + Ea * 3 * L
    print(f"wrote {nb} frames in {wall:.0f} s; {stats['chunks']} chunks, {stats['bytes'] / 1e9:.3f} GB = "
          f"{stats['bytes'] / nb / 1e3:.2f} KB/frame", flush=True)
    return out, pool, stats


# ---------------------------------------------------------------- checks

def lift_actions(slot, L, on):
    a = np.zeros((L, 3), np.uint8)
    a[:on, slot] = 1
    return a


def check_store(out, cfg, a_eps, b_eps, pool):
    z = zarr.open_group(str(out), mode="r")
    za = z["a"]
    Ea, Eb = len(a_eps), len(b_eps)
    L, up, shown = branch_length(cfg), int(cfg["lift_up_frames"]), int(cfg["lift_shown_frames"])
    on = up + shown
    results = {}
    print("checks:", flush=True)

    # ---- counts, order, uniqueness, completeness
    stored_b = [read_infer_spec(z, e) for e in range(len(z["episode_ends"]))]
    require(stored_b == [(b, el, tuple(map(tuple, q)), s) for b, el, q, s in b_eps], f"{Eb} B episodes are the planned list, in order")
    na = int(za["episode"].shape[0])
    stored_a = [(int(za["ball_start"][a]), int(za["elim_start_slot"][a]),
                 tuple((int(x), int(y)) for x, y in za["swap_pairs"][a][:int(za["n_swaps"][a])])) for a in range(na)]
    require(stored_a == [(b, el, tuple(map(tuple, q))) for b, el, q in a_eps], f"{Ea} A episodes are the planned list, in order")
    per_a = dict(sorted(Counter(len(q) for _, _, q in stored_a).items()))
    per_b = dict(sorted(Counter(len(q) for _, _, q, _ in stored_b).items()))
    results["per_n_a"], results["per_n_b"] = per_a, per_b
    require(per_a == WANT_A and Ea == 240, f"A: {per_a} per n (6, 18, 54, 162; 240)")
    require(per_b == WANT_B and Eb == 480, f"B: {per_b} per n (12, 36, 108, 324; 480)")
    require(len(set(stored_a)) == Ea and len(set(stored_b)) == Eb, "A and B episodes are unique")
    full_a = {(b, el, q) for n in range(4) for q in itertools.product(SLOT_PAIRS, repeat=n)
              for b in range(3) for el in range(3) if el != b}
    require(set(stored_a) == full_a, f"A: every (ball_start, elim_start != ball, sequence) present ({len(full_a)})")
    full_b = {(b, el, q, s) for b, el, q in full_a for s in range(3) if s != track_ball(el, q)}
    require(set(stored_b) == full_b, f"B: every (A episode, end slot != elim_slot) present ({len(full_b)})")
    require(np.array_equal(za["episode"][:], 2 * np.arange(Ea)) and np.array_equal(z["a_episode"][:], np.arange(Eb) // 2)
            and all(stored_b[2 * a + j][:3] == stored_a[a] for a in range(Ea) for j in (0, 1)),
            "a/episode = 2a; B episodes 2a and 2a + 1 extend A episode a")

    # ---- the start lift: one cup, empty, never at the ball
    sa_b, sa_a = z["start_action"][:], za["start_action"][:]
    ok = all(tuple(sa_b[e]) == one_hot(el) and el != b for e, (b, el, _, _) in enumerate(stored_b)) and \
        all(tuple(sa_a[a]) == one_hot(el) and el != b for a, (b, el, _) in enumerate(stored_a))
    require(ok, "start action = one-hot of elim_start_slot != ball_start, in every A and B episode")
    require((z["start_shown"][:] == 0).all() and (za["start_shown"][:] == 0).all(), "start_shown is 0 everywhere")

    # ---- labels rebuild from build_episode (through build_infer_episode / build_infer_a_episode)
    vb = [build_infer_episode(cfg, *s) for s in stored_b]
    va = [build_infer_a_episode(cfg, *s) for s in stored_a]
    for key in ("action", "phase", "ball_slot"):
        require(np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in vb])), f"B context {key} rebuilds")
    clen = np.array([v["context_len"] for v in vb])
    require(np.array_equal(z["episode_ends"][:], np.cumsum(clen)) and np.array_equal(z["context_len"][:], clen),
            "episode_ends and context_len rebuild")
    for key in ("a_context_len", "ball_start", "elim_start_slot", "elim_slot", "final_slot", "end_slot", "end_ball",
                "case"):
        require(np.array_equal(z[key][:], np.array([v[key] for v in vb])), f"B {key} rebuilds")
    for key in ("context_len", "ball_start", "elim_start_slot", "elim_slot", "final_slot"):
        require(np.array_equal(za[key][:], np.array([v[key] for v in va])), f"A {key} rebuilds")
    for g, vs, nb in ((z["branches"], vb, 2), (za["branches"], va, 3)):
        for key in ("action", "phase", "ball_slot", "ball_here", "slot"):
            want = np.stack([np.stack([np.asarray(b[key]) for b in v["branches"]]) for v in vs])
            require(np.array_equal(g[key][:], want), f"{g.path}/{key} rebuilds ({nb} branches)")
    for a, v in enumerate(va):
        e = 2 * a
        for key in ("action", "phase", "ball_slot"):
            if not np.array_equal(vb[e]["context"][key][:v["context_len"]], v["context"][key]):
                raise CheckFailed(f"A episode {a}: context {key} is not the prefix of B episode {e}")
    print("  ok  every A context = the first a_context_len frames of its B episodes' context (actions, phases, "
          "labels, poses checked at build)", flush=True)

    # ---- elimination labels, cases
    elim, final, end, endb, case = (z[k][:].astype(int) for k in ("elim_slot", "final_slot", "end_slot", "end_ball", "case"))
    n_b = z["n_swaps"][:].astype(int)
    require(all(elim[e] == track_ball(el, q) and final[e] == track_ball(b, q) for e, (b, el, q, _) in enumerate(stored_b)),
            "elim_slot / final_slot = the start slots tracked through the swaps")
    require((elim != final).all() and (end != elim).all(), "the eliminated cup never holds the ball; the end lift "
                                                           "is never of the eliminated cup")
    require(np.array_equal(endb, (end == final).astype(int)) and np.array_equal(case, np.where(endb == 1, CASES["seen"],
                                                                                                CASES["inferred"])),
            "end_ball = (end_slot == final_slot); case seen iff end_ball")
    split = {int(n): (int(((n_b == n) & (case == 0)).sum()), int(((n_b == n) & (case == 1)).sum())) for n in range(4)}
    results["inferred_seen_per_n"] = split
    require(all(i == s == WANT_B[n] // 2 for n, (i, s) in split.items()), f"half inferred, half seen per n: {split}")
    bslot, bhere = z["branches"]["slot"][:].astype(int), z["branches"]["ball_here"][:].astype(int)
    require(all(sorted(bslot[e]) == [s for s in range(3) if s != end[e]] and elim[e] in bslot[e] for e in range(Eb)),
            "B branches = the two slots != end_slot (ascending), one of them elim_slot")
    require((bhere == (bslot == final[:, None])).all() and (bhere.sum(1) == (case == 0)).all()
            and (bhere[bslot == elim[:, None]] == 0).all(),
            "B ball_here: inferred -> the remaining slot only; seen -> none; elim_slot never")
    ahere = za["branches"]["ball_here"][:].astype(int)
    require((ahere.sum(1) == 1).all() and (ahere.argmax(1) == za["final_slot"][:]).all()
            and (ahere[np.arange(Ea), za["elim_slot"][:].astype(int)] == 0).all(),
            "A ball_here: exactly one, at final_slot, never at elim_slot")

    # ---- branch construction and the context end, against the training store
    for g, nb in ((z["branches"], 2), (za["branches"], 3)):
        act, sl, ph = g["action"][:], g["slot"][:].astype(int), g["phase"][:]
        require(all((act[e, j] == lift_actions(sl[e, j], L, on)).all() for e in range(len(act)) for j in range(nb))
                and (ph[:, :, :on] == PHASES["end_lift"]).all() and (ph[:, :, on:] == PHASES["end_lower"]).all(),
                f"{g.path}: one-hot of the branch's slot for {on} frames then [0,0,0] for {L - on}; end_lift/end_lower")
    alen = za["context_len"][:].astype(int)
    n_a = za["n_swaps"][:].astype(int)
    require(np.array_equal(alen, 14 + 6 * n_a) and np.array_equal(z["a_context_len"][:], 14 + 6 * n_b)
            and np.array_equal(clen, 26 + 6 * n_b), "A context = 14 + 6 n frames, B context = 26 + 6 n frames")
    ends = z["episode_ends"][:]
    starts = np.concatenate([[0], ends[:-1]])
    phase, action = z["phase"][:], z["action"][:]
    require((phase[ends - 1] == PHASES["end_lower"]).all(), "B context's last frame is the end lift's last (end_lower)")
    last_a = phase[starts[2 * np.arange(Ea)] + alen - 1]
    require((last_a == np.where(n_a > 0, PHASES["swap"], PHASES["start_lower"])).all(),
            "A context's last frame is the last swap frame (start_lower for n = 0)")
    g0 = starts + 14 + 6 * n_b
    require(all((action[g0[e]:g0[e] + L] == lift_actions(end[e], L, on)).all() for e in range(Eb))
            and (phase[g0[:, None] + np.arange(on)] == PHASES["end_lift"]).all(),
            "B context frames 14 + 6 n .. 25 + 6 n are the real end lift of end_slot (8 one-hot, 4 no-op)")
    tr = zarr.open_group(str(ROOT / "data" / "shellgame_train.zarr"), mode="r")
    lf = {k: tr["lifts"][k][:].astype(np.int64) for k in ("episode", "k", "slot", "onset_frame")}
    tr_ends = tr["episode_ends"][:]
    tr_starts = np.concatenate([[0], tr_ends[:-1]])
    tr_n = tr["n_swaps"][:].astype(np.int64)
    tr_phase, tr_action = tr["phase"][:], tr["action"][:]
    k1, k2 = lf["k"] == 1, lf["k"] == 2
    on1 = dict(zip(lf["episode"][k1], lf["onset_frame"][k1]))
    e2, o2, s2 = lf["episode"][k2], lf["onset_frame"][k2], lf["slot"][k2]
    require(np.array_equal(o2, np.array([on1[e] for e in e2]) + L) and np.array_equal(o2, 26 + 6 * tr_n[e2]),
            f"training store: every second end lift ({len(e2)}) starts at first onset + 12 = 26 + 6 n, the frame after "
            f"B's context")
    gg = tr_starts[e2] + o2
    require((tr_phase[gg - 1] == PHASES["end_lower"]).all() and (tr_phase[gg] == PHASES["end_lift"]).all(),
            "training store: the frame before every second end lift is end_lower (no idle frames)")
    tr_br = np.stack([tr_action[gg + j] for j in range(L)], axis=1)
    want_br = np.stack([lift_actions(s, L, on) for s in range(3)])
    require((tr_br == want_br[s2]).all(), "training store: every second end lift's 12 actions equal the branch's")
    train_set = set(train_episodes(3))
    require(all((b, one_hot(el), q, (s, j)) in train_set for b, el, q, s in stored_b for j in range(3)
                if j != s), "every B branch (and its real end lift) is a training episode's (end_slot, branch) lifts")
    require(all((b, one_hot(el), q, (s,)) in train_set for b, el, q in stored_a for s in range(3)),
            "every A branch is a training episode's first end lift")

    # ---- ball pixels at 224 px
    from info_gathering.shellgame import slot_columns
    model, data, handles, renderer = renderer_for(cfg)
    columns = slot_columns(model, data, cfg)
    results["slot_columns"] = columns
    thr, mn = int(cfg["ball_threshold"]), int(cfg["ball_min_pixels"])
    N, C = z["rgb"].shape[0], int(cfg["chunk_frames"])
    per_slot, total = np.zeros((N, 3), np.int64), np.zeros(N, np.int64)
    for f in [pool.submit(ball_counts, str(out / "rgb"), s, min(s + C, N), columns, thr) for s in range(0, N, C)]:
        s, ps, tot, _ = f.result()
        per_slot[s:s + len(tot)], total[s:s + len(tot)] = ps, tot
    hidden = np.isin(phase, [PHASES["settle"], PHASES["start_lift"], PHASES["start_lower"], PHASES["swap"]])
    require(total[hidden].max() == 0, f"224 px: no ball pixels anywhere before the end lift ({int(hidden.sum())} frames"
                                      f": settle, the EMPTY start lift, start lower, swaps)")
    bad = []
    for e in range(Eb):
        fr = g0[e] + up + np.arange(shown)
        inside, stray = per_slot[fr, end[e]], total[fr] - per_slot[fr, end[e]]
        if (endb[e] and inside.min() < mn) or (not endb[e] and inside.max() > 0) or stray.max() > 0:
            bad.append((e, "end lift", inside.tolist(), stray.tolist()))
    pmin, amax = [], []
    for name, g, sl, here in (("B", z["branches"], bslot, bhere), ("A", za["branches"], za["branches"]["slot"][:].astype(int), ahere)):
        E, nb = here.shape
        BC = int(g["rgb"].chunks[0])
        bps, btot = np.zeros((E, nb, L, 3), np.int64), np.zeros((E, nb, L), np.int64)
        for f in [pool.submit(branch_ball_counts, str(out / g.path / "rgb"), s, min(s + BC, E), columns, thr)
                  for s in range(0, E, BC)]:
            s, ps, tot = f.result()
            bps[s:s + len(tot)], btot[s:s + len(tot)] = ps, tot
        for e in range(E):
            for j in range(nb):
                s = sl[e, j]
                inside = bps[e, j, up:up + shown, s]
                stray = btot[e, j, up:up + shown] - inside
                (pmin if here[e, j] else amax).append(int(inside.min() if here[e, j] else inside.max()))
                if (here[e, j] and inside.min() < mn) or (not here[e, j] and btot[e, j].max() > 0) or stray.max() > 0:
                    bad.append((name, e, j, inside.tolist(), stray.tolist()))
    results["ball_pixels_224"] = {"branch_present_min": min(pmin), "branch_absent_max": max(amax),
                                  "context_before_end_lift_max": int(total[hidden].max())}
    print(f"  ball pixels 224: {results['ball_pixels_224']}", flush=True)
    require(not bad, f"224 px: the real end lift and every branch ({2 * Eb} B + {3 * Ea} A) show ball pixels in the "
                     f"lifted cup's columns at the shown frames iff the ball is there, none elsewhere; empty branches "
                     f"have none in any frame; first: {bad[:5]}")

    # ---- detector at 64 px (the Dreamer loader's resize) on every real branch and on B's real end lift
    import torch
    from info_gathering.dataset_shellgame import load_branch_frames, resize_box
    from info_gathering.shellgame_score import DETECTOR, detect_slots

    det = {}
    for name, grp, sl, here in (("B", "branches", bslot, bhere), ("A", "a/branches", za["branches"]["slot"][:].astype(int), ahere)):
        real = load_branch_frames(out, 64, group=grp)
        px = detect_slots(torch.from_numpy(real).float() / 255.0, torch.from_numpy(sl), up, shown).numpy()
        pred, lab = px >= DETECTOR["min_pixels"], here.astype(bool)
        det[name] = {"questions": int(pred.size), "correct": int((pred == lab).sum()),
                     "ball_min_mean_pixels": float(px[lab].min()), "empty_max_mean_pixels": float(px[~lab].max()),
                     "exact_find": float((pred == lab).all(1).mean())}
    end_frames = resize_box(np.stack([z["rgb"][g0[e] + up:g0[e] + up + shown] for e in range(Eb)]), 64)
    epx = detect_slots(torch.from_numpy(end_frames[:, None]).float() / 255.0, torch.from_numpy(end[:, None]), 0,
                       shown).numpy()[:, 0]
    det["B_end_lift"] = {"questions": Eb, "correct": int(((epx >= DETECTOR["min_pixels"]) == endb.astype(bool)).sum()),
                         "ball_min_mean_pixels": float(epx[endb == 1].min()),
                         "empty_max_mean_pixels": float(epx[endb == 0].max())}
    det["detector"] = DETECTOR
    results["detector_64px"] = det
    print(f"  detector 64 px: {det}", flush=True)
    require(all(det[k]["correct"] == det[k]["questions"] for k in ("A", "B", "B_end_lift")),
            f"detector at 64 px is right on every real question: A {det['A']['correct']}/{det['A']['questions']}, "
            f"B {det['B']['correct']}/{det['B']['questions']}, B's real end lift "
            f"{det['B_end_lift']['correct']}/{det['B_end_lift']['questions']}")

    # ---- replay
    rng = np.random.default_rng(12345)
    pb = sorted(rng.choice(Eb, N_REPLAY_B, replace=False).tolist())
    pa = sorted(rng.choice(Ea, N_REPLAY_A, replace=False).tolist())
    rep = {"b_episodes": pb, "a_episodes": pa, "bit_identical": 0, "max_abs_diff": 0, "max_frac_pixels_differing": 0.0}
    try:
        pairs = []
        for e in pb:
            ctx, br = render_parts(model, data, handles, renderer, cfg, vb[e]["context"], vb[e]["branches"])
            pairs.append([(ctx, z["rgb"][starts[e]:ends[e]]), (br, z["branches"]["rgb"][e])])
        for a in pa:
            _, br = render_parts(model, data, handles, renderer, cfg, branches=va[a]["branches"])
            pairs.append([(br, za["branches"]["rgb"][a])])
        for pr in pairs:
            for new, old in pr:
                if new.shape != old.shape:
                    raise CheckFailed(f"replay shape {new.shape}, store {old.shape}")
                diff = np.abs(new.astype(np.int16) - old)
                frac = float((diff.max(-1) > 0).reshape(-1, *diff.shape[-3:-1]).mean(axis=(1, 2)).max())
                rep["max_abs_diff"] = max(rep["max_abs_diff"], int(diff.max()))
                rep["max_frac_pixels_differing"] = max(rep["max_frac_pixels_differing"], frac)
            rep["bit_identical"] += int(all(np.array_equal(n, o) for n, o in pr))
    finally:
        renderer.close()
    print(f"  replay: {rep}", flush=True)
    require(rep["max_abs_diff"] <= REPLAY_MAX_ABS and rep["max_frac_pixels_differing"] <= REPLAY_MAX_FRAC,
            f"replay: {len(pb)} B episodes (context + 2 branches) and {len(pa)} A branch sets match within "
            f"+-{REPLAY_MAX_ABS} on <= {REPLAY_MAX_FRAC:.0%} of any frame ({rep['bit_identical']} bit identical)")
    results["replay"] = rep
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "shellgame" / "infer.yaml"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if cfg["split"] != "infer":
        raise SystemExit(f"{args.config} is not the infer config")
    t0 = time.time()
    if args.check:
        out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
        cfg = json.loads(zarr.open_group(str(out), mode="r").attrs["config"])
        a_eps, b_eps = plan(cfg)
        pool, stats = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")), None
    else:
        a_eps, b_eps = plan(cfg)
        out, pool, stats = generate(args, cfg, args.config, a_eps, b_eps)
    try:
        results = check_store(out, cfg, a_eps, b_eps, pool)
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
