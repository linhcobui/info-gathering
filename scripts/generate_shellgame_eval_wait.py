"""Shell-game eval-wait store: the 167 eval-v2 episodes with 0-4 swaps, each with a still WAIT between the last swap
and the question, chosen so the episodes spread evenly over xi_min (user, 2026-11-13: same total n, equal n per
point, "add some frames at the end of no movement").

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_eval_wait.py --out data/shellgame_eval_wait04.zarr

Episodes: exactly the first 167 eval-v2 specs (data/shellgame_eval_v2.zarr, configs/shellgame/eval_v2.yaml: every
(ball_start, swap sequence) with n = 0, 1, 2 swaps, 64 drawn for n = 3 and n = 4, same start lifts). Each gets `wait`
still frames (cups at rest, action [0,0,0], phase 'wait') after its last swap; the three single-cup branches then
follow exactly as in eval v2. In training the first end lift always starts on the frame after the last swap, so a
wait never occurs in training (it is like the 2-frame settle / tail holds, only longer).

xi_min = t_recall - t_last (scripts/eval_shellgame_sd3.py): t_recall = context_len + 4 (first scored branch frame),
t_last = the later of the last start-reveal frame (12) and the last frame of the last swap that moved the ball's cup.
The wait adds to t_recall only, so xi_min = xi_min(no wait) + wait. BINS: 4 bins of 10 frames, 42 / 42 / 42 / 41
episodes; episodes are dealt to bins at random (seed) among the bins they can reach (wait >= 0), highest base xi
first, and get a target xi drawn uniformly in [max(lo, base), hi]. Layout = eval v2 (same recorder) plus arrays
wait, xi_min, xi_base, xi_bin.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
import zarr

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import generate_shellgame_eval_v2 as g2  # noqa: E402
from info_gathering.shellgame import build_eval_v2_episode, context_length, eval_v2_episodes  # noqa: E402

BINS = [(5, 14), (15, 24), (25, 34), (35, 44)]
REVEAL_LAST, SWAP0, SWAP_LEN, UP = 12, 14, 6, 4


def xi_base(cfg, ball, seq):
    """xi_min of the episode with no wait."""
    slot, t_last = ball, REVEAL_LAST
    for i, (p, q) in enumerate(seq, start=1):
        if slot in (p, q):
            slot = q if slot == p else p
            t_last = SWAP0 + SWAP_LEN * i - 1
    return context_length(cfg, len(seq)) + UP - t_last


def assign(bases, seed):
    """Per episode (bin, target xi): equal counts per bin, target >= base."""
    E, nb = len(bases), len(BINS)
    cap = [E // nb + (i < E % nb) for i in range(nb)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(E)
    order = order[np.argsort(-np.asarray(bases)[order], kind="stable")]
    b_of, xi = np.full(E, -1), np.zeros(E, np.int64)
    for e in order:
        ok = [i for i, (lo, hi) in enumerate(BINS) if hi >= bases[e] and cap[i] > 0]
        i = int(rng.choice(ok))
        cap[i] -= 1
        b_of[e] = i
        lo, hi = BINS[i]
        xi[e] = int(rng.integers(max(lo, bases[e]), hi + 1))
    return b_of, xi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/shellgame_eval_wait04.zarr")
    ap.add_argument("--config", default=str(ROOT / "configs/shellgame/eval_v2.yaml"))
    ap.add_argument("--max-swaps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="bin assignment and target xi")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--unseen4", action="store_true", help="instead of the 167 eval-v2 specs: every (ball, 4-swap "
                    "sequence) pair whose sequence is NOT in the train04s training set (219 pairs), once with each start "
                    "lift (lift all / lift the ball's cup) = 438 episodes (user 2026-11-30: more unseen episodes)")
    ap.add_argument("--seen4", action="store_true", help="as --unseen4 but the 24 pairs whose 4-swap sequence IS in "
                    "train04s (8 orders x 3 ball starts), x both start lifts x --copies (each copy gets its own wait)")
    ap.add_argument("--no-wait", action="store_true", help="no still frames (wait 0 for every episode): only the xi "
                    "range of training; xi_bin = swap step (5-8, 9-14, 15-20, 21+)")
    ap.add_argument("--copies", type=int, default=1, help="with --seen4/--unseen4: copies of every spec, dealt to bins")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.unseen4 or a.seen4:
        from info_gathering.shellgame import allowed_sequences, decode_v2_index, one_hot, v2_pair_count
        tcfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
        seen = {tuple(map(tuple, q)) for n in range(int(tcfg["max_swaps"]) + 1)
                for q in allowed_sequences(n, tcfg.get("swap_subset"))}
        pairs = [decode_v2_index(4, i, 3) for i in range(v2_pair_count(4, 3))]
        pairs = [(b, q) for b, q in pairs if (tuple(map(tuple, q)) in seen) == a.seen4]
        v2 = [(b, st, q) for b, q in pairs for st in ((1, 1, 1), one_hot(b, 3)) for _ in range(a.copies)]
        a.max_swaps = 4
    else:
        v2 = eval_v2_episodes(int(cfg["seed"]), int(cfg["per_n"]), int(cfg["max_swaps"]))
        v2 = [s for s in v2 if len(s[2]) <= a.max_swaps]
    bases = [xi_base(cfg, b, q) for b, _, q in v2]
    if a.no_wait:                                   # the trained range: xi_min only from the swap timing
        xi = np.asarray(bases)
        bins = np.searchsorted([8.5, 14.5, 20.5], xi)
    else:
        bins, xi = assign(bases, a.seed)
    wait = xi - np.asarray(bases)
    assert (wait >= 0).all()
    episodes = [(b, s, q, int(w)) for (b, s, q), w in zip(v2, wait)]
    print(f"{len(episodes)} episodes; per bin {np.bincount(bins).tolist()}; wait {wait.min()}-{wait.max()} frames",
          flush=True)

    cfg = dict(cfg, split="eval_wait", max_swaps=a.max_swaps)
    args = argparse.Namespace(out=a.out, workers=a.workers, limit=None)
    t0 = time.time()
    out, pool, stats = g2.generate(args, cfg, a.config, episodes)
    pool.shutdown()

    # checks (rebuild from the specs; the eval-v2 checker assumes no wait)
    z = zarr.open_group(str(out), mode="r+")
    rebuilt = [build_eval_v2_episode(cfg, *sp) for sp in episodes]
    ctx_len = np.array([v["context_len"] for v in rebuilt])
    assert np.array_equal(z["context_len"][:], ctx_len)
    assert np.array_equal(ctx_len, [context_length(cfg, len(q), w) for _, _, q, w in episodes])
    assert np.array_equal(z["episode_ends"][:], np.cumsum(ctx_len))
    for key in ("action", "phase", "ball_slot"):
        assert np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in rebuilt])), key
    assert np.array_equal(z["final_slot"][:], [v["final_slot"] for v in rebuilt])
    assert np.array_equal(z["n_swaps"][:], [len(q) for _, _, q, _ in episodes])
    assert (z["phase"][:] == 7).sum() == wait.sum(), "wait frames carry phase 'wait'"
    for name, arr in (("wait", wait), ("xi_min", xi), ("xi_base", np.asarray(bases)), ("xi_bin", bins)):
        z.create_dataset(name, data=np.asarray(arr, np.int32), overwrite=True)
    z.attrs.update({"wait": "still frames (action 0, phase 'wait') between the last swap and the branches",
                    "xi_bins": BINS, "bin_seed": a.seed, "source_episodes": (f"every {'seen' if a.seen4 else 'unseen'} (ball, 4-swap sequence) pair x both start lifts x {a.copies} copies" if a.unseen4 or a.seen4
                                        else "first 167 eval-v2 specs (n <= 4)"),
                    "generator": "scripts/generate_shellgame_eval_wait.py", "complete": True,
                    "checks": {"rebuild": "context action/phase/ball_slot, context_len, final_slot, n_swaps",
                               "per_bin": np.bincount(bins).tolist(), "wall_seconds": time.time() - t0}})
    print(f"{out}: checks passed, complete: true; per bin {np.bincount(bins).tolist()}", flush=True)


if __name__ == "__main__":
    main()
