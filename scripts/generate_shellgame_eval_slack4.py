"""Shell-game eval with random between-swap SLACK, 4 swaps only (user, 2026-11-21).

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_eval_slack4.py --out data/shellgame_eval_slack4.zarr

Episodes (eval-v2 layout, scored unchanged by scripts/eval_shellgame_sd3.py --store slack4):
  seen    every (ball_start, swap sequence) whose 4-swap sequence is in data/shellgame_train04s.zarr (8 x 3 = 24)
  unseen  64 (ball_start, 4-swap sequence) pairs whose sequence is NOT in training, drawn without replacement (seed)
Each pair appears twice: once back to back (slack 0, as in training) and once with SLACK: each of the 3 gaps between
consecutive swaps holds g still frames (cups at rest, action [0,0,0], phase 'slack'), g uniform in [lo, hi] = [1, 10]
(a swap is 6 frames; training never has slack). Start lift: [1,1,1] or the ball's one-hot by a fair coin (eval v2);
the two copies of a pair share it. Context ends on the last swap frame; three single-cup end-lift branches follow.
Extra arrays: seen (E,), gaps (E, 3), slack_total (E,), pair (E,) = index of the (ball, sequence) pair.
"""
import argparse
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
from info_gathering.shellgame import build_eval_v2_episode, context_length, slot_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/shellgame_eval_slack4.zarr")
    ap.add_argument("--config", default=str(ROOT / "configs/shellgame/eval_v2.yaml"))
    ap.add_argument("--n-unseen", type=int, default=64)
    ap.add_argument("--slack", type=int, nargs=2, default=[1, 10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tr = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
    tn, tp = tr["n_swaps"][:], tr["swap_pairs"][:]
    seen_seqs = sorted({tuple(map(tuple, tp[i][:4])) for i in np.flatnonzero(tn == 4)})
    pairs3 = [tuple(p) for p in slot_pairs(3)]
    all_seqs = [(p, q, r, s) for p in pairs3 for q in pairs3 for r in pairs3 for s in pairs3]
    unseen_seqs = [q for q in all_seqs if q not in set(seen_seqs)]
    rng = np.random.default_rng(a.seed)
    seen = [(b, q) for q in seen_seqs for b in range(3)]
    pool = [(b, q) for q in unseen_seqs for b in range(3)]
    unseen = [pool[i] for i in rng.choice(len(pool), a.n_unseen, replace=False)]
    print(f"{len(seen_seqs)} seen sequences ({len(seen)} pairs), {len(unseen_seqs)} unseen ({len(unseen)} drawn)", flush=True)
    coin = np.random.default_rng([a.seed, 1]).integers(0, 2, len(seen) + len(unseen))
    gap_rng = np.random.default_rng([a.seed, 2])
    episodes, seen_f, gaps_a, pair_i = [], [], [], []
    for i, ((b, q), is_seen) in enumerate([(p, 1) for p in seen] + [(p, 0) for p in unseen]):
        start = (1, 1, 1) if coin[i] else tuple(int(s == b) for s in range(3))
        g = tuple(int(x) for x in gap_rng.integers(a.slack[0], a.slack[1] + 1, 3))
        for gaps in ((0, 0, 0), g):
            episodes.append((b, start, q, 0, gaps)); seen_f.append(is_seen); gaps_a.append(gaps); pair_i.append(i)
    episodes_sorted = episodes                                 # the v2 recorder needs no particular order
    cfg = dict(cfg, split="eval_slack4", max_swaps=4)
    args = argparse.Namespace(out=a.out, workers=a.workers, limit=None)
    t0 = time.time()
    out, pool_, stats = g2.generate(args, cfg, a.config, episodes_sorted)
    pool_.shutdown()

    z = zarr.open_group(str(out), mode="r+")
    rebuilt = [build_eval_v2_episode(cfg, *sp) for sp in episodes]
    ctx_len = np.array([v["context_len"] for v in rebuilt])
    assert np.array_equal(z["context_len"][:], ctx_len)
    assert np.array_equal(ctx_len, [context_length(cfg, 4, 0, gp) for *_, gp in episodes])
    assert np.array_equal(z["episode_ends"][:], np.cumsum(ctx_len))
    for key in ("action", "phase", "ball_slot"):
        assert np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in rebuilt])), key
    assert np.array_equal(z["final_slot"][:], [v["final_slot"] for v in rebuilt])
    assert (z["n_swaps"][:] == 4).all()
    assert (z["phase"][:] == 8).sum() == int(np.sum(gaps_a)), "slack frames carry phase 'slack'"
    for name, arr in (("seen", seen_f), ("gaps", gaps_a), ("slack_total", np.sum(gaps_a, 1)), ("pair", pair_i)):
        z.create_dataset(name, data=np.asarray(arr, np.int32), overwrite=True)
    z.attrs.update({"slack": f"each of the 3 gaps between swaps uniform in {a.slack} still frames (phase 'slack'); "
                             "every pair also appears with no slack", "seed": a.seed,
                    "generator": "scripts/generate_shellgame_eval_slack4.py", "complete": True,
                    "checks": {"rebuild": "context action/phase/ball_slot, context_len, final_slot, n_swaps",
                               "wall_seconds": time.time() - t0}})
    print(f"{out}: {len(episodes)} episodes, checks passed, complete: true", flush=True)


if __name__ == "__main__":
    main()
