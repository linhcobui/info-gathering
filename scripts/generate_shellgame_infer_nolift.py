"""Shell-game inference "before" store (user 2026-12-01): the infer-A episodes with NO start lift, so nothing is ever
shown and the ideal belief is 1/3 per cup.

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_infer_nolift.py --out data/shellgame_infer_nolift.zarr

Episodes: every distinct (ball_start, swap sequence) of data/shellgame_infer.zarr's A part (n = 0..3 swaps: 3, 9, 27,
81 = 120). Each is built exactly like an infer-A episode (same settle, same 12-frame start-lift slot, same swaps, same
length 14 + 6 n, context ending on the last swap frame) except that the start action is the no-op [0,0,0]: the cups
stay down through the start-lift frames (phase still 'start_lift'/'start_lower'). Never in training (every training
episode lifts something at the start). Layout = eval v2 (three single-cup branches = training first end lifts), so
scripts/eval_shellgame_sd3.py --store infer_nolift scores it unchanged. Infer-A episode a pairs with the no-lift
episode of the same (ball_start, swaps): array `pair_of_infer_a` (240,).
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
from info_gathering.shellgame import build_eval_v2_episode, infer_a_episodes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/shellgame_infer_nolift.zarr")
    ap.add_argument("--config", default=str(ROOT / "configs/shellgame/eval_v2.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = dict(yaml.safe_load(open(a.config)), split="infer_nolift", max_swaps=3, allow_no_start_lift=True)
    A = infer_a_episodes(3)
    keys = sorted({(b, tuple(map(tuple, q))) for b, _, q in A}, key=lambda k: (len(k[1]), k))
    index = {k: i for i, k in enumerate(keys)}
    episodes = [(b, (0, 0, 0), q, 0) for b, q in keys]
    print(f"{len(episodes)} no-lift episodes (from {len(A)} infer-A episodes)", flush=True)
    t0 = time.time()
    out, pool, _ = g2.generate(argparse.Namespace(out=a.out, workers=a.workers, limit=None), cfg, a.config, episodes)
    pool.shutdown()
    z = zarr.open_group(str(out), mode="r+")
    rebuilt = [build_eval_v2_episode(cfg, *sp[:3]) for sp in episodes]
    assert np.array_equal(z["context_len"][:], [v["context_len"] for v in rebuilt])
    assert np.array_equal(z["context_len"][:], [14 + 6 * len(q) for _, _, q, _ in episodes])
    for key in ("action", "phase", "ball_slot"):
        assert np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in rebuilt])), key
    assert (z["action"][:] == 0).all(), "no action anywhere in the context"
    assert np.array_equal(z["final_slot"][:], [v["final_slot"] for v in rebuilt])
    pair = np.array([index[(b, tuple(map(tuple, q)))] for b, _, q in A], np.int32)
    z.create_dataset("pair_of_infer_a", data=pair, overwrite=True)
    z.attrs.update({"generator": "scripts/generate_shellgame_infer_nolift.py", "complete": True,
                    "start": "no-op [0,0,0]: no cup is lifted, nothing is shown (never in training)",
                    "pairs": "pair_of_infer_a[a] = the no-lift episode with infer-A episode a's (ball_start, swaps)",
                    "wall_seconds": time.time() - t0})
    print(f"{out}: checks passed, complete: true", flush=True)


if __name__ == "__main__":
    main()
