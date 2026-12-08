"""Shell-game inference test on UNSEEN 4-swap orders (user 2026-12-01: the 33% -> 50% test "on a 4 swap unseen").

    MUJOCO_GL=egl pixi run python scripts/generate_shellgame_infer4u.py --out data/shellgame_infer4u.zarr

Pairs: every (ball_start, 4-swap order) whose order is NOT in the train04s training set (73 orders x 3 ball starts =
219, the same pairs as data/shellgame_eval_wait4u.zarr). Each pair gives three episodes, in this order:
  start (0,0,0)       no cup lifted, nothing shown ("before", ideal belief on the true cup 1/3; never in training)
  one_hot(elim) x 2   the start lift shows one EMPTY cup, elim = each slot != ball_start ascending ("after", ideal 1/2)
                      = exactly an infer-A episode (build_infer_a_episode), only with 4 swaps
-> 657 episodes, eval-v2 layout (context ends on the last swap frame, 3 single-cup branches), so
scripts/eval_shellgame_sd3.py --store infer4u --max-swaps 4 scores it unchanged. Per-episode arrays added: `kind`
(0 before, 1 after), `pair` (0..218), `elim_start_slot` (-1 for before).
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
from info_gathering.shellgame import (allowed_sequences, build_eval_v2_episode, decode_v2_index, one_hot,  # noqa: E402
                                      v2_pair_count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/shellgame_infer4u.zarr")
    ap.add_argument("--config", default=str(ROOT / "configs/shellgame/eval_v2.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = dict(yaml.safe_load(open(a.config)), split="infer4u", max_swaps=4, allow_no_start_lift=True)
    tcfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
    seen = {tuple(map(tuple, q)) for n in range(int(tcfg["max_swaps"]) + 1)
            for q in allowed_sequences(n, tcfg.get("swap_subset"))}
    pairs = [decode_v2_index(4, i, 3) for i in range(v2_pair_count(4, 3))]
    pairs = [(b, q) for b, q in pairs if tuple(map(tuple, q)) not in seen]
    assert len(pairs) == 219, len(pairs)
    episodes, kind, pair, elim = [], [], [], []
    for p, (b, q) in enumerate(pairs):
        for e in [-1] + [s for s in range(3) if s != b]:
            episodes.append((b, (0, 0, 0) if e < 0 else one_hot(e, 3), q, 0))
            kind.append(int(e >= 0))
            pair.append(p)
            elim.append(e)
    print(f"{len(episodes)} episodes ({len(pairs)} unseen 4-swap pairs x [no lift + 2 empty start lifts])", flush=True)
    t0 = time.time()
    out, pool, _ = g2.generate(argparse.Namespace(out=a.out, workers=a.workers, limit=None), cfg, a.config, episodes)
    pool.shutdown()
    z = zarr.open_group(str(out), mode="r+")
    rebuilt = [build_eval_v2_episode(cfg, *sp[:3]) for sp in episodes]
    assert np.array_equal(z["context_len"][:], [v["context_len"] for v in rebuilt])
    assert np.array_equal(z["context_len"][:], [14 + 6 * 4] * len(episodes))
    for key in ("action", "phase", "ball_slot"):
        assert np.array_equal(z[key][:], np.concatenate([v["context"][key] for v in rebuilt])), key
    assert np.array_equal(z["final_slot"][:], [v["final_slot"] for v in rebuilt])
    for name, arr in (("kind", kind), ("pair", pair), ("elim_start_slot", elim)):
        z.create_dataset(name, data=np.asarray(arr, np.int32), overwrite=True)
    z.attrs.update({"generator": "scripts/generate_shellgame_infer4u.py", "complete": True,
                    "episodes": "per unseen (ball, 4-swap order) pair: no-lift start (kind 0), then the 2 empty "
                                "one-hot start lifts (kind 1, elim_start_slot ascending)",
                    "wall_seconds": time.time() - t0})
    print(f"{out}: checks passed, complete: true", flush=True)


if __name__ == "__main__":
    main()
