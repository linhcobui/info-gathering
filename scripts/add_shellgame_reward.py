"""Per-frame ball reward for a shell-game store, written into its SD3 latent cache as `reward` (N,) uint8.

reward_t = 1 iff a lifted cup has the ball under it and the cup is off the ground at frame t, i.e. the ball is visible
(user, 2026-11-18). The choreography is fixed: a lift's action lands on frame o while the cup is still down, and the
ball is visible on frames o+1 .. o+10 (rise 3, shown 4, lowering 3; detector-checked). That applies to every end lift
with lifts/ball_here = 1 and to the start lift when start_shown = 1. Elsewhere 0 (the ball is never visible otherwise).

The script checks the result against the colour detector (ball pixels >= 10 iff reward) on every frame of a random
sample of episodes before writing anything.

  python scripts/add_shellgame_reward.py --store data/shellgame_train04s.zarr \
      --cache data/cache/shellgame_train04s_sd3_64px.zarr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from info_gathering.ball_detector import ball_pixels  # noqa: E402

VISIBLE = range(1, 11)          # frames after the lift action on which the ball shows
MIN_PIXELS = 10


def compute_reward(z):
    ends = z["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    phase = z["phase"][:]
    ids = z.attrs["phases"]
    r = np.zeros(len(phase), np.uint8)
    l = z["lifts"]
    hit = l["ball_here"][:] == 1
    onsets = list(starts[l["episode"][:][hit]] + l["onset_frame"][:][hit])
    for e in np.flatnonzero(z["start_shown"][:] == 1):
        s = int(starts[e])
        onsets.append(s + int(np.flatnonzero(phase[s:ends[e]] == ids["start_lift"])[0]))
    for o in onsets:
        e = np.searchsorted(ends, o, side="right")
        idx = [o + k for k in VISIBLE]
        if idx[-1] >= ends[e]:
            raise ValueError(f"lift at {o} runs past the end of episode {e}")
        r[idx] = 1
    return r, starts, ends


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--check-episodes", type=int, default=300)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    z = zarr.open(a.store, "r")
    r, starts, ends = compute_reward(z)
    print(f"reward: {r.sum()} of {len(r)} frames = 1 ({r.mean():.2%})", flush=True)

    rng = np.random.default_rng(0)
    eps = np.sort(rng.choice(len(ends), min(a.check_episodes, len(ends)), replace=False))
    bad = n = 0
    for e in eps:
        s, t = int(starts[e]), int(ends[e])
        px = ball_pixels(torch.from_numpy(z["rgb"][s:t].astype(np.float32) / 255)).numpy()
        bad += int(((px >= MIN_PIXELS).astype(np.uint8) != r[s:t]).sum())
        n += t - s
    print(f"detector check: {bad} mismatches in {n} frames of {len(eps)} episodes", flush=True)
    if bad:
        raise SystemExit("reward disagrees with the detector; nothing written")

    c = zarr.open(a.cache, "r+")
    if len(c["latents"]) != len(r) or not np.array_equal(c["episode_ends"][:], ends):
        raise SystemExit("cache and store are not frame-aligned")
    if "reward" in c and not a.overwrite:
        raise SystemExit("cache already has `reward` (pass --overwrite)")
    arr = c.create_dataset("reward", data=r, chunks=(65536,), overwrite=a.overwrite)
    arr.attrs.update(source=str(a.store), definition="1 iff the ball is visible under a lifted cup "
                     "(frames o+1..o+10 after a lift action at o that covers the ball; start and end lifts)",
                     checked_episodes=int(len(eps)), checked_frames=int(n))
    print(f"wrote {a.cache}/reward", flush=True)


if __name__ == "__main__":
    main()
