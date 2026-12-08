"""Oracle triplets for the SMT triplet loss: tests we make ourselves from the simulator, no g, no entropy, no VLM
(docs/TRIPLETLOSS_TESTS.md section 10, user 2026-11-20). Same output format as scripts/build_triplets_sg.py.

Test = every real END lift o of the training store (episodes < 6,700; the monitor set 6,700+ is never used), the same
window as the VLM tests: frames o .. o+17 (cut at the episode end), memory z read at t_q = o-1.
Per pair of tests from different episodes, over their common length: same action = identical action sequence;
same reward = identical per-frame reward (ball visible) sequence.

  --mode same_reward (control 1): positive = same action + same reward; negative = same action + different reward.
  --mode reward1     (control 2): positive = same action + same reward AND the anchor's lift shows the ball (reward 1),
                                  so anchors are ball-revealing lifts; negative = same action + different reward.

Per anchor: --n-pos positives and --n-neg negatives drawn uniformly from all that exist, every (p, n) combination is a
triplet with margin factor c = 1 and weight 1 / (#p x #n) (every anchor counts once). --anchors anchors drawn uniformly
from the tests that have at least one positive and one negative.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["same_reward", "reward1"], required=True)
p.add_argument("--anchors", type=int, default=5000)
p.add_argument("--n-pos", type=int, default=2)
p.add_argument("--n-neg", type=int, default=4)
p.add_argument("--max-episode", type=int, default=6700)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
W = 18

st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
act = st["action"][:]; phase = st["phase"][:]; ball = st["ball_slot"][:]
rew = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")["reward"][:]
code = np.where(act.any(1), act.argmax(1) + 1, 0)                     # 0 = no action, 1..3 = lift cup position

tests = []
for ep in range(a.max_episode):
    lo, hi = int(s0[ep]), int(ends[ep])
    ph, c = phase[lo:hi], code[lo:hi]
    for o in np.flatnonzero((ph == 4) & (c > 0) & np.r_[True, c[1:] != c[:-1]]):
        if o < 1:
            continue
        e = min(o + W - 1, hi - lo - 1)
        tests.append((ep, int(o), int(e)))
N = len(tests)
A = np.full((N, W), -1, np.int8); R = np.full((N, W), -1, np.int8)
for i, (ep, o, e) in enumerate(tests):
    n = e - o + 1
    A[i, :n] = code[s0[ep] + o: s0[ep] + e + 1]; R[i, :n] = rew[s0[ep] + o: s0[ep] + e + 1]
EP = np.array([t[0] for t in tests])
shows = R[:, 1] == 1                                                   # the lift itself reveals the ball (frame o+1)
print(f"{N} end-lift tests from {a.max_episode} episodes; {shows.mean():.3f} reveal the ball", flush=True)

rs = np.random.default_rng(a.seed)
order = rs.permutation(np.flatnonzero(shows) if a.mode == "reward1" else np.arange(N))
trip, n_anchor, stats = [], 0, dict(pos_avail=[], neg_avail=[], pos_same_ball=[], neg_same_ball=[])
for i in order:
    if n_anchor >= a.anchors:
        break
    valid = (A[i] >= 0)[None] & (A >= 0)
    same_a = ((A == A[i][None]) | ~valid).all(1) & (EP != EP[i])
    same_r = ((R == R[i][None]) | ~valid).all(1)
    P = np.flatnonzero(same_a & same_r); Nn = np.flatnonzero(same_a & ~same_r)
    if not len(P) or not len(Nn):
        continue
    stats["pos_avail"].append(len(P)); stats["neg_avail"].append(len(Nn))
    P = rs.choice(P, min(a.n_pos, len(P)), replace=False); Nn = rs.choice(Nn, min(a.n_neg, len(Nn)), replace=False)
    ref = lambda j: dict(ep=int(tests[j][0]), t=int(tests[j][1] - 1))
    bq = lambda j: ball[s0[tests[j][0]] + tests[j][1] - 1]
    stats["pos_same_ball"] += [bq(j) == bq(i) for j in P]; stats["neg_same_ball"] += [bq(j) == bq(i) for j in Nn]
    for pj in P:
        for nj in Nn:
            trip.append(dict(anchor_test=int(i), a=ref(i), p=ref(pj), n=ref(nj), c=1.0, w=1.0 / (len(P) * len(Nn))))
    n_anchor += 1
out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(trip, open(out, "w"))
summ = dict(mode=a.mode, tests=N, anchors=n_anchor, triplets=len(trip),
            median_pos_available=float(np.median(stats["pos_avail"])), median_neg_available=float(np.median(stats["neg_avail"])),
            pos_same_true_ball=float(np.mean(stats["pos_same_ball"])), neg_same_true_ball=float(np.mean(stats["neg_same_ball"])))
json.dump(summ, open(out.with_suffix(".summary.json"), "w"), indent=1)
print(json.dumps(summ))
