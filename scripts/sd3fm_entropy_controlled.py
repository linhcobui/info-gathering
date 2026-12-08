"""Controlled entropy of imagined drawer contents: table empty vs red+yellow on the table (dcv3_sd3fm_h8f16_s0).

    pixi run python scripts/sd3fm_entropy_controlled.py

Everything is held fixed except what is on the table:
  - model: final EMA weights; sampler = the repo's 16-step Euler, staggered, deterministic (eta 0)
  - context: the 8 real latent frames ending at first_open - 54 (arm on the handle); real actions up to first_open
    (54 steps = chunks of 16, 16, 16, 6 for every episode)
  - samples: the same number per episode (--samples) and the SAME noise (generator seed --seed) in every episode
  - episodes: every held-out episode (4500-4999) whose table matches the group
  - readout: the same slot reader (97% per slot on real frames); Y = multiset of drawer colours, positions ignored
Reported per group:
  H_cond  = mean over episodes of the plug-in entropy of Y over that episode's samples (bits), bootstrap 95% CI
            over episodes; this is the model's H(Y | c) averaged over contexts c
  H_pool  = plug-in entropy of Y over all samples of the group pooled; compare with
  H_data  = entropy of the true contents over the TRAINING episodes with the same table
Estimator noise: --repeat-episodes are re-sampled with --repeats different seeds; the sd of H across seeds is the
noise of one per-episode H value.
Writes figures/sd3fm_dcv3_imagination/entropy_controlled.json.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sd3fm_reveal_modes as M  # noqa: E402
from sd3fm_entropy_by_outside import H, set_episode  # noqa: E402
from sd3fm_reveal_diversity import NAMES, read_slots  # noqa: E402


def draw(S, ep, n, seed, classify, px):
    set_episode(S, ep)
    gen = torch.Generator(S.dev).manual_seed(seed)
    frames = []
    for b in range(0, n, 100):
        z, _ = M.sample(S, min(100, n - b), gen)
        frames.append(M.decode_latents(S.vae, z[:, -1, 0]))
    lab = classify(np.stack([read_slots(f.astype(float), px) for f in np.concatenate(frames)]))
    return Counter(tuple(sorted(NAMES[k] for k in row if k)) or ("empty drawer",) for row in lab)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="logdir/sd3fm/dcv3_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeat-episodes", type=int, nargs="*", default=[4505, 4521])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination/entropy_controlled.json")
    a = p.parse_args()
    a.episode, a.context_end = 4504, 508
    S = M.Setup(a)
    S.N = 16
    px, classify = M.setup_slot_reader(S)
    L = S.L
    outside = lambda d: tuple(sorted(d["colors"][i] for i in range(d["n"]) if i not in d["plan"]["drawer"]))
    inside = lambda d: tuple(sorted(d["colors"][i] for i in d["plan"]["drawer"])) or ("empty drawer",)
    rng = np.random.default_rng(0)
    res = {}
    for gname, out in {"none": (), "red+yellow": ("red", "yellow")}.items():
        train = Counter(inside(L[i]) for i in range(4500) if outside(L[i]) == out)
        eps = [i for i in range(4500, 5000) if outside(L[i]) == out]
        rows, pooled = [], Counter()
        for ep in eps:
            c = draw(S, ep, a.samples, a.seed, classify, px)
            pooled.update(c)
            rows.append(dict(ep=ep, H=max(H(c), 0.0), p_empty=c[("empty drawer",)] / a.samples))
            print(f"[{gname}] ep {ep} H {rows[-1]['H']:.2f} P(empty) {rows[-1]['p_empty']:.2f}", flush=True)
        hs = np.array([r["H"] for r in rows])
        boot = [rng.choice(hs, len(hs)).mean() for _ in range(10000)]
        res[gname] = dict(n_episodes=len(eps), samples_per_episode=a.samples,
                          H_cond_mean=float(hs.mean()), H_cond_ci95=[float(np.percentile(boot, 2.5)),
                                                                     float(np.percentile(boot, 97.5))],
                          H_cond_sd=float(hs.std(ddof=1)), H_cond_range=[float(hs.min()), float(hs.max())],
                          H_pool=max(H(pooled), 0.0), p_empty_model=pooled[("empty drawer",)] / sum(pooled.values()),
                          H_data=H(train), n_train=sum(train.values()),
                          p_empty_data=train[("empty drawer",)] / sum(train.values()), episodes=rows)
        print(f"[{gname}] SUMMARY " + json.dumps({k: v for k, v in res[gname].items() if k != 'episodes'}), flush=True)
    noise = {}
    for ep in a.repeat_episodes:
        hs = [max(H(draw(S, ep, a.samples, a.seed + 1000 + r, classify, px)), 0.0) for r in range(a.repeats)]
        noise[ep] = dict(H=hs, sd=float(np.std(hs, ddof=1)))
        print(f"[noise] ep {ep} H over {a.repeats} seeds {np.round(hs, 2).tolist()} sd {noise[ep]['sd']:.2f}", flush=True)
    res["estimator_noise"] = noise
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
