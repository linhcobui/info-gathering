"""Entropy of the SD3-FM world model's imagined drawer contents vs what is left on the table (drawercube v3).

    pixi run python scripts/sd3fm_entropy_by_outside.py --per-group 10 --samples 100

Groups of held-out episodes (4500-4999) by the cubes left outside the drawer: "none" (table empty) and "red+yellow"
(exactly one red and one yellow cube on the table). For each episode: context = the 8 real frames ending at
first_open - 54 (the arm takes the handle), --samples rollouts with the plain ODE sampler (the training repo's 16-step
Euler, staggered) and the real actions up to first_open; the slot reader (scripts/sd3fm_reveal_diversity.py; 97%
accurate on real frames) reads the imagined first_open frame; contents = multiset of colours in the 4 slots (positions
ignored). H(prediction) = plug-in entropy (bits) of that multiset over the samples.
Reference: H(truth | group) = entropy of the drawer-content multiset over the TRAINING episodes (0-4499) with the same
cubes outside, i.e. what a model that learned the data's spread should produce.
Writes figures/sd3fm_dcv3_imagination/entropy_by_outside.{png,json}.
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
from sd3fm_reveal_diversity import NAMES, read_slots  # noqa: E402

PULL = 54


def H(counter):
    p = np.array(list(counter.values()), float); p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def set_episode(S, ep):
    S.s0 = s0 = int(S.starts[ep]); S.fo = fo = S.L[ep]["marks"]["first_open"]; h = fo - PULL
    mean, std = (np.asarray(S.cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    S.act = torch.from_numpy((S.g["action"][s0:s0 + fo].astype(np.float32) - mean) / std).to(S.dev)
    S.ctx = torch.from_numpy(S.cache["latents"][s0 + h - S.K + 1:s0 + h + 1].astype(np.float32)).to(S.dev)
    S.h = h
    S.chunks = [(t, min(t + S.H, fo + 1)) for t in range(h + 1, fo + 1, S.H)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="logdir/sd3fm/dcv3_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--per-group", type=int, default=10)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination")
    p.add_argument("--steps", type=int, default=16, help="denoising steps, a multiple of 16 (same staggered shape)")
    p.add_argument("--groups", nargs="+", default=["none", "red+yellow"])
    a = p.parse_args()
    a.episode, a.context_end = 4504, 508
    S = M.Setup(a)
    assert a.steps % 16 == 0
    S.N = a.steps
    tag = "" if a.steps == 16 else f"_s{a.steps}"
    px, classify = M.setup_slot_reader(S)
    L = S.L
    outside = lambda d: tuple(sorted(d["colors"][i] for i in range(d["n"]) if i not in d["plan"]["drawer"]))
    inside = lambda d: tuple(sorted(d["colors"][i] for i in d["plan"]["drawer"])) or ("empty drawer",)
    groups = {k: v for k, v in {"none": (), "red+yellow": ("red", "yellow")}.items() if k in a.groups}
    res = {}
    for gname, out in groups.items():
        train = Counter(inside(L[i]) for i in range(4500) if outside(L[i]) == out)
        eps = [i for i in range(4500, 5000) if outside(L[i]) == out][:a.per_group]
        rows = []
        for ep in eps:
            set_episode(S, ep)
            gen = torch.Generator(S.dev).manual_seed(0)
            frames = []
            for b in range(0, a.samples, 50):
                z, _ = M.sample(S, min(50, a.samples - b), gen)
                frames.append(M.decode_latents(S.vae, z[:, -1, 0]))
            lab = classify(np.stack([read_slots(f.astype(float), px) for f in np.concatenate(frames)]))
            c = Counter(tuple(sorted(NAMES[k] for k in row if k)) or ("empty drawer",) for row in lab)
            rows.append(dict(ep=ep, truth=" + ".join(inside(L[ep])), H=H(c), p_empty=c[("empty drawer",)] / a.samples,
                             p_truth=c[inside(L[ep])] / a.samples,
                             top=[(" + ".join(k), v) for k, v in c.most_common(4)]))
            print(f"[{gname}] ep {ep}: truth {rows[-1]['truth']:28s} H {rows[-1]['H']:.2f} bits  P(empty) "
                  f"{rows[-1]['p_empty']:.2f}  top {rows[-1]['top']}", flush=True)
        res[gname] = dict(H_truth=H(train), n_train=sum(train.values()), n_contents_train=len(train),
                          p_empty_train=train[("empty drawer",)] / sum(train.values()), episodes=rows)
        print(f"[{gname}] training episodes with this table: {sum(train.values())}, {len(train)} distinct contents, "
              f"H(truth) {H(train):.2f} bits, P(empty) {res[gname]['p_empty_train']:.2f}; "
              f"model mean H {np.mean([r['H'] for r in rows]):.2f} bits", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / f"entropy_by_outside{tag}.json", "w"), indent=1)

    if len(res) < 2:
        return
    import matplotlib.pyplot as plt
    from figure_style import HIGHLIGHT, MUTED, FAINT, apply
    apply(10)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for x, (gname, r) in enumerate(res.items()):
        hs = [e["H"] for e in r["episodes"]]
        jit = np.linspace(-0.12, 0.12, len(hs))
        ax.scatter(x + jit, hs, s=22, color=HIGHLIGHT, zorder=3, label="model, one held-out episode" if x == 0 else None)
        ax.hlines(np.mean(hs), x - 0.22, x + 0.22, color=HIGHLIGHT, lw=2.2, zorder=3,
                  label="model, mean" if x == 0 else None)
        ax.hlines(r["H_truth"], x - 0.32, x + 0.32, color=MUTED, lw=1.6, ls="--", zorder=2,
                  label="data: H(contents | table)" if x == 0 else None)
        ax.text(x + 0.34, r["H_truth"], f"{r['H_truth']:.1f}", va="center", color=MUTED, fontsize=9)
        ax.text(x + 0.25, np.mean(hs), f"{np.mean(hs):.2f}", va="center", color=HIGHLIGHT, fontsize=9)
    ax.set_xticks(range(len(res)), [f"table empty\n({len(res['none']['episodes'])} episodes)",
                                    f"red + yellow on table\n({len(res['red+yellow']['episodes'])} episodes)"])
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylabel("entropy of imagined contents (bits)")
    ax.set_title(f"How varied are the imagined drawer contents at the reveal? ({a.samples} samples per episode)",
                 fontsize=10)
    ax.axhline(0, color=FAINT, lw=0.6)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(a.out) / f"entropy_by_outside{tag}.png")
    print("wrote", Path(a.out) / f"entropy_by_outside{tag}.png")


if __name__ == "__main__":
    main()
