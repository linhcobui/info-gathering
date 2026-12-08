"""t-SNE of the SMT memory z at every STATIC frame, with vs without the VLM triplet loss, before vs after the posterior
fine-tune (docs/TRIPLETLOSS_TESTS.md 6.5). Shell game 0-4, seen swap orders only.

Episodes: N (default 150) training-store episodes from 6,700-7,199 (the monitor episodes; not used to build triplets) with
the ball shown at the start lift. Static frame t = the 224 px frame is identical to frame t-1 (mean |pixel diff| < 0.05 of
255), i.e. nothing moves: cups resting between swaps, a cup held up at the top of a lift. Settle frames before the start
lift's first motion are dropped (the ball has not been shown yet).
Many early frames (start lift, first swaps) have the same history in many episodes (deterministic render), so their z
are identical and stack into one dot. z = unit-normalised teacher memory z_t over frames 0..t; for the
fine-tuned memories the teacher weights inside the fine-tune's final_ema.pt. Colour = the cup position the ball is really
in at t (ball_slot, privileged). One t-SNE per memory (cosine, perplexity 30).
Per panel: 10-NN ball accuracy in the full 512-d z (cosine), neighbours from OTHER episodes only.
Writes figures/triplet_tests/tsne_triplet_static.png / .pdf / .json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import OBVIOUS, apply  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--episodes", type=int, default=150)
p.add_argument("--set", default="ft", choices=["ft", "oracle", "align"], help="ft: triplet / no triplet before and after the posterior fine-tune; oracle: no triplet / VLM triplet / oracle controls 1 and 2 (frozen stage 1)")
a = p.parse_args()
DEV = torch.device(a.device)
MODELS_FT = [  # (panel title, stage-1 SMT run, fine-tune WM run or None); columns no triplet / triplet, rows pre / post
    ("no triplet, stage 1 (frozen)", "sg04s_smt_reward_unif0p1_s0", None),
    ("triplet, stage 1 (frozen)", "sg04s_smt_rewardtrip_unif0p1_s0", None),
    ("no triplet, after posterior fine-tune", "sg04s_smt_reward_unif0p1_s0", "sg04s_sd3fm_preward_ft_posterior_s0"),
    ("triplet, after posterior fine-tune", "sg04s_smt_rewardtrip_unif0p1_s0", "sg04s_sd3fm_prewardtrip_ft_posterior_s0"),
]
MODELS_ORACLE = [  # all frozen stage-1 memories; panels in reading order
    ("no triplet (P_z→future + reward)", "sg04s_smt_reward_unif0p1_s0", None),
    ("VLM triplet (1,195 triplets)", "sg04s_smt_rewardtrip_unif0p1_s0", None),
    ("oracle control 1: pos = same action + same reward (40,000)", "sg04s_smt_rewardtrip_oracle_s0", None),
    ("oracle control 2: pos = same action + reward 1 (39,344)", "sg04s_smt_rewardtrip_oracle1_s0", None),
]
MODELS_ALIGN = [
    ("no triplet (P_z→future + reward)", "sg04s_smt_reward_unif0p1_s0", None),
    ("VLM triplet (1,195 triplets)", "sg04s_smt_rewardtrip_unif0p1_s0", None),
    ("oracle-2 labels, triplet (39,344)", "sg04s_smt_rewardtrip_oracle1_s0", None),
    ("oracle-2 labels, align + uniformity (4,918 labels)", "sg04s_smt_rewardalign_oracle2_s0", None),
]
MODELS = {"ft": MODELS_FT, "oracle": MODELS_ORACLE, "align": MODELS_ALIGN}[a.set]
CUP = ["#ff1a1a", "#ffd000", "#0057ff"]                     # bright red / yellow / blue (user, this figure only)


def load(smt_run, wm_run):
    m, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{smt_run}/final.pt")
    if wm_run:
        ck = torch.load(ROOT / f"logdir/sd3fm/{wm_run}/final_ema.pt", map_location="cpu", weights_only=False)
        sd = ck["ema"] if "ema" in ck else ck["model"]
        m.load_state_dict({k.removeprefix("_orig_mod.").removeprefix("smt."): v for k, v in sd.items()
                           if k.removeprefix("_orig_mod.").startswith("smt.")}, strict=True)
    return m.to(DEV).eval()


st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ca = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
cand = [e for e in range(6700, 7200) if st["start_shown"][e]]
eps = sorted(np.random.default_rng(0).choice(cand, min(a.episodes, len(cand)), replace=False).tolist())
items = []                                                  # (ep, latents, actions, static frame idx, ball at those)
for ep in eps:
    sl = slice(int(s0[ep]), int(ends[ep]))
    rgb = st["rgb"][sl].astype(np.float32)
    diff = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    ph = st["phase"][sl]
    moved = np.flatnonzero(np.isfinite(diff) & (diff >= 0.05))[0]           # first frame of the start lift's motion
    ts = np.flatnonzero((diff < 0.05) & (np.arange(len(ph)) > moved))
    items.append((ep, ca["latents"][sl], st["action"][sl].astype(np.float32), ts, st["ball_slot"][sl][ts].astype(int)))
ep_id = np.concatenate([np.full(len(it[3]), it[0]) for it in items])
ball = np.concatenate([it[4] for it in items])
print(f"{len(eps)} episodes, {len(ball)} static frames; ball cup counts {np.bincount(ball)}", flush=True)

Z = {}
for title, smt_run, wm_run in MODELS:
    m = load(smt_run, wm_run)
    zs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _, lt, ac, ts, _ in items:
            z = m.memory_all_frames(torch.from_numpy(lt).to(DEV), torch.from_numpy(ac).to(DEV))[torch.from_numpy(ts).to(DEV)]
            zs.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
    Z[title] = np.concatenate(zs)
    m.cpu(); del m; torch.cuda.empty_cache()
    print(title, Z[title].shape, flush=True)

from sklearn.manifold import TSNE  # noqa: E402

apply()
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

fig, axs = plt.subplots(2, 2, figsize=(11, 10.6))
res = {}
for ax, (title, *_) in zip(axs.T.ravel() if a.set == "ft" else axs.ravel(), MODELS):
    z = Z[title]
    sim = z @ z.T
    sim[ep_id[:, None] == ep_id[None, :]] = -np.inf                # neighbours from other episodes only
    nn_ = np.argpartition(-sim, 10, axis=1)[:, :10]
    pred = np.array([np.bincount(ball[r], minlength=3).argmax() for r in nn_])
    acc = float((pred == ball).mean())
    res[title] = dict(knn10_other_episodes=acc)
    y = TSNE(2, perplexity=30, metric="cosine", init="pca", random_state=0).fit_transform(z)
    order = np.random.default_rng(0).permutation(len(z))            # no colour drawn on top of the others
    ax.scatter(y[order, 0], y[order, 1], s=5, c=np.array(CUP)[ball[order]], alpha=0.6, lw=0)
    ax.set_title(f"{title}\n10-NN ball acc (other episodes): {acc:.2f}", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
hs = [Line2D([], [], marker="o", ls="", color=CUP[b], label=f"ball in cup position {b}") for b in range(3)]
fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=10, frameon=False)
fig.suptitle(f"SMT memory z at every static frame, seen swap orders, shell game 0–4 ({len(eps)} episodes, "
             f"{len(ball)} frames; t-SNE, cosine, perplexity 30)", fontsize=12)
fig.text(0.5, 0.045, "z = unit-normalised teacher memory z_t; static = frame identical to the previous one (no motion), "
         "after the start lift began; colour = the ball's true cup position at t (privileged). 10-NN ball acc = majority "
         "of the 10 nearest frames from other episodes in the full 512-d z (cosine); chance 0.33.",
         ha="center", fontsize=8.5, color=OBVIOUS[1], wrap=True)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
out = ROOT / "figures/triplet_tests"; out.mkdir(parents=True, exist_ok=True)
tag = {"ft": "", "oracle": "_oracle", "align": "_align"}[a.set]
fig.savefig(out / f"tsne_triplet_static{tag}.png", dpi=160); fig.savefig(out / f"tsne_triplet_static{tag}.pdf")
json.dump(dict(episodes=eps, n_frames=int(len(ball)), **res), open(out / f"tsne_triplet_static{tag}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
