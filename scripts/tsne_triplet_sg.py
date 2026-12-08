"""t-SNE of the SMT memory z, with vs without the VLM triplet loss, before vs after the posterior fine-tune
(docs/TRIPLETLOSS_TESTS.md 6.5). Shell game 0-4, real end lifts.

Points: every item of the real-lift recall stores, lifts_seen (452, training episodes 6,700-7,199, trained swap orders)
and lifts_unseen (87, unseen 4-swap orders). z = the teacher's memory z_t at the last context frame (the frame before the
lift starts), unit-normalised. Colour = the cup the ball is really under then (final_slot, privileged).
Fine-tuned memories: the teacher weights inside the fine-tune's final_ema.pt (the WM reads the posterior's output,
which the posterior loss keeps at z_t). One t-SNE per memory (perplexity 30, cosine), all 539 points.
Per panel: k-NN ball accuracy of the unseen items, neighbours (k = 10, cosine, full 512-d z) drawn from the seen items.
Writes figures/triplet_tests/tsne_triplet.png and .pdf, tsne_triplet.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import INTERESTING, OBVIOUS, apply  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

DEV = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
MODELS = [  # (panel title, stage-1 SMT run, fine-tune WM run or None)
    ("no triplet, stage 1 (frozen)", "sg04s_smt_reward_unif0p1_s0", None),
    ("triplet, stage 1 (frozen)", "sg04s_smt_rewardtrip_unif0p1_s0", None),
    ("no triplet, after posterior fine-tune", "sg04s_smt_reward_unif0p1_s0", "sg04s_sd3fm_preward_ft_posterior_s0"),
    ("triplet, after posterior fine-tune", "sg04s_smt_rewardtrip_unif0p1_s0", "sg04s_sd3fm_prewardtrip_ft_posterior_s0"),
]


def load(smt_run, wm_run):
    m, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{smt_run}/final.pt")
    if wm_run:
        ck = torch.load(ROOT / f"logdir/sd3fm/{wm_run}/final_ema.pt", map_location="cpu", weights_only=False)
        sd = ck["ema"] if "ema" in ck else ck["model"]
        sub = {k.removeprefix("_orig_mod.").removeprefix("smt."): v for k, v in sd.items()
               if k.removeprefix("_orig_mod.").startswith("smt.")}
        m.load_state_dict(sub, strict=True)
    return m.to(DEV).eval()


items = []                                                         # (latents, actions, ball, seen)
for side in ("seen", "unseen"):
    g = zarr.open_group(ROOT / f"data/shellgame_lifts_{side}.zarr", mode="r")
    c = zarr.open_group(ROOT / f"data/cache/shellgame_lifts_{side}_sd3_64px.zarr", mode="r")
    ends = g["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
    lat, act = c["latents"][:], g["action"][:].astype(np.float32)
    for i in range(len(ends)):
        L = int(g["context_len"][i])
        items.append((lat[s0[i]:s0[i] + L], act[s0[i]:s0[i] + L], int(g["final_slot"][i]), side == "seen"))
ball = np.array([it[2] for it in items]); seen = np.array([it[3] for it in items])

Z = {}
for title, smt_run, wm_run in MODELS:
    m = load(smt_run, wm_run)
    zs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for lt, ac, _, _ in items:
            z = m.memory_all_frames(torch.from_numpy(lt).to(DEV), torch.from_numpy(ac).to(DEV))[-1]
            zs.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
    Z[title] = np.stack(zs)
    m.cpu(); del m; torch.cuda.empty_cache()
    print(title, Z[title].shape, flush=True)

from sklearn.manifold import TSNE  # noqa: E402

apply()
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CUP = [INTERESTING[0], INTERESTING[3], INTERESTING[2]]                # dark blue, teal, purple: cups 0 / 1 / 2
fig, axs = plt.subplots(2, 2, figsize=(11, 10.6))
res = {}
for ax, (title, *_) in zip(axs.T.ravel(), MODELS):                  # columns: no triplet / triplet; rows: pre / post
    z = Z[title]
    sim = z[~seen] @ z[seen].T
    nn_ = np.argsort(-sim, 1)[:, :10]
    pred = np.array([np.bincount(ball[seen][r], minlength=3).argmax() for r in nn_])
    acc = float((pred == ball[~seen]).mean())
    sim_s = z[seen] @ z[seen].T; np.fill_diagonal(sim_s, -np.inf)
    nn_s = np.argsort(-sim_s, 1)[:, :10]
    acc_s = float((np.array([np.bincount(ball[seen][r], minlength=3).argmax() for r in nn_s]) == ball[seen]).mean())
    res[title] = dict(knn_unseen=acc, knn_seen_loo=acc_s)
    y = TSNE(2, perplexity=30, metric="cosine", init="pca", random_state=0).fit_transform(z)
    for b in range(3):
        k = seen & (ball == b)
        ax.scatter(y[k, 0], y[k, 1], s=9, color=CUP[b], alpha=0.55, lw=0)
        k = ~seen & (ball == b)
        ax.scatter(y[k, 0], y[k, 1], s=46, marker="^", facecolor=CUP[b], edgecolor=OBVIOUS[0], lw=0.8)
    ax.set_title(f"{title}\n10-NN ball acc: seen (leave-one-out) {acc_s:.2f}, unseen {acc:.2f}", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
hs = [Line2D([], [], marker="o", ls="", color=CUP[b], label=f"ball under cup {b}") for b in range(3)] + \
     [Line2D([], [], marker="o", ls="", color=OBVIOUS[1], ms=4, label="seen swap order (452)"),
      Line2D([], [], marker="^", ls="", markerfacecolor=OBVIOUS[2], markeredgecolor=OBVIOUS[0], ms=8,
             label="unseen swap order (87)")]
fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=10, frameon=False)
fig.suptitle("SMT memory z at the frame before a real end lift, shell game 0–4 (t-SNE, cosine, perplexity 30)",
             fontsize=13)
fig.text(0.5, 0.045, "z = unit-normalised teacher memory z_t; colour = the cup the ball is really under (privileged). "
         "10-NN ball acc = majority ball cup of the 10 nearest seen items in the full 512-d z (cosine); chance 0.33.",
         ha="center", fontsize=9, color=OBVIOUS[1])
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
out = ROOT / "figures/triplet_tests"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "tsne_triplet.png", dpi=160); fig.savefig(out / "tsne_triplet.pdf")
json.dump(res, open(out / "tsne_triplet.json", "w"), indent=1)
print(json.dumps(res, indent=1))
