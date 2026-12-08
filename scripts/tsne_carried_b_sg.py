"""What the carried memory b looks like (docs/CARRIED_B.md). Shell game 0-4.

Figure 1 (tsne_carried_b_static.png): t-SNE of each memory at the static frames of the 150 held-out episodes used
throughout (6,700-7,199; frames identical to the previous one, after the start lift begins to move), coloured by the
ball's true cup position (evaluation only). Panels: the target b* = mu(h(z_t)) and the carried b of each updater.
Figure 2 (carried_b_pca_depth.png): the carried b of bpost_b8_s0 (the "good" one) at the eval-v2 context end (the last
swap frame), projected on the 2 principal axes of its static frames, by swap count: 0-4 seen orders, 4 unseen orders,
5-7, 8-10 swaps (never trained). Colour = the true cup.
Per panel: 10-NN ball accuracy (neighbours from other episodes for figure 1; neighbours among the static frames for
figure 2). Chance ~0.33-0.39.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import OBVIOUS, apply  # noqa: E402

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:1")
MODE = sys.argv[2] if len(sys.argv) > 2 else "base"      # "mini": the min-I(h; b) runs (docs/CARRIED_B.md, 2026-11-21)
SFX = "" if MODE == "base" else "_minI"
CUP = ["#ff1a1a", "#ffd000", "#0057ff"]
TC = ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"
g = zarr.open_group(TC, mode="r")
LAT = torch.from_numpy(g["latents"][:]); ACT = torch.from_numpy(g["action"][:].astype(np.float32))
lm = LAT[:200000].float().mean((0, 2, 3)).view(1, 16, 1, 1); ls = LAT[:200000].float().std((0, 2, 3)).view(1, 16, 1, 1)


class Enc(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        s.register_buffer("lm", lm); s.register_buffer("ls", ls)
        s.c = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                            nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))

    def forward(s, x):
        sh = x.shape[:-3]
        return s.c(((x.float() - s.lm) / s.ls).reshape(-1, 16, 8, 8)).reshape(*sh, -1)


class Updater(nn.Module):                         # same as scripts/ball_post_updater_sg.py
    def __init__(s, D=8):
        super().__init__()
        s.enc = Enc(); s.b0 = nn.Parameter(torch.zeros(D))
        s.f = nn.Sequential(nn.Linear(D + 3 * 128 + 3, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D))

    def run(s, lat, act):
        e = s.enc(lat); e2 = torch.cat([e[:, :1], e[:, :1], e], 1)
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)
        b = s.b0.expand(lat.shape[0], -1); out = []
        for t in range(lat.shape[1]):
            b = b + s.f(torch.cat([b, e2[:, t], e2[:, t + 1], e2[:, t + 2], ap[:, t]], -1)); out.append(b)
        return torch.stack(out, 1)


def carried(net, lat_all, act_all, starts, lengths, chunk=256):
    N = int(starts[-1] + lengths[-1]); B = np.zeros((N, 8), np.float32); order = np.argsort(lengths)
    with torch.no_grad():
        for i in range(0, len(order), chunk):
            eps = order[i:i + chunk]; T = int(lengths[eps].max())
            idx = starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])
            b = net.run(lat_all[torch.from_numpy(idx)].to(dev), act_all[torch.from_numpy(idx)].to(dev)).cpu().numpy()
            for r, ep in enumerate(eps):
                B[starts[ep]:starts[ep] + lengths[ep]] = b[r, :lengths[ep]]
    return B


def load(name):
    net = Updater().to(dev)
    net.load_state_dict(torch.load(ROOT / f"outputs/ball_post/{name}/updater.pt", map_location="cpu",
                                   weights_only=False)["model"])
    return net.eval()


def knn(X, y, groups=None):
    sq = (X ** 2).sum(1); D = sq[:, None] + sq[None] - 2 * X @ X.T
    if groups is not None:
        D[groups[:, None] == groups[None]] = np.inf
    else:
        np.fill_diagonal(D, np.inf)
    nn_ = np.argpartition(D, 10, axis=1)[:, :10]
    return float((np.array([np.bincount(y[r], minlength=3).argmax() for r in nn_]) == y).mean())


# ---- static frames of the 150 held-out episodes
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; starts = np.r_[0, ends[:-1]]
sel = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
gi, ball, epi = [], [], []
for ep in sel:
    lo, hi = int(starts[ep]), int(ends[ep])
    rgb = st["rgb"][lo:hi].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
        gi.append(lo + t); ball.append(int(st["ball_slot"][lo + t])); epi.append(ep)
gi, ball, epi = np.array(gi), np.array(ball), np.array(epi)
s_ = starts[sel]; l_ = (ends - starts)[sel]
cat = np.concatenate([np.arange(s, s + l) for s, l in zip(s_, l_)])
loc = {x: i for i, x in enumerate(cat)}
pick = [loc[x] for x in gi]

def bstar_of(bott):
    hsd = torch.load(ROOT / f"outputs/ball_bottleneck/{bott}/net.pt", map_location="cpu")
    h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 16))
    h.load_state_dict({k[2:]: v for k, v in hsd.items() if k.startswith("h.")})
    with torch.no_grad():
        return h(torch.from_numpy(g["smt_z/sg04s_smt_reward_unif0p1_s0"][:][gi]).float()).chunk(2, -1)[0].numpy()


if MODE == "base":
    panels = [("target b* = μ(h(z)) (not carried)", bstar_of("smtdec_b8_beta0.001"))]
    CARRIED = [("bpost_b8_s0", "carried b (the WM at 0.86 / 0.73)"),
               ("bctl_b8_s0", "carried b, +3k steps on b* (control)"),
               ("bvlm_b8_s0", "carried b + VLM align + uniformity"),
               ("btm_b8_s0", "carried b + VLM align + time-matched unif.")]
    PCA_RUNS = [("bpost_b8_s0", "bpost_b8_s0")]
else:
    panels = [("target b*, stage 1 (KL only)", bstar_of("smtdec_b8_beta0.001")),
              ("target b*, min I(h; b) (learned-mixture rate)", bstar_of("smtdec_b8_infomog"))]
    CARRIED = [("bpost_b8_s0", "carried b, DMT on stage-1 b*"),
               ("bpost_infoctl_b8_s0", "carried b, DMT on reward-fine-tuned b* (control)"),
               ("bpost_infomix_b8_s0", "carried b, DMT on min-I b* (batch mixture)"),
               ("bpost_infomog_b8_s0", "carried b, DMT on min-I b* (learned mixture)")]
    PCA_RUNS = [("bpost_b8_s0", "carried b, DMT on stage-1 b*"),
                ("bpost_infomog_b8_s0", "carried b, DMT on min-I b* (learned mixture)")]
for name, title in CARRIED:
    if (ROOT / f"outputs/ball_post/{name}/updater.pt").exists():
        Bm = carried(load(name), LAT[cat], ACT[cat], np.r_[0, np.cumsum(l_)[:-1]], l_)
        panels.append((title, Bm[pick]))
        print(name, "done", flush=True)

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

apply()
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

legend = [Line2D([], [], marker="o", ls="", color=CUP[k], label=f"ball in cup position {k}") for k in range(3)]
out = ROOT / "figures/ball_bottleneck"; out.mkdir(parents=True, exist_ok=True)
ncol = 3 if len(panels) > 4 else len(panels)
nrow = -(-len(panels) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, 5.0 * nrow), squeeze=False)
axs = axs.reshape(1, -1)
res = {}
for ax, (title, X) in zip(axs[0], panels):
    acc = knn(X, ball, epi); res[title] = acc
    y = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    o = np.random.default_rng(0).permutation(len(X))
    ax.scatter(y[o, 0], y[o, 1], s=4, c=np.array(CUP)[ball[o]], alpha=0.6, lw=0)
    ax.set_title(f"{title}\n10-NN ball acc (other episodes) {acc:.2f}", fontsize=9.5)
    ax.set_xticks([]); ax.set_yticks([])
fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
fig.suptitle(f"8-d memory at every static frame, seen swap orders (150 held-out episodes, {len(ball)} frames; t-SNE, "
             "Euclidean, perplexity 30); colour = true ball cup (evaluation only)", fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(out / f"tsne_carried_b_static{SFX}.png", dpi=150); fig.savefig(out / f"tsne_carried_b_static{SFX}.pdf")
plt.close(fig)

# ---- figure 2: carried b at the eval-v2 context end, by swap count, on the 2 principal axes of its static frames
G = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
C = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="r")
e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]
keep = np.flatnonzero(G["n_swaps"][:] <= 10)
fin = G["final_slot"][:][keep]; n = G["n_swaps"][:][keep]
tn, tp = st["n_swaps"][:], st["swap_pairs"][:]
train_seq = {tuple(map(tuple, tp[i][:tn[i]])) for i in range(len(tn))}
sp = G["swap_pairs"][:][keep]
seen = np.array([tuple(map(tuple, sp[i][:n[i]])) in train_seq for i in range(len(keep))])
groups = [("0–4 swaps, seen orders", seen & (n <= 4)), ("4 swaps, unseen orders", ~seen & (n == 4)),
          ("5–7 swaps (never trained)", (n >= 5) & (n <= 7)), ("8–10 swaps (never trained)", n >= 8)]
LV2 = torch.from_numpy(C["latents"][:]); AV2 = torch.from_numpy(C["action"][:].astype(np.float32))
fig, axs = plt.subplots(len(PCA_RUNS), 4, figsize=(18, 4.9 * len(PCA_RUNS)), squeeze=False)
for r_, (name, rtitle) in enumerate(PCA_RUNS):
    net = load(name)
    Bs = dict((t_, X_) for t_, X_ in panels)[dict(CARRIED)[name]]
    pca = PCA(2).fit(Bs)
    Bl = carried(net, LV2, AV2, s2, e_ - s2)
    Bend = Bl[s2[keep] + G["context_len"][:][keep] - 1]
    P_static = pca.transform(Bs)
    for ax, (title, m) in zip(axs[r_], groups):
        ax.scatter(P_static[:, 0], P_static[:, 1], s=3, color=OBVIOUS[2], alpha=0.25, lw=0)
        P = pca.transform(Bend[m])
        ax.scatter(P[:, 0], P[:, 1], s=16, c=np.array(CUP)[fin[m]], alpha=0.85, lw=0)
        sq = (Bend[m][:, None] - Bs[None]) ** 2
        nn_ = np.argsort(sq.sum(-1), 1)[:, :10]
        acc = float((np.array([np.bincount(ball[r], minlength=3).argmax() for r in nn_]) == fin[m]).mean())
        res[f"{name}: {title}"] = acc
        ax.set_title(f"{rtitle}\n{title} (n = {int(m.sum())}); 10-NN vs static frames {acc:.2f}", fontsize=9)
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    print(name, "explained variance of the 2 PCs:", pca.explained_variance_ratio_.round(3).tolist())
fig.legend(handles=legend + [Line2D([], [], marker="o", ls="", color=OBVIOUS[2], label="static frames, seen episodes")],
           loc="lower center", ncol=4, frameon=False)
fig.suptitle("Carried b at the eval-v2 context end (last swap frame), on the 2 principal axes of its own static "
             "frames; colour = true ball cup", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(out / f"carried_b_pca_depth{SFX}.png", dpi=150); plt.close(fig)
json.dump(res, open(out / f"carried_b_tsne{SFX}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
