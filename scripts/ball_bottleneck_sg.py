"""Step 1 of extracting "where the ball is now" from the SMT memory (user, 2026-11-20; docs/TRIPLETLOSS_TESTS.md 11).

Frozen z_t (teacher memory over frames 0..t, cached smt_z/<run>) -> small continuous bottleneck b_t = mu + sigma * eps,
mu, log sigma = h(z_t) (d dims, KL to N(0, I) weighted by beta: every nat in b costs). A reward-only decoder that SEES the
present predicts every future reward (ball visible) r_{f+1}, f = t .. t+F-1 (rest of the episode, F <= 64):
  h_0 = MLP([b_t, window]), window = SD3 latents x_{t-7..t} + actions a_{t-8..t-1};
  GRU over the future, input [enc(x_f), a_f] at step f, logit for r_{f+1} (x_f is never the frame it predicts).
Everything visible (phase, a cup up, swaps in the future frames) comes from the frames, and the ball's start / swap
order add nothing once the current ball is known, so the cheapest b that predicts the rewards holds only the current
ball cup. Loss = sum over future frames of BCE + beta * KL (nats per sample); beta ramps up from 0 over --warmup of the steps.

Train on episodes 0-6,699 of shellgame_train04s; evaluate b = mu on the static frames of the 150 monitor episodes of
figures/triplet_tests/tsne_triplet_static.json (6,700-7,199): 10-NN accuracy (other episodes) of the current ball cup
and of the START ball cup, linear current-ball readout, KL per dim. --plot draws the t-SNE panels of every run found.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/ball_bottleneck"
p = argparse.ArgumentParser()
p.add_argument("--z-key", default="smt_z/sg04s_smt_reward_unif0p1_s0")
p.add_argument("--beta", type=float, default=0.1)
p.add_argument("--dim", type=int, default=8)
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--warmup", type=float, default=0.3, help="share of steps over which beta ramps up from 0 (else the decoder learns to ignore b first)")
p.add_argument("--device", default="cuda:1")
p.add_argument("--name", default=None)
p.add_argument("--plot", action="store_true")
p.add_argument("--plot-prefix", default="smtdec", help="--plot: runs whose folder starts with this")
a = p.parse_args()
K, FMAX = 8, 64
name = a.name or f"b{a.dim}_beta{a.beta:g}"

st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
EVAL_EPS = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]


def static_frames():
    """(global frame index, ep, ball now, ball start) of the static frames of the 150 monitor episodes."""
    rows = []
    for ep in EVAL_EPS:
        lo, hi = int(s0[ep]), int(ends[ep])
        rgb = st["rgb"][lo:hi].astype(np.float32)
        d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
        moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
        for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
            rows.append((lo + t, ep, int(st["ball_slot"][lo + t]), int(st["ball_start"][ep])))
    return np.array(rows)


def knn(X, y, ep, metric="euclid"):
    if metric == "cos":
        X = X / np.linalg.norm(X, axis=1, keepdims=True); D = -(X @ X.T)
    else:
        sq = (X ** 2).sum(1); D = sq[:, None] + sq[None] - 2 * X @ X.T
    D[ep[:, None] == ep[None]] = np.inf
    nn_ = np.argpartition(D, 10, axis=1)[:, :10]
    return float((np.array([np.bincount(y[r], minlength=3).argmax() for r in nn_]) == y).mean())


def linear(X, y, ep):
    from sklearn.linear_model import LogisticRegression
    tr = np.isin(ep, EVAL_EPS[:100])
    return float(LogisticRegression(max_iter=3000).fit(X[tr], y[tr]).score(X[~tr], y[~tr]))


if a.plot:
    sys.path.insert(0, str(ROOT / "scripts"))
    from figure_style import OBVIOUS, apply
    from sklearn.manifold import TSNE
    apply()
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    CUP = ["#ff1a1a", "#ffd000", "#0057ff"]
    runs = sorted(OUT.glob(f"{a.plot_prefix}*/eval.npz"), key=lambda q: json.load(open(q.parent / "metrics.json"))["beta"])
    ev = np.load(runs[0])
    panels = [("z (frozen P_z→future + reward, 512-d, cosine)", ev["z"], "cosine",
               json.load(open(runs[0].parent / "metrics.json"))["z_ref"])]
    for r in runs:
        m = json.load(open(r.parent / "metrics.json"))
        panels.append((f"b = h(z), {m['dim']}-d, β = {m['beta']:g}" + (" (frozen SMT decoder)" if m.get("decoder") else " (GRU decoder)"), np.load(r)["b"], "euclidean", m["b"]))
    ball, ep_, start = ev["ball"], ev["ep"], ev["start"]
    pre = np.load(OUT / "smtdec_b8_beta0.001/pre_reveal_mask.npy")         # before the ball is found at an end lift

    def knn_(X, y, e, met):
        return knn(X, y, e, "cos" if met == "cosine" else "euclid")
    fig, axs = plt.subplots(2, len(panels), figsize=(5.2 * len(panels), 11.4), squeeze=False)
    for row, sel, lab in ((0, np.ones(len(ball), bool), "all static frames"),
                          (1, pre, "static frames before the ball is found at an end lift")):
        for ax, (title, X, met, m) in zip(axs[row], panels):
            Xs, bs, es = X[sel], ball[sel], ep_[sel]
            y = TSNE(2, perplexity=30, metric=met, init="pca", random_state=0).fit_transform(Xs)
            o = np.random.default_rng(0).permutation(len(Xs))
            ax.scatter(y[o, 0], y[o, 1], s=5, c=np.array(CUP)[bs[o]], alpha=0.6, lw=0)
            ax.set_title(f"{title}\n{lab} ({sel.sum()}): 10-NN ball now {knn_(Xs, bs, es, met):.2f}, "
                         f"ball start {knn_(Xs, start[sel], es, met):.2f}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=CUP[b], label=f"ball in cup position {b}")
                        for b in range(3)], loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Memory at static frames, seen swap orders ({len(np.unique(ep_))} held-out episodes): full z vs a "
                 f"bottleneck b that keeps only what predicts the future", fontsize=12)
    fig.text(0.5, 0.045, "b = mean of h(z_t); trained through the frozen SMT decoder (it sees the present and future frames) "
             "+ β·KL(b ‖ N(0, I)). 10-NN = majority of the 10 nearest frames from other episodes (chance ≈ 0.39); "
             "ball start = cup the ball was shown under at the start lift (falls toward chance if b is minimal).",
             ha="center", fontsize=8.5, color=OBVIOUS[1])
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    out = ROOT / "figures/ball_bottleneck"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "tsne_bottleneck.png", dpi=150); fig.savefig(out / "tsne_bottleneck.pdf")
    print(out / "tsne_bottleneck.png")
    # raw b of the run with information in it: its two most informative dims (largest mean mu^2), no t-SNE
    bm = np.load(OUT / "smtdec_b8_beta0.001/eval.npz")["b"]
    dims = np.argsort(-(bm ** 2).mean(0))[:2]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.4))
    for ax, sel, lab in ((axs[0], np.ones(len(ball), bool), "all static frames"),
                         (axs[1], pre, "before the ball is found at an end lift")):
        o = np.random.default_rng(0).permutation(int(sel.sum()))
        ax.scatter(bm[sel][o, dims[0]], bm[sel][o, dims[1]], s=6, c=np.array(CUP)[ball[sel][o]], alpha=0.5, lw=0)
        ax.set_xlabel(f"b dim {dims[0]}"); ax.set_ylabel(f"b dim {dims[1]}"); ax.set_title(f"{lab} ({sel.sum()} frames)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=CUP[b], label=f"ball in cup position {b}")
                        for b in range(3)], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Bottleneck b (β = 0.001), its two informative dimensions, raw (the other 6 carry ~0 nats)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out / "b_raw_dims.png", dpi=150)
    print(out / "b_raw_dims.png")
    sys.exit()

dev = torch.device(a.device)
ca = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
print("loading", flush=True)
LAT = torch.from_numpy(ca["latents"][:]).to(dev)                                  # (N, 16, 8, 8) fp16
Z = torch.from_numpy(ca[a.z_key][:]).to(dev)                                      # (N, 512) fp16
ACT = torch.from_numpy(ca["action"][:].astype(np.float32)).to(dev)
REW = torch.from_numpy(ca["reward"][:].astype(np.float32)).to(dev)
lm = LAT[:200000].float().mean((0, 2, 3), keepdim=True)[0]; ls = LAT[:200000].float().std((0, 2, 3), keepdim=True)[0]
S0 = torch.from_numpy(s0).to(dev); EN = torch.from_numpy(ends).to(dev)
tr_eps = np.arange(6700)
L = ends - s0
cum = np.r_[0, np.cumsum(L[tr_eps] - 1)]                                         # anchors t = 0 .. L-2 per episode


def sample(n, rs):
    k = rs.integers(0, cum[-1], n)
    e = np.searchsorted(cum, k, side="right") - 1
    return torch.from_numpy(tr_eps[e]).to(dev), torch.from_numpy(k - cum[e]).to(dev)


class Enc(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                            nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))

    def forward(s, x):
        sh = x.shape[:-3]
        return s.c(((x.float() - lm) / ls).reshape(-1, 16, 8, 8)).reshape(*sh, -1)


class Net(nn.Module):
    def __init__(s, dim, hid=256):
        super().__init__()
        s.h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2 * dim))
        s.enc = Enc()
        s.win = nn.Sequential(nn.Linear(K * (128 + 3), 256), nn.GELU(), nn.Linear(256, 256))
        s.init = nn.Sequential(nn.Linear(256 + dim, hid), nn.GELU(), nn.Linear(hid, hid))
        s.gru = nn.GRU(128 + 3, hid, batch_first=True)
        s.out = nn.Linear(hid, 1)

    def bottleneck(s, z):
        mu, lv = s.h(z.float()).chunk(2, -1)
        return mu, lv.clamp(-8, 4)


net = Net(a.dim).to(dev)


def batch(ep, t):
    base = S0[ep]; Lb = EN[ep] - base
    wi = (t[:, None] + torch.arange(-K + 1, 1, device=dev)[None]).clamp(min=0)
    wa = (t[:, None] + torch.arange(-K, 0, device=dev)[None])
    wav = ACT[base[:, None] + wa.clamp(min=0)] * (wa >= 0)[..., None]
    fi = t[:, None] + torch.arange(FMAX, device=dev)[None]
    valid = fi + 1 < Lb[:, None]
    fc = torch.minimum(fi, Lb[:, None] - 2)
    return (Z[base + t], LAT[base[:, None] + wi], wav, LAT[base[:, None] + fc], ACT[base[:, None] + fc],
            REW[base[:, None] + fc + 1], valid)


def forward(z, wl, wa, fl, fa, sample_b=True):
    mu, lv = net.bottleneck(z)
    b = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample_b else mu
    w = net.win(torch.cat([net.enc(wl), wa], -1).flatten(1))
    h0 = net.init(torch.cat([w, b], -1))[None].contiguous()
    o, _ = net.gru(torch.cat([net.enc(fl), fa], -1), h0)
    kl = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv)                                     # (B, dim) nats
    return net.out(o)[..., 0], kl, mu


opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
rs = np.random.default_rng(0)
run = OUT / name; run.mkdir(parents=True, exist_ok=True)
t0 = time.time()
for step in range(1, a.steps + 1):
    ep, t = sample(a.batch, rs)
    z, wl, wa, fl, fa, r, v = batch(ep, t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logit, kl, _ = forward(z, wl, wa, fl, fa)
    bce = (F.binary_cross_entropy_with_logits(logit.float(), r, reduction="none") * v).sum(1).mean()
    loss = bce + a.beta * min(1.0, step / (a.warmup * a.steps + 1e-9)) * kl.sum(1).mean()
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % 500 == 0:
        print(json.dumps(dict(step=step, bce_sum=round(float(bce), 4), kl_nats=round(float(kl.detach().sum(1).mean()), 3),
                              kl_per_dim=[round(float(x), 2) for x in kl.detach().mean(0)], s=round(time.time() - t0))), flush=True)

net.eval()
rows = static_frames()
gi = torch.from_numpy(rows[:, 0]).to(dev)
with torch.no_grad():
    mu, _ = net.bottleneck(Z[gi])
B = mu.float().cpu().numpy(); Zr = Z[gi].float().cpu().numpy()
ball, ep_, start = rows[:, 2], rows[:, 1], rows[:, 3]
res = dict(beta=a.beta, dim=a.dim, z_key=a.z_key, steps=a.steps, n_frames=int(len(rows)),
           b=dict(knn_ball_now=knn(B, ball, ep_), knn_ball_start=knn(B, start, ep_), linear_ball_now=linear(B, ball, ep_)),
           z_ref=dict(knn_ball_now=knn(Zr, ball, ep_, "cos"), knn_ball_start=knn(Zr, start, ep_, "cos"),
                      linear_ball_now=linear(Zr, ball, ep_)))
# held-out reward prediction at reveal frames (frames right after an end-lift action) of the monitor episodes
with torch.no_grad():
    ok, n = 0, 0
    for ep in EVAL_EPS:
        lo, hi = int(s0[ep]), int(ends[ep])
        e_t = torch.full((1,), ep, device=dev); tt = torch.tensor([0], device=dev)
        ph = st["phase"][lo:hi]; c = st["action"][lo:hi]
        lifts = np.flatnonzero((ph == 4) & c.any(1) & np.r_[True, (c[1:] != c[:-1]).any(1)])
        for o in lifts:
            tq = torch.tensor([o - 1], device=dev)
            z, wl, wa, fl, fa, r, v = batch(e_t, tq)
            logit, _, _ = forward(z, wl, wa, fl, fa, sample_b=False)
            ok += int((logit[0, 1] > 0).item() == bool(r[0, 1].item())); n += 1
    res["b"]["reveal_acc_monitor"] = ok / n
res["kl_per_dim_eval"] = [round(float(x), 3) for x in (0.5 * (mu.float().pow(2))).mean(0).cpu()]
json.dump(res, open(run / "metrics.json", "w"), indent=1)
np.savez(run / "eval.npz", b=B, z=Zr, ball=ball, ep=ep_, start=start)
torch.save(net.state_dict(), run / "net.pt")
print(json.dumps(res))
