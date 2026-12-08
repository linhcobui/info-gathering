"""Posterior updater for the ball bottleneck b (user, 2026-11-20; docs/TRIPLETLOSS_TESTS.md 11, step 2).

b is carried by itself: b_t = b_{t-1} + MLP([b_{t-1}, enc(x_{t-2}), enc(x_{t-1}), enc(x_t), a_{t-1}]), b_{-1} = a learned
start vector; b (d = 8) is the ONLY state carried from frame to frame (the 3 newest frames let it see motion without
storing it). Target: b*_t = mu(h(z_t)) of the step-1 bottleneck (scripts/ball_bottleneck_smtdec_sg.py, beta 0.001, on the
frozen P_z->future + reward z). Trained by unrolling whole episodes (BPTT, no teacher forcing), loss = mean over frames
of |b_t - b*_t|^2. Episodes 0-6,699; monitored on 6,700-7,199.

  train: fit f; read-out = MSE to b*, and the current ball cup from b by a 15-NN classifier fitted on b* of the monitor
         static frames, applied to the carried b on (a) the monitor static frames, (b) the real-lift recall stores
         lifts_seen / lifts_unseen at the last context frame (unseen = 4-swap orders never trained on).
  cache: write the carried b of every frame into latent caches as smt_z/<name> (for train_sd3fm.py --memory-key).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "cache", "depth"])
p.add_argument("--target", choices=["bstar", "privileged"], default="bstar",
               help="privileged (diagnostic upper bound): regress one-hot(true ball cup), D = 3, instead of b*; "
                    "the regression learns the posterior mean")
p.add_argument("--bottleneck", default="outputs/ball_bottleneck/smtdec_b8_beta0.001")
p.add_argument("--smt", default="sg04s_smt_reward_unif0p1_s0")
p.add_argument("--name", default="bpost_b8_s0")
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--device", default="cuda:1")
p.add_argument("--cache", nargs="+", default=[])
p.add_argument("--target-key", default=None, help="b* from this (N, 8) array of the train cache instead of mu(h(z)) "
               "of the stage-1 bottleneck, e.g. smt_z/<ft run>_bstar")
p.add_argument("--d", type=int, default=8, help="dimension of the carried code (= the --target-key array's width); "
               "512 for the raw annealed memory centre (2026-12-04)")
p.add_argument("--frames", type=int, choices=[1, 3], default=3, help="newest frames the updater sees per step "
               "(ablation 2026-12-04: 1 = x_t only)")
p.add_argument("--update", choices=["residual", "fresh"], default="residual", help="b_t = b_{t-1} + MLP(...) or "
               "b_t = MLP(...) (ablation 2026-12-04)")
p.add_argument("--readout-only", action="store_true", help="train cmd: load outputs/ball_post/<name>/updater.pt, "
               "skip training, redo the read-out")
p.add_argument("--init", default=None, help="start from outputs/ball_post/<init>/updater.pt")
p.add_argument("--align-labels", default=None, help="VLM ball labels [{ep, t, cls}] -> align + uniformity on the carried "
               "b at those frames, on top of the b* MSE (docs/CARRIED_B.md §9)")
p.add_argument("--coef-align", type=float, default=1.0)
p.add_argument("--coef-unif-b", type=float, default=1.0)
p.add_argument("--align-batch", type=int, default=96)
p.add_argument("--coef-hsic-t", type=float, default=0.0, help="> 0: + coef * normalised HSIC(b, t) over frames after "
               "the start lift: b independent of the time index (the ball cup is uniform at every t in the data)")
p.add_argument("--hsic-frames", type=int, default=1024)
p.add_argument("--time-bin", type=int, default=0, help="> 0: uniformity only over labelled frames in the same "
               "frame-index bin t // time_bin (time-matched; align stays across all times)")
a = p.parse_args()
dev = torch.device(a.device)
OUT = ROOT / "outputs/ball_post" / a.name
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_CACHE = ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"
D = a.d if a.target == "bstar" else 3


class Enc(nn.Module):
    def __init__(s, lm, ls, d=128):
        super().__init__()
        s.register_buffer("lm", lm); s.register_buffer("ls", ls)
        s.c = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                            nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))

    def forward(s, x):
        sh = x.shape[:-3]
        return s.c(((x.float() - s.lm) / s.ls).reshape(-1, 16, 8, 8)).reshape(*sh, -1)


class Updater(nn.Module):
    def __init__(s, lm, ls):
        super().__init__()
        s.enc = Enc(lm, ls)
        s.b0 = nn.Parameter(torch.zeros(D))
        s.f = nn.Sequential(nn.Linear(D + a.frames * 128 + 3, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D))

    def run(s, lat, act):
        """lat (B, T, 16, 8, 8) raw (rows past an episode's end repeat its last frame), act (B, T, 3) -> b (B, T, D)."""
        e = s.enc(lat)
        e2 = torch.cat([e[:, :1], e[:, :1], e], 1)                              # x_{t-2}, x_{t-1} clamp at frame 0
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)           # a_{t-1}
        b = s.b0.expand(lat.shape[0], -1)
        out = []
        for t in range(lat.shape[1]):
            fr = [e2[:, t], e2[:, t + 1], e2[:, t + 2]] if a.frames == 3 else [e2[:, t + 2]]
            u = s.f(torch.cat([b, *fr, ap[:, t]], -1))
            b = b + u if a.update == "residual" else u
            out.append(b)
        return torch.stack(out, 1)


def rows(starts, lengths, eps, T):
    return starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])


def carried(net, lat_all, act_all, starts, lengths, chunk=256):
    """Carried b for every frame of a cache (N, D)."""
    N = int(starts[-1] + lengths[-1]); B = np.zeros((N, D), np.float32)
    order = np.argsort(lengths)
    with torch.no_grad():
        for i in range(0, len(order), chunk):
            eps = order[i:i + chunk]; T = int(lengths[eps].max()); idx = rows(starts, lengths, eps, T)
            b = net.run(lat_all[torch.from_numpy(idx)].to(dev), act_all[torch.from_numpy(idx)].to(dev)).cpu().numpy()
            for r, ep in enumerate(eps):
                B[starts[ep]:starts[ep] + lengths[ep]] = b[r, :lengths[ep]]
    return B


g = zarr.open_group(TRAIN_CACHE, mode="r")
ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
LAT = torch.from_numpy(g["latents"][:]); ACT = torch.from_numpy(g["action"][:].astype(np.float32))
lm = LAT[:200000].float().mean((0, 2, 3)).view(1, 16, 1, 1); ls = LAT[:200000].float().std((0, 2, 3)).view(1, 16, 1, 1)
net = Updater(lm, ls).to(dev)

if a.cmd == "cache":
    ck = torch.load(OUT / "updater.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for cache in a.cache:
        c = zarr.open_group(str(ROOT / cache), mode="a")
        e_ = c["episode_ends"][:].astype(np.int64); s_ = np.r_[0, e_[:-1]]
        B = carried(net, torch.from_numpy(c["latents"][:]), torch.from_numpy(c["action"][:].astype(np.float32)), s_, e_ - s_)
        arr = c.create_dataset(f"smt_z/{a.name}", data=B.astype(np.float16), chunks=(65536, D), overwrite=True)
        arr.attrs.update(dict(run=f"outputs/ball_post/{a.name}", checkpoint="updater.pt", step=int(ck["step"]),
                              git_commit=commit, d=D, definition="b_t carried by the ball posterior updater over frames "
                              "0..t (scripts/ball_post_updater_sg.py); target mu(h(z_t)) of " + a.bottleneck))
        print(f"{cache}: smt_z/{a.name} {B.shape}", flush=True)
    sys.exit()

# ---- targets b*_t = mu(h(z_t))
sys.path.insert(0, str(ROOT / "src"))
hsd = torch.load(ROOT / a.bottleneck / "net.pt", map_location="cpu")
h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * 8))
h.load_state_dict({k[2:]: v for k, v in hsd.items() if k.startswith("h.")})
Zc = torch.from_numpy(g[f"smt_z/{a.smt}"][:])
with torch.no_grad():
    BSTAR = torch.cat([h(Zc[i:i + 65536].float()).chunk(2, -1)[0] for i in range(0, len(Zc), 65536)])   # (N, 8)
if a.target_key:                       # stage-1.5 targets (scripts/cache_ft_b_targets.py): the fine-tuned teacher's b*
    BSTAR = torch.from_numpy(g[a.target_key][:].astype(np.float32))
    print(f"targets from {a.target_key}", flush=True)
    assert BSTAR.shape[1] == D, f"--d {D} but {a.target_key} has width {BSTAR.shape[1]}"
BALL_ALL = torch.from_numpy(zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")["ball_slot"][:]
                            .astype(np.int64))
BT = BSTAR if a.target == "bstar" else torch.nn.functional.one_hot(BALL_ALL, 3).float()     # target per frame
print("targets", BT.shape, "per-dim var", [round(float(x), 3) for x in BT.var(0)], flush=True)


def static_rows():
    st_ = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
    sel_ = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
    gi_ = []
    for ep in sel_:
        lo, hi = int(starts[ep]), int(ends[ep])
        rgb = st_["rgb"][lo:hi].astype(np.float32)
        d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
        moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
        gi_ += [lo + t for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved))]
    return np.array(gi_)


def predictor():
    """b -> ball cup: argmax for the privileged target, else a 15-NN classifier fitted on b* of the monitor static
    frames (the same read-out as the stage-2 metrics)."""
    if a.target == "privileged":
        return lambda X: X.argmax(1)
    from sklearn.neighbors import KNeighborsClassifier
    gi_ = static_rows()
    clf_ = KNeighborsClassifier(15).fit(BSTAR[gi_].numpy(), BALL_ALL[gi_].numpy())
    return clf_.predict


def depth_readout(net, predict):
    """Ball cup from the carried b at the eval-v2 context end (the last swap frame), by swap count 0-10; seen = the
    swap sequence occurs in train04s."""
    G = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
    C = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="r")
    e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]
    keep = np.flatnonzero(G["n_swaps"][:] <= 10)
    Bl = carried(net, torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
    last = Bl[s2[keep] + G["context_len"][:][keep] - 1]
    ok = predict(last) == G["final_slot"][:][keep]
    Tz = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
    tn, tp = Tz["n_swaps"][:], Tz["swap_pairs"][:]
    train_seq = {tuple(map(tuple, tp[i][:tn[i]])) for i in range(len(tn))}
    n = G["n_swaps"][:][keep]; sp = G["swap_pairs"][:][keep]
    seen = np.array([tuple(map(tuple, sp[i][:n[i]])) in train_seq for i in range(len(keep))])
    out = {"0-4 seen": ok[seen & (n <= 4)].mean(), "4 unseen": ok[~seen & (n == 4)].mean()}
    for k in range(5, 11):
        out[str(k)] = ok[n == k].mean()
    out["5-10"] = ok[n >= 5].mean()
    return {k: round(float(v), 3) for k, v in out.items()}


if a.cmd == "depth":
    ck = torch.load(OUT / "updater.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    res = depth_readout(net, predictor())
    json.dump(res, open(OUT / "depth.json", "w"), indent=1)
    print(json.dumps(res)); sys.exit()

tr_eps = np.arange(6700); mon_eps = np.arange(6700, 7200)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(a.steps, 1), pct_start=0.05)
rs = np.random.default_rng(0); t0 = time.time()


def nhsic(x, y):
    """Normalised HSIC (0 = independent) between x (n, dx) and y (n, dy), Gaussian kernels, median bandwidth."""
    def gram(z):
        d2 = torch.cdist(z, z).pow(2)
        return torch.exp(-d2 / d2.detach().median().clamp(min=1e-6))
    n = len(x); H = torch.eye(n, device=x.device) - 1.0 / n
    K, L = H @ gram(x) @ H, H @ gram(y) @ H
    return (K * L).sum() / ((K * K).sum().sqrt() * (L * L).sum().sqrt() + 1e-8)


HS = {}


def ep_loss(eps):
    T = int(lengths[eps].max()); idx = torch.from_numpy(rows(starts, lengths, eps, T))
    b = net.run(LAT[idx].to(dev), ACT[idx].to(dev))
    v = (torch.arange(T)[None] < torch.from_numpy(lengths[eps])[:, None]).to(dev).float()
    err = (b - BT[idx].to(dev)).pow(2).sum(-1)
    loss = (err * v).sum() / v.sum()
    if a.coef_hsic_t > 0 and net.training:     # b independent of the time index t (frames after the start lift, t >= 14)
        tt = torch.arange(T, device=dev)[None].expand(len(eps), -1)
        ok = (v > 0) & (tt >= 14)
        sel = torch.nonzero(ok.reshape(-1)).squeeze(1)
        sel = sel[torch.randperm(len(sel), device=dev)[:a.hsic_frames]]
        h_ = nhsic(b.reshape(-1, b.shape[-1])[sel].float(), (tt.reshape(-1)[sel].float() / 76.0)[:, None])
        HS["hsic_t"] = float(h_)
        loss = loss + a.coef_hsic_t * h_
    return loss


ALIGN = None
if a.align_labels:                                                       # VLM labels (scripts/build_vlm_ball_labels_sg.py)
    ALIGN = json.load(open(ROOT / a.align_labels))
    print(f"align labels: {len(ALIGN)}; classes {np.bincount([r['cls'] for r in ALIGN], minlength=3).tolist()}",
          flush=True)
if a.init:
    net.load_state_dict(torch.load(ROOT / "outputs/ball_post" / a.init / "updater.pt", map_location="cpu",
                                   weights_only=False)["model"])
    print(f"initialised from {a.init}", flush=True)


def align_loss():
    """Align (mean |b_i - b_j|^2 over same-class pairs) + uniformity (log mean exp(-2 |b_i - b_j|^2) over all pairs) on
    the unit-normalised carried b at the labelled frames; the episodes are unrolled from frame 0 (BPTT)."""
    pick = rs.choice(len(ALIGN), min(a.align_batch, len(ALIGN)), replace=False)
    eps = np.array([ALIGN[i]["ep"] for i in pick]); tt = torch.tensor([ALIGN[i]["t"] for i in pick], device=dev)
    c = torch.tensor([ALIGN[i]["cls"] for i in pick], device=dev)
    T = int(lengths[eps].max()); idx = torch.from_numpy(rows(starts, lengths, eps, T))
    b = net.run(LAT[idx].to(dev), ACT[idx].to(dev))[torch.arange(len(pick), device=dev), tt]
    b = nn.functional.normalize(b.float(), dim=-1)
    d2 = torch.cdist(b, b).pow(2); off = ~torch.eye(len(pick), dtype=torch.bool, device=dev)
    same = (c[:, None] == c[None]) & off
    push = off
    if a.time_bin > 0:                         # time-matched uniformity: push apart only frames from the same time bin
        tb = tt // a.time_bin
        push = off & (tb[:, None] == tb[None])
    return d2[same].mean(), torch.log(torch.exp(-2 * d2[push]).mean())


if a.readout_only:
    net.load_state_dict(torch.load(OUT / "updater.pt", map_location="cpu", weights_only=False)["model"])
for step in range(1, (0 if a.readout_only else a.steps) + 1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ep_loss(rs.choice(tr_eps, a.batch, replace=False))
        if ALIGN is not None:
            la, lu = align_loss()
            loss = loss + a.coef_align * la + a.coef_unif_b * lu
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == a.steps:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vl = float(ep_loss(mon_eps[:256]))
        net.train()
        extra = dict(align=round(float(la), 4), unif=round(float(lu), 4)) if ALIGN is not None else {}
        extra.update({k: round(v, 4) for k, v in HS.items()})
        print(json.dumps(dict(step=step, train_loss=round(float(loss), 4), monitor_mse=round(vl, 4), **extra,
                              target_var=round(float(BT.var(0).sum()), 4), s=round(time.time() - t0))), flush=True)
if not a.readout_only:
    torch.save(dict(model=net.state_dict(), step=a.steps, args=vars(a)), OUT / "updater.pt")

# ---- read-out
net.eval()
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
sel = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
gi, ball = [], []
for ep in sel:
    lo, hi = int(starts[ep]), int(ends[ep])
    rgb = st["rgb"][lo:hi].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
        gi.append(lo + t); ball.append(int(st["ball_slot"][lo + t]))
gi, ball = np.array(gi), np.array(ball)
s_ = starts[sel]; l_ = lengths[sel]
Bm = carried(net, LAT[np.concatenate([np.arange(s, s + l) for s, l in zip(s_, l_)])],
             ACT[np.concatenate([np.arange(s, s + l) for s, l in zip(s_, l_)])], np.r_[0, np.cumsum(l_)[:-1]], l_)
loc = {g_: i for i, g_ in enumerate(np.concatenate([np.arange(s, s + l) for s, l in zip(s_, l_)]))}
Bc = Bm[[loc[x] for x in gi]]; Bt = BT[gi].numpy()
clf = KNeighborsClassifier(15).fit(Bt, ball)
res = dict(name=a.name, steps=a.steps, static_frames=int(len(gi)),
           ball_from_target_bstar=float(clf.score(Bt, ball)), ball_from_carried_b=float(clf.score(Bc, ball)),
           mse_carried_vs_target_static=float(((Bc - Bt) ** 2).sum(1).mean()))
for side in ("seen", "unseen"):
    G = zarr.open_group(ROOT / f"data/shellgame_lifts_{side}.zarr", mode="r")
    C = zarr.open_group(ROOT / f"data/cache/shellgame_lifts_{side}_sd3_64px.zarr", mode="r")
    e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]; L2 = G["context_len"][:].astype(np.int64)
    Bl = carried(net, torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
    last = Bl[s2 + L2 - 1]; fin = G["final_slot"][:]
    bz = None
    if a.target == "bstar" and D == 8:     # the stage-1 bottleneck's code of z (8-d only)
        zl = torch.from_numpy(C[f"smt_z/{a.smt}"][:][s2 + L2 - 1]).float()
        with torch.no_grad():
            bz = float(clf.score(h(zl).chunk(2, -1)[0].numpy(), fin))
    res[f"lifts_{side}"] = dict(n=int(len(fin)), ball_from_carried_b=float(clf.score(last, fin)), ball_from_bstar_of_z=bz)
res["depth_eval_v2"] = depth_readout(net, predictor())
# read-out fitted on the carried b itself (100 held-out episodes; true cups, evaluation only), scored elsewhere
epi = np.array([np.searchsorted(ends, x, side="right") for x in gi])
fit = np.isin(epi, sel[:100])
clf2 = KNeighborsClassifier(15).fit(Bc[fit], ball[fit])
res["selffit_static_heldout"] = float(clf2.score(Bc[~fit], ball[~fit]))
res["depth_eval_v2_selffit"] = depth_readout(net, clf2.predict)
# how much b says about time: 15-NN of the 8-frame bin of t from b (same split; chance = most common bin)
tb = (gi - starts[epi]) // 8
clf3 = KNeighborsClassifier(15).fit(Bc[fit], tb[fit])
res["time_bin_from_b"] = float(clf3.score(Bc[~fit], tb[~fit]))
res["time_bin_chance"] = float(np.bincount(tb[~fit]).max() / (~fit).sum())
json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
