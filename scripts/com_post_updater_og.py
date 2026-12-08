"""Stage 2 (DMT, DAgger Memory Training) of the carried-b recipe on the CoM bar (OGBar v4, frameskip 5; user 2026-11-21).

Port of scripts/ball_post_updater_sg.py: b_t = b_{t-1} + MLP([b_{t-1}, enc(x_{t-2}), enc(x_{t-1}), enc(x_t), a_{t-1}]),
b_{-1} learned; b (d = 8) is the only state carried. Target b*_t = mu(h(z_t)) of outputs/com_bottleneck/<bottleneck>
(frozen SMT z of logdir/smt_sd3/<smt>). Whole episodes (up to 200 steps) unrolled from step 0 on the updater's own b,
loss = mean over steps of |b_t - b*_t|^2. Training episodes 0-4,499; monitor 4,500-4,999.

  train: fit; read-out (privileged c, evaluation only): CoM offset from the carried b by 15-NN regression (5-fold by
         episode, held-out episodes), R^2 before any probe / after 1 / after >= 2 probe holds.
  cache: carried b of every k5 step -> data/cache/ogbar_v4_k5_sd3_64px.zarr smt_z/<name>, and expanded to every raw
         frame (raw frame f of an episode gets the b of step floor(f / 5), which has seen raw frames 0, 5, .., <= f)
         -> data/cache/ogbar_v4_train_sd3_64px.zarr smt_z/<name> (for train_sd3fm.py --memory-key).
"""
import os as _os
OGV = _os.environ.get("OGBAR_VER", "v4")   # OGBar store version: v4, or v5 = two-tone bar (2026-12-02)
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
sys.path.insert(0, str(ROOT / "src"))
p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "cache"])
p.add_argument("--bottleneck", default="outputs/com_bottleneck/og_b8_infomog")
p.add_argument("--smt", default="ogv4k5_smt_reward_unif0p1_s0")
p.add_argument("--name", default="ogpost_infomog_b8_s0")
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--train-episodes", default="0:4500", help="'a:b' episodes DMT trains on (where b* is meaningful)")
p.add_argument("--device", default="cuda:0")
p.add_argument("--code-run", default=None, help="episode-code WM run (train_sd3fm.py --episode-code, 2026-11-24): target "
               "b*_t = its EMA code of the episode at every step (label-free), instead of the SMT bottleneck's mu(h(z))")
p.add_argument("--target-key", default=None, help="k5-cache array smt_z/<name> as the target b*_t itself (e.g. the raw "
               "512-d belief centre of a KL-anneal stage, scripts/rate_bstar_from_ckpt.py --raw; docs/KL_ANNEAL_METHOD.md)")
p.add_argument("--cell", choices=["residual", "gru"], default="residual", help="state update (2026-12-06 accumulation "
               "ablation): residual b + MLP(.) (unbounded), or a GRU cell b = s * h, h = GRUCell(x, b / s), |h| < 1, with a "
               "fixed per-dim bound s = 1.5 x max |target| over the training targets (bounded at any length)")
p.add_argument("--state-noise", type=float, default=0.0, help="DMT with state noise (DART-style): Gaussian noise added to "
               "the carried b before every step during training, std = this x the pooled per-dim std of the targets, the "
               "same in every dimension; the targets stay clean")
p.add_argument("--stitch", type=int, default=1, help="longer DMT: each training sequence = this many random training "
               "episodes back to back, the state carried across the joins (targets stay per episode)")
a = p.parse_args()
dev = torch.device(a.device)
torch.manual_seed(0)
OUT = ROOT / "outputs/com_post" / a.name; OUT.mkdir(parents=True, exist_ok=True)
K5 = ROOT / f"data/cache/ogbar_{OGV}_k5_sd3_64px.zarr"; RAW = ROOT / f"data/cache/ogbar_{OGV}_train_sd3_64px.zarr"
CODES = None
if a.code_run:
    _ck = torch.load(ROOT / a.code_run / "final_ema.pt", map_location="cpu", weights_only=False)
    CODES = {k.removeprefix("_orig_mod."): v for k, v in _ck["ema"].items()}["codes.weight"].float()
g = zarr.open_group(K5, mode="r")
D = 8 if CODES is None else CODES.shape[1]
if a.target_key:
    D = g[a.target_key].shape[1]
ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
LAT = torch.from_numpy(g["latents"][:]); ACT = torch.from_numpy(g["action"][:].astype(np.float32))
A_DIM = ACT.shape[1]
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


class Updater(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = Enc(); s.cell = a.cell
        if s.cell == "gru":
            s.gru = nn.GRUCell(3 * 128 + A_DIM, D)
            s.register_buffer("s", torch.ones(D)); s.h0 = nn.Parameter(torch.zeros(D))
        else:
            s.b0 = nn.Parameter(torch.zeros(D))
            s.f = nn.Sequential(nn.Linear(D + 3 * 128 + A_DIM, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                nn.Linear(256, D))

    def b_init(s, n):
        return (s.s * torch.tanh(s.h0) if s.cell == "gru" else s.b0).expand(n, -1)

    def step(s, b, x):
        if s.cell == "gru":
            with torch.autocast("cuda", enabled=False):          # keep the carried state in float32
                h = (b.float() / s.s).clamp(-0.999, 0.999)
                return s.s * s.gru(x.float(), h)
        return b + s.f(torch.cat([b, x], -1))

    def run(s, lat, act, first=None, noise=0.0):
        """lat (B, T, ..), act (B, T, A); first (B, T) bool = step t starts an episode (stitched sequences: the frame
        window restarts and the previous action is zero there); noise = state-noise std added before every step."""
        e = s.enc(lat); B, T = e.shape[:2]
        if first is None:
            first = torch.zeros(B, T, dtype=torch.bool, device=e.device); first[:, 0] = True
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1) * (~first)[..., None]
        tt = torch.arange(T, device=e.device).expand(B, T)
        st = torch.cummax(torch.where(first, tt, torch.zeros_like(tt)), 1).values        # start of the current episode
        bi = torch.arange(B, device=e.device)
        b = s.b_init(B); out = []
        for t in range(T):
            win = [e[bi, torch.maximum(tt[:, t] - k, st[:, t])] for k in (2, 1, 0)]   # frames t-2, t-1, t (clamped)
            if noise > 0:
                b = b + noise * torch.randn_like(b)
            b = s.step(b, torch.cat([*win, ap[:, t]], -1)); out.append(b)
        return torch.stack(out, 1)


def rows(eps, T):
    return starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])


def carried(net, eps_all=None, chunk=256):
    N = int(ends[-1]); B = np.zeros((N, D), np.float32)
    order = np.argsort(lengths) if eps_all is None else eps_all
    with torch.no_grad():
        for i in range(0, len(order), chunk):
            eps = order[i:i + chunk]; T = int(lengths[eps].max()); idx = torch.from_numpy(rows(eps, T))
            b = net.run(LAT[idx].to(dev), ACT[idx].to(dev)).cpu().numpy()
            for r, ep in enumerate(eps):
                B[starts[ep]:starts[ep] + lengths[ep]] = b[r, :lengths[ep]]
    return B


net = Updater().to(dev)
if a.cmd == "cache":
    ck = torch.load(OUT / "updater.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    B = carried(net)
    attrs = dict(run=f"outputs/com_post/{a.name}", checkpoint="updater.pt", step=int(ck["step"]), git_commit=commit, d=D,
                 definition="b carried by the OGBar DMT updater over k5 steps (scripts/com_post_updater_og.py); target "
                 + (a.target_key if a.target_key else "mu(h(z)) of " + a.bottleneck if CODES is None
                 else "episode code of " + a.code_run))
    c5 = zarr.open_group(K5, mode="a")
    c5.create_dataset(f"smt_z/{a.name}", data=B.astype(np.float16), chunks=(65536, D), overwrite=True).attrs.update(attrs)
    cr = zarr.open_group(RAW, mode="a")
    re_ = cr["episode_ends"][:].astype(np.int64); rs_ = np.r_[0, re_[:-1]]
    Braw = np.zeros((int(re_[-1]), D), np.float16)
    for ep in range(len(re_)):
        f = np.arange(re_[ep] - rs_[ep])
        Braw[rs_[ep]:re_[ep]] = B[starts[ep] + np.minimum(f // 5, lengths[ep] - 1)]
    cr.create_dataset(f"smt_z/{a.name}", data=Braw, chunks=(65536, D), overwrite=True).attrs.update(
        {**attrs, "expanded_from_k5": True})
    print("cached", B.shape, Braw.shape, flush=True)
    sys.exit()

if a.target_key:
    BT = torch.from_numpy(g[a.target_key][:]).float()
elif CODES is not None:                       # episode code repeated over the episode's k5 steps
    assert len(CODES) == len(ends), (CODES.shape, len(ends))
    BT = CODES.repeat_interleave(torch.from_numpy(lengths), 0)
else:
    hsd = torch.load(ROOT / a.bottleneck / "net.pt", map_location="cpu")
    h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * D))
    h.load_state_dict({k[2:]: v for k, v in hsd.items() if k.startswith("h.")})
    Zc = torch.from_numpy(g[f"smt_z/{a.smt}"][:])
    with torch.no_grad():
        BT = torch.cat([h(Zc[i:i + 65536].float()).chunk(2, -1)[0] for i in range(0, len(Zc), 65536)])
print("targets", BT.shape, "per-dim var", [round(float(x), 3) for x in BT.var(0)], flush=True)

tr_eps = np.arange(*(int(v) for v in a.train_episodes.split(":"))); mon_eps = np.arange(4500, 5000)
NOISE = a.state_noise * float(BT[starts[tr_eps[0]]:ends[tr_eps[-1]]].std(0).pow(2).mean().sqrt())
if a.cell == "gru":
    with torch.no_grad():
        sv = 1.5 * BT[starts[tr_eps[0]]:ends[tr_eps[-1]]].abs().amax(0).clamp_min(1e-4)          # computed on the CPU
        h0v = torch.atanh((BT[torch.from_numpy(starts[tr_eps])].mean(0) / sv).clamp(-0.99, 0.99))   # start at the mean first target
        net.s.copy_(sv); net.h0.copy_(h0v)
print("cell", a.cell, "state noise std", NOISE, "stitch", a.stitch, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(a.steps, 1), pct_start=0.05)
rs = np.random.default_rng(0); t0 = time.time()


def ep_loss(eps, noise=0.0):
    """eps (B,) episodes, or (B, k) = k episodes back to back per sequence (--stitch)."""
    eps = np.asarray(eps).reshape(len(eps), -1)
    seqs = [np.concatenate([np.arange(starts[e], ends[e]) for e in row]) for row in eps]
    fst = [np.concatenate([np.arange(lengths[e]) == 0 for e in row]) for row in eps]
    L = np.array([len(q) for q in seqs]); T = int(L.max())
    idx = torch.from_numpy(np.stack([np.r_[q, np.full(T - len(q), q[-1])] for q in seqs]))
    first = torch.from_numpy(np.stack([np.r_[f, np.zeros(T - len(f), bool)] for f in fst])).to(dev)
    b = net.run(LAT[idx].to(dev), ACT[idx].to(dev), first=first, noise=noise)
    v = (torch.arange(T)[None] < torch.from_numpy(L)[:, None]).to(dev).float()
    return (((b - BT[idx].to(dev)).pow(2).sum(-1)) * v).sum() / v.sum()


for step in range(1, a.steps + 1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ep_loss(rs.choice(tr_eps, (a.batch, a.stitch), replace=False), noise=NOISE)
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == a.steps:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vl = float(ep_loss(mon_eps[:128]))
        net.train()
        print(json.dumps(dict(step=step, train_loss=round(float(loss), 4), monitor_mse=round(vl, 4),
                              target_var=round(float(BT.var(0).sum()), 4), s=round(time.time() - t0))), flush=True)
torch.save(dict(model=net.state_dict(), step=a.steps, args=vars(a)), OUT / "updater.pt")

# ---- read-out (privileged c and probe timing, evaluation only)
from ogbar.tilt import probe_events  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

net.eval()
st = zarr.open_group(ROOT / f"data/ogbar_{OGV}_train.zarr", mode="r")
raw_starts = np.r_[0, st["episode_ends"][:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
com = st["com_offset"]
ri, cs, eps_, nev = [], [], [], []
for e in mon_eps:
    he = sorted(q["hold_end"] for q in probe_events(st, e, raw_starts, SN, GN))
    c = float(com[raw_starts[e]])
    for j in range(lengths[e]):
        ri.append(starts[e] + j); cs.append(c); eps_.append(e); nev.append(int(np.searchsorted(he, 5 * j, side="right")))
ri, cs, eps_, nev = map(np.array, (ri, cs, eps_, nev))
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402
RI = g["raw_index"][:]
bp = st["bar_pos"].get_orthogonal_selection((RI[ri],)).astype(np.float64)
ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((RI[ri],)).astype(np.float64))
sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
Bc = carried(net, mon_eps)[ri]; Bt = BT[ri].numpy()
res = dict(name=a.name, target_key=a.target_key, bottleneck=a.bottleneck, code_run=a.code_run, steps=a.steps, train_episodes=a.train_episodes)
for tag, X in [("carried_b", Bc), ("target_bstar", Bt)]:
    for tname, y in (("c", cs), ("c_view", cs * sgn), ("abs_c", np.abs(cs))):
        pred = np.zeros(len(ri))
        for tr, te in GroupKFold(5).split(X, y, eps_):
            pred[te] = KNeighborsRegressor(15).fit(X[tr][::4], y[tr][::4]).predict(X[te])
        for name, m in [("all", np.ones(len(ri), bool)), ("before_any_probe", nev == 0), ("after_1_probe", nev == 1),
                        ("after_2plus_probes", nev >= 2)]:
            res[f"{tag}_{tname}_r2_{name}"] = float(1 - ((pred[m] - y[m]) ** 2).mean() / y[m].var())
            if tname == "c":
                res[f"{tag}_c_mae_cm_{name}"] = float(np.abs(pred[m] - y[m]).mean() * 100)
res["mse_carried_vs_target"] = float(((Bc - Bt) ** 2).sum(1).mean())
# Accumulation test (2026-12-06): held-out episodes 4 at a time back to back (state carried across the joins, ~800 steps);
# squared error to the per-episode targets by position in the long sequence; |b| growth; same for single episodes.
with torch.no_grad():
    E4 = mon_eps[:500 // 4 * 4].reshape(-1, 4); err_pos, nb = [], []
    for i in range(0, len(E4), 32):
        rows_ = E4[i:i + 32]
        seqs = [np.concatenate([np.arange(starts[e], ends[e]) for e in r]) for r in rows_]
        fst = [np.concatenate([np.arange(lengths[e]) == 0 for e in r]) for r in rows_]
        L = np.array([len(q) for q in seqs]); T = int(L.max())
        idx = torch.from_numpy(np.stack([np.r_[q, np.full(T - len(q), q[-1])] for q in seqs]))
        first = torch.from_numpy(np.stack([np.r_[f, np.zeros(T - len(f), bool)] for f in fst])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb = net.run(LAT[idx].to(dev), ACT[idx].to(dev), first=first).float()
        er = (bb - BT[idx].to(dev)).pow(2).sum(-1).cpu().numpy(); nn_ = bb.norm(dim=-1).cpu().numpy()
        for r in range(len(rows_)):
            err_pos.append(er[r, :L[r]]); nb.append(nn_[r, :L[r]])
for lo, hi in ((0, 200), (200, 400), (400, 600), (600, 1000)):
    x = np.concatenate([q[lo:hi] for q in err_pos if len(q) > lo]); y = np.concatenate([q[lo:hi] for q in nb if len(q) > lo])
    res[f"stitch4_mse_steps_{lo}_{hi}"] = float(x.mean()) if len(x) else None
    res[f"stitch4_max_norm_steps_{lo}_{hi}"] = float(y.max()) if len(y) else None
res["target_norm_p99"] = float(np.percentile(np.linalg.norm(Bt, axis=1), 99))
res["cell"], res["state_noise"], res["stitch"] = a.cell, a.state_noise, a.stitch
json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
