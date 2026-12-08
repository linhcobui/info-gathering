"""Slow-feature error on OGBar v4 SD3 latents (docs/SLOW_ERROR.md): can a label-free map turn P_ctx's latent error into
an error that tracks the hidden-state (tilt) error?

    pixi run python scripts/slow_error.py bench      # stage 0: P_ctx predictions on held-out lifts + non-lift chunks
    pixi run python scripts/slow_error.py linear     # stage 1: the paper's linear P_slow (dt 1 and 5) + decodability
    pixi run python scripts/slow_error.py deep       # stage 2a: nonlinear SFA (CNN, slowness + decorrelation)
    pixi run python scripts/slow_error.py jepa       # stage 2b: action-conditioned JEPA on SD3 latents, then P_slow
    pixi run python scripts/slow_error.py score      # every error variant on the bench + the pose-matched pair test

All on the 3060 Ti (--device cuda:1). Data: data/ogbar_v4_train.zarr (privileged labels: read-out / scoring only) and
the SD3 cache data/cache/ogbar_v4_train_sd3_64px.zarr. Latents x are standardised per channel with training-episode
statistics (16 x 8 x 8 = 1,024 numbers). Fitting uses training episodes 0-4499 only; everything scored is held out
(4500-4999). Outputs: outputs/slow_error/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "outputs/slow_error"
STORE, CACHE = "data/ogbar_v4_train.zarr", "data/cache/ogbar_v4_train_sd3_64px.zarr"
PCTX = "logdir/sd3fm/ogv4_sd3fm_h8f16_s0"
N_TRAIN_EP = 4500

g = zarr.open_group(ROOT / STORE, mode="r")
c = zarr.open_group(ROOT / CACHE, mode="r")
ENDS = g["episode_ends"][:].astype(np.int64)
STARTS = np.r_[0, ENDS[:-1]]
SN, GN = list(g.attrs["probe_stages"]), list(g.attrs["play_segments"])


def fit_episodes(n, seed=0):
    return np.sort(np.random.default_rng(seed).choice(N_TRAIN_EP, n, replace=False))


def channel_stats():
    f = OUT / "channel_stats.npz"
    if f.exists():
        d = np.load(f)
        return d["mu"], d["sd"]
    eps = fit_episodes(300, seed=1)
    x = np.concatenate([c["latents"][STARTS[e]:ENDS[e]:5].astype(np.float32) for e in eps])
    mu, sd = x.mean((0, 2, 3)), x.std((0, 2, 3))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, mu=mu, sd=sd)
    return mu, sd


MU, SD = None, None


def std_lat(x):
    """(..., 16, 8, 8) raw SD3 latents -> standardised, same shape (numpy or torch)."""
    if isinstance(x, torch.Tensor):
        return (x - torch.as_tensor(MU, device=x.device)[:, None, None]) / torch.as_tensor(SD, device=x.device)[:, None, None]
    return (x - MU[:, None, None]) / SD[:, None, None]


# ------------------------------------------------------------------------------------------------ stage 0: bench
def cmd_bench(a):
    from ogbar.tilt import TiltReader, image_tilt, probe_events
    from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae
    import_adaptive_wm()
    from flow_matching import rollout
    from model import WorldModel, model_config_from_checkpoint
    dev = torch.device(a.device)
    ck = torch.load(ROOT / PCTX / "final_ema.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    vae = load_vae(c.attrs["vae"], str(dev), c.attrs.get("vae_revision"))
    reader = TiltReader.load(ROOT / "figures/ogbar_tilt_reader/tilt_reader.pt", dev)
    seg_ep, seg_tilt = g["segment"]["episode"][:], g["segment"]["probe_tilt_deg"][:]
    rng = np.random.default_rng(0)
    events = []
    for e in range(a.first, a.last + 1):
        rows = np.where(seg_ep == e)[0]
        probes = [p for p in probe_events(g, e, STARTS, SN, GN)
                  if p["hold_end"] - p["hold_start"] + 1 >= 40 and np.isfinite(seg_tilt[rows[p["segment_idx"]]])]
        for p in probes:
            events.append(dict(ep=e, kind="lift", ctx_end=p["lift_start"] - 1, t0=p["lift_start"], t1=p["hold_end"],
                               hold_start=p["hold_start"]))
        # one lift-free chunk per probe: 32 frames with no probe lift / hold / lower in them
        s0, L = int(STARTS[e]), int(ENDS[e] - STARTS[e])
        st = g["probe_stage"][s0:s0 + L]
        busy = np.isin(st, [SN.index(n) for n in ("lift", "hold", "lower")])
        free = [t for t in range(K, L - 32) if not busy[t:t + 32].any()]
        for t in rng.choice(free, min(len(probes), len(free)), replace=False) if free else []:
            events.append(dict(ep=e, kind="free", ctx_end=int(t) - 1, t0=int(t), t1=int(t) + 31, hold_start=-1))
    print(f"{sum(e['kind'] == 'lift' for e in events)} lift events, {sum(e['kind'] == 'free' for e in events)} free",
          flush=True)
    S = a.samples
    gen = torch.Generator(dev).manual_seed(0)
    P, R, EV, T, READP, READR, TRUTH = [], [], [], [], [], [], []
    def read(lat):                                    # decode in small pieces: the 3060 Ti is shared
        lat = lat.reshape(-1, 16, 8, 8).float()
        return np.concatenate([reader.read(decode_latents(vae, z), dev) for z in lat.split(128)])
    for b0 in range(0, len(events), a.batch):
        info = events[b0:b0 + a.batch]
        Tn = max(d["t1"] - d["ctx_end"] for d in info)
        zs, ha, acts = [], [], []
        for d in info:
            s0, h = int(STARTS[d["ep"]]), d["ctx_end"]
            act = (g["action"][s0 + h - K + 1:s0 + h + Tn].astype(np.float32) - mean) / std
            act = np.concatenate([act, np.zeros((K - 1 + Tn - len(act), act.shape[1]), np.float32)])
            zs.append(c["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32))
            ha.append(act[:K - 1])
            acts.append(act[K - 1:])
        rep = lambda x: torch.from_numpy(np.stack(x)).to(dev).repeat_interleave(S, 0)
        with torch.no_grad():
            pred, _ = rollout(model, rep(zs)[:, :, None], torch.zeros(len(info) * S, K, 1, device=dev), rep(acts),
                              cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                              schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                              generator=gen, n_history=K, history_actions=rep(ha))
        pred = pred[:, :, 0].reshape(len(info), S, -1, 16, 8, 8)
        for i, d in enumerate(info):
            n = d["t1"] - d["t0"] + 1
            pz = pred[i, :, :n].transpose(0, 1)                                    # (n, S, 16, 8, 8)
            gi = np.arange(d["t0"], d["t1"] + 1) + int(STARTS[d["ep"]])
            rz = torch.from_numpy(c["latents"].get_orthogonal_selection((gi,)).astype(np.float32)).to(dev)
            P.append(pz.half().cpu().numpy())
            R.append(gi)
            EV.append(np.full(n, b0 + i))
            T.append(np.arange(d["t0"], d["t1"] + 1))
            with torch.no_grad():
                READP.append(read(pz).reshape(n, S))
                READR.append(read(rz))
            TRUTH.append(image_tilt(g["bar_pos"].get_orthogonal_selection((gi,)), g["bar_quat"].get_orthogonal_selection((gi,))))
        print(f"{b0 + len(info)}/{len(events)} events", flush=True)
    for d in events:                                   # grip point and CoM (privileged, scoring only)
        gi = int(STARTS[d["ep"]]) + max(d["hold_start"], d["t0"])
        d["s"], d["com"] = float(g["grasp_offset_s"][gi]), float(g["com_offset"][gi])
    np.savez(OUT / "bench.npz", pred=np.concatenate(P), real_idx=np.concatenate(R), event=np.concatenate(EV),
             t=np.concatenate(T), read_pred=np.concatenate(READP), read_real=np.concatenate(READR),
             truth=np.concatenate(TRUTH))
    (OUT / "bench_events.json").write_text(json.dumps(events))
    print(OUT / "bench.npz", flush=True)


# ------------------------------------------------------------------------------------------- stage 1: linear SFA
def stream_episodes(eps):
    for e in eps:
        yield c["latents"][STARTS[e]:ENDS[e]].astype(np.float32).reshape(-1, 1024)


def fit_sfa(eps, dts, dev, feat=None, dim=1024):
    """Paper eq. 3-8: whitening + slowness on consecutive (dt) within-episode differences. feat: optional map from a
    (n, 1024) numpy block of RAW latents to (n, dim) features (stage 2b fits SFA on the JEPA's features)."""
    S1, S2, n = torch.zeros(dim, dtype=torch.float64, device=dev), torch.zeros(dim, dim, dtype=torch.float64, device=dev), 0
    SD_ = {dt: torch.zeros(dim, dim, dtype=torch.float64, device=dev) for dt in dts}
    MD = {dt: 0 for dt in dts}
    for x in stream_episodes(eps):
        z = torch.from_numpy(std_lat(x.reshape(-1, 16, 8, 8)).reshape(len(x), -1)).to(dev)
        if feat is not None:
            z = feat(z)
        z = z.double()
        S1 += z.sum(0); S2 += z.T @ z; n += len(z)
        for dt in dts:
            dz = z[dt:] - z[:-dt]
            SD_[dt] += dz.T @ dz; MD[dt] += len(dz)
    mu = S1 / n
    cov = S2 / n - torch.outer(mu, mu)
    lam, V = torch.linalg.eigh(cov)
    keep = lam > 1e-4 * lam.max()
    W = V[:, keep] / lam[keep].sqrt()                                      # (dim, m)
    out = {"mu": mu.cpu().numpy(), "W": W.cpu().numpy(), "Winv": torch.linalg.pinv(W).cpu().numpy()}
    for dt in dts:
        th, Rm = torch.linalg.eigh(W.T @ (SD_[dt] / MD[dt]) @ W)            # ascending: slowest first
        out[f"R_dt{dt}"], out[f"theta_dt{dt}"] = Rm.cpu().numpy(), th.cpu().numpy()
    return out


def slow_proj(sfa, dt, k):
    """d -> P_slow difference in the ORIGINAL (standardised-latent or feature) space, paper eq. 9/12, as one matrix."""
    W, Winv, Rm = sfa["W"], sfa["Winv"], sfa[f"R_dt{dt}"][:, :k]
    return W @ Rm @ Rm.T @ Winv                                             # x - y  ->  (x - y) @ M   (row vectors)


def decodability(sfa, dt, ks, dev, feat=None):
    """Paper Fig. 3 for OGBar: linear decodability (Pearson r, held-out episodes) of actor vs scene variables from the
    k slowest coordinates. Privileged targets, read-out only."""
    from ogbar.tilt import image_tilt
    from sklearn.linear_model import RidgeCV
    tr, te = fit_episodes(200, seed=7), np.arange(4500, 4600)

    def gather(eps):
        X, Y, held = [], [], []
        for e in eps:
            sl = slice(STARTS[e], ENDS[e], 5)
            x = c["latents"][sl].astype(np.float32)
            z = torch.from_numpy(std_lat(x).reshape(len(x), -1)).to(dev)
            if feat is not None:
                z = feat(z)
            X.append(z.double().cpu().numpy())
            idx = np.arange(STARTS[e], ENDS[e], 5)
            bp, bq = g["bar_pos"].get_orthogonal_selection((idx,)), g["bar_quat"].get_orthogonal_selection((idx,))
            a_ = np.radians(image_tilt(bp, bq))
            Y.append(np.c_[g["effector_pos"].get_orthogonal_selection((idx,)), g["gripper_opening"].get_orthogonal_selection((idx,)),
                           bp, np.cos(2 * a_), np.sin(2 * a_)])
            held.append(g["probe_stage"].get_orthogonal_selection((idx,)) == SN.index("hold"))
        return np.concatenate(X), np.concatenate(Y), np.concatenate(held)
    Xtr, Ytr, _ = gather(tr)
    Xte, Yte, hte = gather(te)
    groups = {"end-effector xyz": [0, 1, 2], "gripper opening": [3], "bar position xyz": [4, 5, 6]}
    res = {}
    for k in ks:
        Rk = sfa[f"R_dt{dt}"][:, :k]
        f = lambda X: (X - sfa["mu"]) @ sfa["W"] @ Rk
        m = RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(f(Xtr), Ytr)
        P_ = m.predict(f(Xte))
        r = {name: float(np.mean([np.corrcoef(P_[:, j], Yte[:, j])[0, 1] for j in cols])) for name, cols in groups.items()}
        ang = lambda y: np.degrees(np.arctan2(y[:, 8], y[:, 7])) / 2
        r["bar tilt while held (r)"] = float(np.corrcoef(ang(P_[hte]), ang(Yte[hte]))[0, 1])
        res[k] = r
    return res


def cmd_linear(a):
    dev = torch.device(a.device)
    eps = fit_episodes(a.n_fit)
    sfa = fit_sfa(eps, (1, 5), dev)
    np.savez(OUT / "sfa_linear.npz", **sfa)
    ks = [8, 16, 32, 42, 64, 128, 256, sfa["W"].shape[1]]
    dec = {f"dt{dt}": decodability(sfa, dt, ks, dev) for dt in (1, 5)}
    (OUT / "decodability_linear.json").write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1), flush=True)


# ------------------------------------------------------------------------------------- stage 2: nonlinear maps
class Enc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                               nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
                               nn.Linear(128 * 16, 256), nn.SiLU(), nn.Linear(256, d))

    def forward(self, x):
        return self.f(x)


def train_data(n_ep, dev):
    eps = fit_episodes(n_ep, seed=3)
    X = np.concatenate([c["latents"][STARTS[e]:ENDS[e]] for e in eps])        # fp16 raw
    A = np.concatenate([c["action"][STARTS[e]:ENDS[e]] for e in eps]).astype(np.float32)
    lens = ENDS[eps] - STARTS[eps]
    off = np.r_[0, np.cumsum(lens)[:-1]]
    return torch.from_numpy(X), torch.from_numpy((A - A.mean(0)) / (A.std(0) + 1e-6)), off, lens


def sample_pairs(off, lens, dt, B, rng):
    e = rng.integers(0, len(off), B)
    t = (rng.random(B) * (lens[e] - dt)).astype(np.int64)
    return off[e] + t


def cov_penalty(z):
    z = z - z.mean(0)
    cv = (z.T @ z) / (len(z) - 1)
    return (cv - torch.diag(torch.diag(cv))).pow(2).sum() / z.shape[1]


def cmd_deep(a):
    """2a: deep SFA. Outputs z-scored over the batch (unit variance, SFA's constraint), slowness = mean squared change
    over dt frames, plus a decorrelation penalty (SFA's other constraint)."""
    dev = torch.device(a.device)
    torch.manual_seed(0)
    X, _, off, lens = train_data(a.n_ep, dev)
    m = Enc(a.d).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    log = []
    for it in range(a.steps):
        i = sample_pairs(off, lens, a.dt, a.batch, rng)
        x0 = std_lat(X[i].to(dev).float()); x1 = std_lat(X[i + a.dt].to(dev).float())
        z = m(torch.cat([x0, x1]))
        z = (z - z.mean(0)) / (z.std(0) + 1e-4)
        z0, z1 = z.chunk(2)
        slow = (z1 - z0).pow(2).mean()
        loss = slow + a.cov * cov_penalty(z)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == a.steps - 1:
            log.append(dict(step=it, slow=float(slow), loss=float(loss)))
            print(log[-1], flush=True)
    torch.save(dict(state=m.state_dict(), d=a.d, dt=a.dt, log=log), OUT / f"deep_sfa_dt{a.dt}.pt")


def cmd_jepa(a):
    """2b: a small action-conditioned JEPA on top of the frozen SD3 latent (the paper's end-to-end setting, in
    miniature): encoder phi, predictor g(phi(x_t), a_t..t+dt-1) -> phi(x_t+dt), VICReg variance + covariance terms
    against collapse. Then the paper's linear P_slow is fitted on phi's outputs."""
    dev = torch.device(a.device)
    torch.manual_seed(0)
    X, A, off, lens = train_data(a.n_ep, dev)
    m = Enc(a.d).to(dev)
    pred = nn.Sequential(nn.Linear(a.d + 5 * a.dt, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, a.d)).to(dev)
    opt = torch.optim.AdamW(list(m.parameters()) + list(pred.parameters()), 3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    log = []
    for it in range(a.steps):
        i = sample_pairs(off, lens, a.dt, a.batch, rng)
        x0 = std_lat(X[i].to(dev).float()); x1 = std_lat(X[i + a.dt].to(dev).float())
        act = torch.stack([A[i + k] for k in range(a.dt)], 1).reshape(len(i), -1).to(dev)
        z0, z1 = m(x0), m(x1)
        p = pred(torch.cat([z0, act], 1))
        sim = (p - z1).pow(2).mean()
        z = torch.cat([z0, z1])
        var = torch.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()
        loss = 25 * sim + 25 * var + 1 * cov_penalty(z)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == a.steps - 1:
            log.append(dict(step=it, pred=float(sim), var=float(var), loss=float(loss)))
            print(log[-1], flush=True)
    m.eval()
    torch.save(dict(state=m.state_dict(), d=a.d, dt=a.dt, log=log), OUT / f"jepa_dt{a.dt}.pt")
    feat = lambda z: m(z.float().reshape(-1, 16, 8, 8)).detach()
    with torch.no_grad():
        sfa = fit_sfa(fit_episodes(a.n_fit), (1, 5), dev, feat=feat, dim=a.d)
        np.savez(OUT / f"sfa_jepa_dt{a.dt}.npz", **sfa)
        dec = {f"dt{dt}": decodability(sfa, dt, [4, 8, 16, 32, sfa["W"].shape[1]], dev, feat=feat) for dt in (1, 5)}
    (OUT / f"decodability_jepa_dt{a.dt}.json").write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1), flush=True)


# --------------------------------------------------------------------------------------------------- scoring
def load_enc(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Enc(ck["d"]).to(dev).eval()
    m.load_state_dict(ck["state"])
    return m


def cmd_score(a):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from ogbar.tilt import HALF_LENGTH, angle_diff, image_tilt, probe_events, project, quat_axis_x
    dev = torch.device(a.device)
    B = np.load(OUT / "bench.npz")
    events = json.loads((OUT / "bench_events.json").read_text())
    pred = torch.from_numpy(B["pred"])                                       # (n, S, 16, 8, 8) fp16
    real = torch.from_numpy(c["latents"].get_orthogonal_selection((B["real_idx"],)).astype(np.float32))
    ev, t = B["event"], B["t"]
    kind = np.array([events[i]["kind"] for i in ev])
    held = np.array([events[i]["kind"] == "lift" and t[j] >= events[i]["hold_start"] for j, i in enumerate(ev)])
    tilt_err = np.abs(angle_diff(B["read_pred"], B["read_real"][:, None])).mean(1)   # reader vs reader, mean over draws

    # error variants: name -> function (dx standardised, (m, 1024) torch on dev) -> (m,)
    variants = {"MSE (isotropic)": lambda d: d.pow(2).sum(1)}
    sl = np.load(OUT / "sfa_linear.npz")
    for dt in (1, 5):
        for k in (8, 16, 32, 42, 64, 128):
            M = torch.from_numpy(slow_proj(sl, dt, k)).float().to(dev)
            variants[f"linear P_slow dt{dt} k{k}"] = (lambda M: lambda d: (d @ M).pow(2).sum(1))(M)
    feats = {}
    for f in sorted(OUT.glob("deep_sfa_dt*.pt")):
        m = load_enc(f, dev); feats[f.stem] = m
        variants[f"deep SFA {f.stem[-3:]} (all dims)"] = (lambda m: ("feat", m))(m)
    for f in sorted(OUT.glob("jepa_dt*.pt")):
        m = load_enc(f, dev); feats[f.stem] = m
        variants[f"JEPA {f.stem[-3:]} (all dims)"] = (lambda m: ("feat", m))(m)
        sj = np.load(OUT / f"sfa_{f.stem}.npz")
        for k in (4, 8, 16, 32):
            M = torch.from_numpy(slow_proj(sj, 5, k)).float().to(dev)
            variants[f"JEPA {f.stem[-3:]} + P_slow dt5 k{k}"] = (lambda m, M: ("featM", m, M))(m, M)

    def dist(v, x, y):
        """x, y: (m, 16, 8, 8) standardised torch on dev -> (m,) error."""
        if callable(v):
            return v((x - y).reshape(len(x), -1))
        with torch.no_grad():
            fx, fy = v[1](x), v[1](y)
        dd = fx - fy
        return (dd @ v[2]).pow(2).sum(1) if v[0] == "featM" else dd.pow(2).sum(1)

    # pose-matched pairs on held-out held frames (same image place within 3 px, same yaw within 5 deg)
    hidx, hep = [], []
    for e in range(4500, 5000):
        for q in probe_events(g, e, STARTS, SN, GN):
            ii = np.arange(q["hold_start"], q["hold_end"] + 1, 5) + int(STARTS[e])
            hidx += ii.tolist(); hep += [e] * len(ii)
    hidx, hep = np.array(hidx), np.array(hep)
    bp, bq = g["bar_pos"].get_orthogonal_selection((hidx,)).astype(np.float64), g["bar_quat"].get_orthogonal_selection((hidx,)).astype(np.float64)
    ang = image_tilt(bp, bq); ax = quat_axis_x(bq)
    mid = (project(bp + HALF_LENGTH * ax) + project(bp - HALF_LENGTH * ax)) / 2
    yaw = np.degrees(np.arctan2(ax[:, 1], ax[:, 0])) % 180
    rng = np.random.default_rng(0)
    pi, pj = [], []
    for _ in range(200):
        i, j = rng.integers(0, len(hidx), 4000), rng.integers(0, len(hidx), 4000)
        ok = (hep[i] != hep[j]) & (np.linalg.norm(mid[i] - mid[j], axis=1) < 3) & (np.abs((yaw[i] - yaw[j] + 90) % 180 - 90) < 5)
        pi += i[ok].tolist(); pj += j[ok].tolist()
    pi, pj = np.array(pi), np.array(pj)
    da = np.abs((ang[pi] - ang[pj] + 90) % 180 - 90)
    hl = torch.from_numpy(c["latents"].get_orthogonal_selection((hidx,)).astype(np.float32))
    print(f"bench: {len(set(ev[kind == 'lift']))} lift events, {len(set(ev[kind == 'free']))} free; pairs: {len(pi)}", flush=True)

    is_lift_ev = np.array([e["kind"] == "lift" for e in events])
    open_ev = np.array([abs(e["s"]) < 0.06 for e in events])
    rows = []
    for name, v in variants.items():
        E = np.zeros(len(ev))
        for s in range(0, len(ev), 4096):
            x = std_lat(real[s:s + 4096].to(dev))
            acc = 0
            for k in range(pred.shape[1]):
                acc = acc + dist(v, std_lat(pred[s:s + 4096, k].to(dev).float()), x)
            E[s:s + 4096] = (acc / pred.shape[1]).cpu().numpy()
        # per lift event: mean over its last 10 hold frames
        lifts = np.where(is_lift_ev)[0]
        Eh, Th, Ev_held = [], [], []
        for i in lifts:
            m_ = np.where((ev == i) & held)[0][-10:]
            Eh.append(E[m_].mean()); Th.append(tilt_err[m_].mean())
        Eh, Th = np.array(Eh), np.array(Th)
        rho_tilt = float(spearmanr(Eh, Th).correlation)
        share = float(E[kind == "lift"].mean() / E[kind == "free"].mean())
        heldE = np.array([E[(ev == i) & held].mean() for i in lifts])
        op = float(heldE[open_ev[lifts]].mean() / heldE[~open_ev[lifts]].mean())
        # pair test (real held frames)
        Dp = np.zeros(len(pi))
        for s in range(0, len(pi), 4096):
            Dp[s:s + 4096] = dist(v, std_lat(hl[pi[s:s + 4096]].to(dev)), std_lat(hl[pj[s:s + 4096]].to(dev))).cpu().numpy()
        small = da <= 15
        lo, hi = da <= 2, (da >= 5) & (da <= 15)
        rows.append(dict(variant=name, rho_tilt_err=rho_tilt, lift_over_free=share, open_over_predictable=op,
                         pair_rho=float(spearmanr(Dp, da).correlation),
                         pair_rho_fine=float(spearmanr(Dp[small], da[small]).correlation),
                         pair_auc_fine=float(roc_auc_score(np.r_[np.zeros(lo.sum()), np.ones(hi.sum())], np.r_[Dp[lo], Dp[hi]]))))
        print(" | ".join(f"{k}={v:.3f}" if isinstance(v, float) else str(v) for k, v in rows[-1].items()), flush=True)
    meta = dict(n_lift=int(is_lift_ev.sum()), n_free=int((~is_lift_ev).sum()), n_pairs=int(len(pi)),
                n_open=int(open_ev[is_lift_ev].sum()), tilt_err_mean=float(tilt_err[held].mean()))
    (OUT / "scores.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(OUT / "scores.json", flush=True)


def main():
    global MU, SD
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["bench", "linear", "deep", "jepa", "score"])
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--first", type=int, default=4500)
    p.add_argument("--last", type=int, default=4999)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-fit", type=int, default=1500, help="training episodes for the SFA fits")
    p.add_argument("--n-ep", type=int, default=1500, help="training episodes for the nonlinear maps")
    p.add_argument("--dt", type=int, default=5)
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--cov", type=float, default=1.0)
    a = p.parse_args()
    if a.cmd in ("deep", "jepa") and a.batch == 8:
        a.batch = 1024
    OUT.mkdir(parents=True, exist_ok=True)
    MU, SD = channel_stats()
    dict(bench=cmd_bench, linear=cmd_linear, deep=cmd_deep, jepa=cmd_jepa, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
