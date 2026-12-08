"""Improvement loop for the slow-feature error (docs/SLOW_ERROR.md §8): many label-free error variants scored on the
stage-0 bench, with the bench split by episode into DEV (4500-4749, used to choose) and TEST (4750-4999, reported).

    pixi run python scripts/slow_error_loop.py stats              # streaming second-order statistics (cached)
    pixi run python scripts/slow_error_loop.py score <group> ...  # fit + score a group of variants

Every variant is a distance E(x_hat, x) on standardised SD3 latents. Fitting never sees labels or lift segments; the
privileged tilt is used only by the scores. Rows are appended to outputs/slow_error/loop_scores.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import slow_error as se  # noqa: E402

OUT = se.OUT
SPLIT = 4750
DTS = (1, 2, 5)


# ---------------------------------------------------------------------------------------------- statistics
def cmd_stats(a):
    """Sums over 1,500 training episodes (same as stage 1): total second moment, within-episode second moment and
    difference second moments for dt in DTS. Everything else (PCA, whitening, SFA, Mahalanobis) is built from these."""
    dev = torch.device(a.device)
    D = 1024
    z64 = lambda: torch.zeros(D, D, dtype=torch.float64, device=dev)
    S1, S2, SW, n = torch.zeros(D, dtype=torch.float64, device=dev), z64(), z64(), 0
    SD_, MD = {dt: z64() for dt in DTS}, {dt: 0 for dt in DTS}
    for k, x in enumerate(se.stream_episodes(se.fit_episodes(a.n_fit))):
        z = torch.from_numpy(se.std_lat(x.reshape(-1, 16, 8, 8)).reshape(len(x), -1)).to(dev).double()
        S1 += z.sum(0); S2 += z.T @ z; n += len(z)
        zc = z - z.mean(0)
        SW += zc.T @ zc
        for dt in DTS:
            dz = z[dt:] - z[:-dt]
            SD_[dt] += dz.T @ dz; MD[dt] += len(dz)
        if k % 250 == 0:
            print(k, flush=True)
    mu = S1 / n
    out = dict(mu=mu, cov=S2 / n - torch.outer(mu, mu), covw=SW / n)
    for dt in DTS:
        out[f"cd{dt}"] = SD_[dt] / MD[dt]
    np.savez(OUT / "loop_stats.npz", **{k: v.cpu().numpy() for k, v in out.items()})
    print(OUT / "loop_stats.npz")


def stats():
    return dict(np.load(OUT / "loop_stats.npz"))


# ---------------------------------------------------------------------------------------------- bench cache
class Bench:
    def __init__(self, dev):
        from ogbar.tilt import HALF_LENGTH, angle_diff, image_tilt, probe_events, project, quat_axis_x
        self.dev = dev
        B = np.load(OUT / "bench.npz")
        self.events = json.loads((OUT / "bench_events.json").read_text())
        self.pred = torch.from_numpy(B["pred"])                                 # (n, S, 16, 8, 8) fp16, raw
        self.real = torch.from_numpy(se.c["latents"].get_orthogonal_selection((B["real_idx"],)).astype(np.float16))
        ev, t = B["event"], B["t"]
        self.ev = ev
        self.kind = np.array([self.events[i]["kind"] for i in ev])
        self.held = np.array([self.events[i]["kind"] == "lift" and t[j] >= self.events[i]["hold_start"]
                              for j, i in enumerate(ev)])
        self.tilt_err = np.abs(angle_diff(B["read_pred"], B["read_real"][:, None])).mean(1)
        self.ev_ep = np.array([e["ep"] for e in self.events])
        self.is_lift = np.array([e["kind"] == "lift" for e in self.events])
        self.open = np.array([abs(e["s"]) < 0.06 for e in self.events])
        # last 10 held frames of each lift event
        by = {}
        for j in np.where(self.held)[0]:
            by.setdefault(ev[j], []).append(j)
        self.lift_rows = {i: np.array(by[i]) for i in by}
        # pose-matched held-frame pairs, as in slow_error.cmd_score, but kept within one split
        f = OUT / "loop_pairs.npz"
        if not f.exists():
            hidx, hep = [], []
            for e in range(4500, 5000):
                for q in probe_events(se.g, e, se.STARTS, se.SN, se.GN):
                    ii = np.arange(q["hold_start"], q["hold_end"] + 1, 5) + int(se.STARTS[e])
                    hidx += ii.tolist(); hep += [e] * len(ii)
            hidx, hep = np.array(hidx), np.array(hep)
            bp = se.g["bar_pos"].get_orthogonal_selection((hidx,)).astype(np.float64)
            bq = se.g["bar_quat"].get_orthogonal_selection((hidx,)).astype(np.float64)
            ang = image_tilt(bp, bq); ax = quat_axis_x(bq)
            mid = (project(bp + HALF_LENGTH * ax) + project(bp - HALF_LENGTH * ax)) / 2
            yaw = np.degrees(np.arctan2(ax[:, 1], ax[:, 0])) % 180
            rng = np.random.default_rng(0)
            pi, pj = [], []
            for _ in range(400):
                i, j = rng.integers(0, len(hidx), 4000), rng.integers(0, len(hidx), 4000)
                ok = ((hep[i] != hep[j]) & ((hep[i] < SPLIT) == (hep[j] < SPLIT))
                      & (np.linalg.norm(mid[i] - mid[j], axis=1) < 3) & (np.abs((yaw[i] - yaw[j] + 90) % 180 - 90) < 5))
                pi += i[ok].tolist(); pj += j[ok].tolist()
            pi, pj = np.array(pi), np.array(pj)
            np.savez(f, hidx=hidx, hep=hep, pi=pi, pj=pj, da=np.abs((ang[pi] - ang[pj] + 90) % 180 - 90))
        P = np.load(f)
        self.pi, self.pj, self.da = P["pi"], P["pj"], P["da"]
        self.pair_dev = P["hep"][self.pi] < SPLIT
        self.hl = torch.from_numpy(se.c["latents"].get_orthogonal_selection((P["hidx"],)).astype(np.float16))
        print(f"bench: {self.is_lift.sum()} lifts ({(self.ev_ep[self.is_lift] < SPLIT).sum()} dev), "
              f"pairs {len(self.pi)} ({self.pair_dev.sum()} dev)", flush=True)

    def std(self, x):
        return se.std_lat(x.to(self.dev).float())

    def subset_rows(self, frac_other=0.1):
        """Every held row of every lift, plus a random fraction of all other rows (for expensive distances)."""
        rng = np.random.default_rng(0)
        return np.sort(np.where(self.held | (rng.random(len(self.ev)) < frac_other))[0])

    def score(self, name, dist, extra=None, names=None, rows=None, bs=4096, draws=None):
        """dist(xhat, x): (m, 16, 8, 8) standardised torch -> (m,) torch, or (m, V) with `names` (V variants).
        rows: only these bench rows (others NaN). draws: only the first `draws` samples."""
        n, S = self.pred.shape[:2]
        S = draws or S
        rows = np.arange(n) if rows is None else rows
        V = 1 if names is None else len(names)
        E = np.full((n, V), np.nan)
        with torch.no_grad():
            for s in range(0, len(rows), bs):
                r = torch.from_numpy(rows[s:s + bs])
                x = self.std(self.real[r])
                acc = 0
                for k in range(S):
                    acc = acc + dist(self.std(self.pred[r, k]), x).double()
                E[rows[s:s + bs]] = (acc / S).reshape(len(r), V).cpu().numpy()
            Dp = np.zeros((len(self.pi), V))
            for s in range(0, len(self.pi), bs):
                Dp[s:s + bs] = dist(self.std(self.hl[self.pi[s:s + bs]]),
                                    self.std(self.hl[self.pj[s:s + bs]])).double().reshape(-1, V).cpu().numpy()
        out = []
        for v in range(V):
            out.append(self._metrics(name if names is None else f"{name} {names[v]}", E[:, v], Dp[:, v], extra))
        return out

    def _metrics(self, name, E, Dp, extra):
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        row = dict(variant=name, **(extra or {}))
        for split, sel_ep, sel_pair in (("dev", lambda e: e < SPLIT, self.pair_dev),
                                        ("test", lambda e: e >= SPLIT, ~self.pair_dev)):
            lifts = [i for i in self.lift_rows if sel_ep(self.ev_ep[i])]
            Eh = np.array([E[self.lift_rows[i][-10:]].mean() for i in lifts])
            Th = np.array([self.tilt_err[self.lift_rows[i][-10:]].mean() for i in lifts])
            heldE = np.array([E[self.lift_rows[i]].mean() for i in lifts])
            op_ = self.open[lifts]
            fr = np.isin(self.ev, [i for i in range(len(self.events)) if sel_ep(self.ev_ep[i])])
            d, dp = self.da[sel_pair], Dp[sel_pair]
            small, lo, hi = d <= 15, d <= 2, (d >= 5) & (d <= 15)
            row[split] = dict(
                rho_tilt=float(spearmanr(Eh, Th).correlation),
                lift_free=float(np.nanmean(E[fr & (self.kind == "lift")]) / np.nanmean(E[fr & (self.kind == "free")])),
                open_pred=float(heldE[op_].mean() / heldE[~op_].mean()),
                pair_rho=float(spearmanr(dp, d).correlation),
                pair_fine=float(spearmanr(dp[small], d[small]).correlation),
                auc_fine=float(roc_auc_score(np.r_[np.zeros(lo.sum()), np.ones(hi.sum())], np.r_[dp[lo], dp[hi]])))
        dv = row["dev"]
        print(f"{name:52s} dev: rho_tilt {dv['rho_tilt']:.3f} lift/free {dv['lift_free']:5.1f} open/pred "
              f"{dv['open_pred']:.2f} pair {dv['pair_rho']:.3f} fine {dv['pair_fine']:.3f} auc {dv['auc_fine']:.3f}",
              flush=True)
        with open(OUT / "loop_scores.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return row


# ---------------------------------------------------------------------------------------------- variants
def quad_form(A, dev):
    """E = ||(xhat - x) A||^2, A (1024, r)."""
    A = torch.as_tensor(np.ascontiguousarray(A), dtype=torch.float32, device=dev)
    return lambda xh, x: ((xh - x).reshape(len(x), -1) @ A).pow(2).sum(1)


def whiten(C, p=None, rel=1e-4):
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    keep = lam > rel * lam[0]
    if p is not None:
        keep[p:] = False
    return V[:, keep] / np.sqrt(lam[keep]), V[:, keep] * np.sqrt(lam[keep])     # W (D, m), and its pseudo-inverse^T


def sfa_basis(Cw_, Cd, p=None):
    """Whiten with Cw_ (total or within-episode covariance), eigendecompose the difference covariance there.
    Returns W (D, m), Winv (m, D), R (m, m) slowest first, theta ascending."""
    W, Wi = whiten(Cw_, p)
    th, R = np.linalg.eigh(W.T @ Cd @ W)
    return W, Wi.T, R, th


def g_mse(st, dev):
    yield "MSE", {}, lambda xh, x: (xh - x).reshape(len(x), -1).pow(2).sum(1)


def g_base(st, dev):
    """Reproduce stage 1 (total-cov whitening, map back) as a check."""
    W, Winv, R, _ = sfa_basis(st["cov"], st["cd1"])
    for k in (16, 42):
        yield f"P_slow dt1 k{k} (paper, back)", dict(dt=1, k=k), quad_form(W @ R[:, :k] @ R[:, :k].T @ Winv, dev)


def g_pca(st, dev):
    """Idea A: keep only the top-p principal components before whitening (drops the noisiest directions, whose
    slowness estimates are unreliable)."""
    for p in (32, 64, 128, 256):
        W, Winv, R, _ = sfa_basis(st["cov"], st["cd1"], p)
        for k in (8, 16, 32, 64):
            if k < p:
                yield f"P_slow pca{p} dt1 k{k} back", dict(p=p, k=k), quad_form(W @ R[:, :k] @ R[:, :k].T @ Winv, dev)


def g_within(st, dev):
    """Idea D: whiten with the WITHIN-episode covariance. Per-episode constants (layout) then have no variance and
    cannot be 'slow'; the slowest directions are the ones that change during an episode, but slowly."""
    for dt in (1, 5):
        W, Winv, R, _ = sfa_basis(st["covw"], st[f"cd{dt}"])
        for k in (8, 16, 32, 42, 64, 128):
            yield f"within-ep SFA dt{dt} k{k} back", dict(dt=dt, k=k), quad_form(W @ R[:, :k] @ R[:, :k].T @ Winv, dev)
            yield f"within-ep SFA dt{dt} k{k} coord", dict(dt=dt, k=k), quad_form(W @ R[:, :k], dev)


def g_tmaha(st, dev):
    """Idea C: temporal Mahalanobis, E = d^T (C_dt + r I)^-1 d: an error counts by how many typical frame-to-frame
    steps it spans in that direction. No k; r is a ridge (fraction of the mean eigenvalue)."""
    for dt in (1, 5):
        C = st[f"cd{dt}"]
        lam, V = np.linalg.eigh(C)
        for r in (1e-3, 1e-2, 1e-1, 1.0):
            A = V / np.sqrt(lam + r * lam.mean())
            yield f"temporal Mahalanobis dt{dt} r{r:g}", dict(dt=dt, r=r), quad_form(A, dev)


def g_ratio(st, dev):
    """Idea C': soft SFA weights. In within-episode-whitened coordinates weight direction i by theta_i^-q (slow
    directions count more), instead of a hard top-k cut."""
    for dt in (1, 5):
        W, Winv, R, th = sfa_basis(st["covw"], st[f"cd{dt}"])
        th = np.maximum(th, 1e-6)
        for q in (0.5, 1.0, 2.0):
            yield f"within-ep soft SFA dt{dt} q{q:g}", dict(dt=dt, q=q), quad_form(W @ R * th ** (-q / 2), dev)


# ------------------------------------------------------------------------- nonlinear (expanded) SFA, idea B
def quad_expand(y):
    """(N, p) -> (N, p + p(p+1)/2): linear terms plus all products y_i y_j, i <= j (classic quadratic SFA)."""
    p = y.shape[1]
    iu = torch.triu_indices(p, p, device=y.device)
    return torch.cat([y, (y[:, :, None] * y[:, None, :])[:, iu[0], iu[1]]], 1)


def make_feat(kind, st, dev, p):
    """Feature map on standardised latents (n, 16, 8, 8) -> (n, L, F): L locations (1 = global)."""
    if kind == "quad":                                   # global: top-p PCA of the whole latent, then quadratic
        lam, V = np.linalg.eigh(st["cov"])
        V = torch.as_tensor(V[:, ::-1][:, :p].copy() / np.sqrt(lam[::-1][:p]), dtype=torch.float32, device=dev)
        mu = torch.as_tensor(st["mu"], dtype=torch.float32, device=dev)
        return lambda z: quad_expand((z.reshape(len(z), -1) - mu) @ V)[:, None]
    # conv: per location, the 16 channels of an s x s neighbourhood (s = 1 or 2), shared across locations
    s = int([ch for ch in kind if ch.isdigit()][0])
    def patches(z):
        if s == 1:
            return z.flatten(2).transpose(1, 2)                                  # (n, 64, 16)
        u = torch.nn.functional.unfold(z, s)                                     # (n, 16*s*s, L)
        return u.transpose(1, 2)
    if kind.startswith("convlin"):
        return patches
    # quadratic on the top-p PCA of the patch vectors (PCA from a sample of training frames)
    eps = se.fit_episodes(100, seed=11)
    zz = torch.cat([torch.from_numpy(se.std_lat(se.c["latents"][se.STARTS[e]:se.ENDS[e]:10].astype(np.float32)))
                    for e in eps]).to(dev)
    P = patches(zz).reshape(-1, patches(zz[:1]).shape[-1])
    m = P.mean(0)
    lam, V = torch.linalg.eigh(torch.cov(P.T))
    V = V.flip(1)[:, :p] / lam.flip(0)[:p].sqrt()
    def f(z):
        q = patches(z)
        n, L, F = q.shape
        return quad_expand(((q - m) @ V).reshape(n * L, -1)).reshape(n, L, -1)
    return f


def feat_stats(kind, st, dev, p, n_fit):
    f = OUT / f"loop_stats_{kind}_p{p}.npz"
    feat = make_feat(kind, st, dev, p)
    if f.exists():
        return dict(np.load(f)), feat
    F = feat(torch.zeros(1, 16, 8, 8, device=dev)).shape[-1]
    z64 = lambda: torch.zeros(F, F, dtype=torch.float64, device=dev)
    S1, S2, SW, n = torch.zeros(F, dtype=torch.float64, device=dev), z64(), z64(), 0
    SD_, MD = {dt: z64() for dt in (1, 5)}, {dt: 0 for dt in (1, 5)}
    for k, x in enumerate(se.stream_episodes(se.fit_episodes(n_fit))):
        z = torch.from_numpy(se.std_lat(x.reshape(-1, 16, 8, 8))).to(dev)
        y = torch.cat([feat(z[i:i + 256]) for i in range(0, len(z), 256)]).double()   # (T, L, F)
        T, L, _ = y.shape
        flat = y.reshape(-1, F)
        S1 += flat.sum(0); S2 += flat.T @ flat; n += len(flat)
        yc = (y - y.mean(0)).reshape(-1, F)                                         # within (episode, location)
        SW += yc.T @ yc
        for dt in (1, 5):
            dy = (y[dt:] - y[:-dt]).reshape(-1, F)
            SD_[dt] += dy.T @ dy; MD[dt] += len(dy)
        if k % 250 == 0:
            print(kind, p, k, flush=True)
    mu = S1 / n
    out = dict(mu=mu, cov=S2 / n - torch.outer(mu, mu), covw=SW / n, cd1=SD_[1] / MD[1], cd5=SD_[5] / MD[5])
    out = {k_: v.cpu().numpy() for k_, v in out.items()}
    np.savez(f, **out)
    return out, feat


def feat_dist(feat, A, dev):
    A = torch.as_tensor(np.ascontiguousarray(A), dtype=torch.float32, device=dev)
    return lambda xh, x: ((feat(xh) - feat(x)) @ A).pow(2).sum((1, 2))


def nonlin_group(kind, p, n_fit):
    def g(st, dev):
        fs, feat = feat_stats(kind, st, dev, p, n_fit)
        for whit in ("covw", "cov"):
            for dt in (1, 5):
                W, Winv, R, _ = sfa_basis(fs[whit], fs[f"cd{dt}"])
                for k in (4, 8, 16, 32, 64, 128):
                    if k < R.shape[1]:
                        yield (f"{kind} p{p} {'within' if whit == 'covw' else 'total'} dt{dt} k{k}",
                               dict(kind=kind, p=p, whit=whit, dt=dt, k=k), feat_dist(feat, W @ R[:, :k], dev))
    return g


# ------------------------------------------------------------------ idea E: slow AND unpredictable by P_ctx
def resid_cov(dev, which="draws"):
    """Second moment of P_ctx's residual r = std(pred) - std(real) over random training chunks (rand_rollouts.npz).
    which: 'draws' = every draw is a sample; 'mean' = residual of the mean over draws."""
    f = OUT / f"loop_residcov_{which}.npy"
    if f.exists():
        return np.load(f)
    d = np.load(OUT / "rand_rollouts.npz")
    pred, ri = d["pred"], d["real_idx"]
    C = torch.zeros(1024, 1024, dtype=torch.float64, device=dev)
    n = 0
    for i in range(0, len(pred), 64):
        p_ = se.std_lat(torch.from_numpy(pred[i:i + 64]).to(dev).float())             # (b, S, T, 16, 8, 8)
        x = se.std_lat(torch.from_numpy(se.c["latents"].get_orthogonal_selection((ri[i:i + 64].ravel(),))
                                        .astype(np.float32)).to(dev)).reshape(len(p_), 1, *p_.shape[2:])
        r = (p_.mean(1, keepdim=True) if which == "mean" else p_) - x
        r = r.reshape(-1, 1024).double()
        C += r.T @ r; n += len(r)
    C = (C / n).cpu().numpy()
    np.save(f, C)
    return C


def gen_eig(A, B, rel=1e-4):
    """Top generalised eigenvectors of A w = lam B w (B whitened first). Returns U (D, m) with U^T B U = I, lam desc."""
    W, _ = whiten(B, rel=rel)
    lam, R = np.linalg.eigh(W.T @ A @ W)
    return (W @ R)[:, ::-1], lam[::-1]


def g_resid(st, dev):
    for which in ("draws", "mean"):
        Cr = resid_cov(dev, which)
        for bname, B in (("diff dt1", st["cd1"]), ("diff dt5", st["cd5"]), ("within-ep cov", st["covw"]),
                         ("total cov", st["cov"])):
            U, lam = gen_eig(Cr, B)
            print(f"  resid({which}) vs {bname}: top ratios {np.round(lam[:6], 3)}", flush=True)
            for k in (4, 8, 16, 32, 64):
                yield f"resid({which}) / {bname} k{k}", dict(which=which, B=bname, k=k), quad_form(U[:, :k], dev)
            yield f"resid({which}) / {bname} soft", dict(which=which, B=bname, k="soft"), \
                quad_form(U[:, :256] * np.sqrt(np.maximum(lam[:256], 0)), dev)



# ------------------------------------------------------------------------- P_ctx residuals on random chunks
def cmd_rollouts(a):
    """P_ctx open-loop rollouts on RANDOM chunks of training episodes (no lift selection, no labels): context of 8
    real frames, then a.horizon frames imagined with the real actions, a.samples draws. Saves outputs/slow_error/
    rand_rollouts.npz with pred (n_chunk, S, horizon, 16, 8, 8) fp16 raw latents, real_idx (n_chunk, horizon), ep."""
    from world_model.encoders.sd3_vae import import_adaptive_wm
    import_adaptive_wm()
    from flow_matching import rollout
    from model import WorldModel, model_config_from_checkpoint
    dev = torch.device(a.device)
    ck = torch.load(ROOT / se.PCTX / "final_ema.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    rng = np.random.default_rng(5)
    eps = np.sort(rng.choice(se.N_TRAIN_EP, a.n_ep, replace=False))
    chunks = [(e, int(t)) for e in eps
              for t in rng.integers(K, se.ENDS[e] - se.STARTS[e] - a.horizon, a.per_ep)]
    S, T = a.samples, a.horizon
    gen = torch.Generator(dev).manual_seed(0)
    P, R = [], []
    for b0 in range(0, len(chunks), a.batch):
        info = chunks[b0:b0 + a.batch]
        zs, ha, acts = [], [], []
        for e, t0 in info:
            s0 = int(se.STARTS[e])
            act = (se.g["action"][s0 + t0 - K:s0 + t0 + T].astype(np.float32) - mean) / std
            zs.append(se.c["latents"][s0 + t0 - K:s0 + t0].astype(np.float32))
            ha.append(act[:K - 1]); acts.append(act[K - 1:K - 1 + T])
        rep = lambda x: torch.from_numpy(np.stack(x)).to(dev).repeat_interleave(S, 0)
        with torch.no_grad():
            pred, _ = rollout(model, rep(zs)[:, :, None], torch.zeros(len(info) * S, K, 1, device=dev), rep(acts),
                              cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                              schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                              generator=gen, n_history=K, history_actions=rep(ha))
        P.append(pred[:, :T, 0].reshape(len(info), S, T, 16, 8, 8).half().cpu().numpy())
        R += [int(se.STARTS[e]) + t0 + np.arange(T) for e, t0 in info]
        if b0 % (a.batch * 20) == 0:
            print(f"{b0 + len(info)}/{len(chunks)}", flush=True)
    np.savez(OUT / "rand_rollouts.npz", pred=np.concatenate(P), real_idx=np.stack(R),
             ep=np.array([e for e, _ in chunks]), t0=np.array([t for _, t in chunks]))
    print(OUT / "rand_rollouts.npz", flush=True)


# ------------------------------------------------------------------ deep within-episode SFA (idea D, nonlinear)
def cmd_dwsfa(a):
    """CNN phi on the latent. Batch = a.n_bep episodes x a.n_bt frames each (random times). Features are centred
    WITHIN each episode (per-episode constants cannot count as slow), scaled to unit within-episode variance and
    decorrelated (SFA's constraints); loss = mean squared change over dt frames."""
    dev = torch.device(a.device)
    torch.manual_seed(0)
    X, _, off, lens = se.train_data(1500, dev)
    m = se.Enc(a.d).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    E, T = a.n_bep, a.n_bt
    for it in range(a.steps):
        e = rng.integers(0, len(off), E)
        t = (rng.random((E, T)) * (lens[e, None] - a.dt)).astype(np.int64) + off[e, None]
        i = torch.from_numpy(t.ravel())
        z0 = m(se.std_lat(X[i].to(dev).float())).reshape(E, T, -1)
        z1 = m(se.std_lat(X[i + a.dt].to(dev).float())).reshape(E, T, -1)
        mu = torch.cat([z0, z1], 1).mean(1, keepdim=True)
        zc = torch.cat([z0, z1], 1) - mu
        sd = zc.reshape(-1, a.d).std(0) + 1e-4
        slow = ((z1 - z0) / sd).pow(2).mean()
        loss = slow + a.cov * se.cov_penalty(zc.reshape(-1, a.d) / sd)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == a.steps - 1:
            print(dict(step=it, slow=round(float(slow), 4), loss=round(float(loss), 4)), flush=True)
    torch.save(dict(state=m.state_dict(), d=a.d, dt=a.dt), OUT / f"dwsfa_d{a.d}_dt{a.dt}.pt")


def g_dwsfa(st, dev):
    for f in sorted(OUT.glob("dwsfa_*.pt")):
        m = se.load_enc(f, dev)
        # whole feature vector, and the within-episode-whitened slowest k of it (linear SFA on phi, from a sample)
        yield f"deep within-ep SFA {f.stem}", dict(f=f.stem), lambda xh, x, m=m: (m(xh) - m(x)).pow(2).sum(1)


def g_ceiling(st, dev):
    """SUPERVISED references (privileged tilt labels, NOT label-free): held frames of training episodes 0-999,
    target (cos 2a, sin 2a) of the image tilt a. Linear: ridge read-out L, E = ||L (xhat - x)||^2. CNN: the
    diag_tilt_metric CNN, E = ||g(xhat) - g(x)||^2."""
    from ogbar.tilt import image_tilt, probe_events
    from sklearn.linear_model import RidgeCV
    idx = []
    for e in range(1000):
        for q in probe_events(se.g, e, se.STARTS, se.SN, se.GN):
            idx += (np.arange(q["hold_start"], q["hold_end"] + 1, 2) + int(se.STARTS[e])).tolist()
    idx = np.array(idx)
    a_ = np.radians(image_tilt(se.g["bar_pos"].get_orthogonal_selection((idx,)).astype(np.float64),
                               se.g["bar_quat"].get_orthogonal_selection((idx,)).astype(np.float64)))
    Y = np.c_[np.cos(2 * a_), np.sin(2 * a_)].astype(np.float32)
    X = se.std_lat(se.c["latents"].get_orthogonal_selection((idx,)).astype(np.float32))
    print(f"  ceiling: {len(idx)} held training frames", flush=True)
    L = RidgeCV(alphas=np.logspace(-1, 5, 7)).fit(X.reshape(len(X), -1), Y).coef_.T          # (1024, 2)
    yield "CEILING supervised linear tilt read-out", {}, quad_form(L, dev)
    torch.manual_seed(0)
    m = se.Enc(2).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    xt, yt = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    for it in range(8000):
        i = torch.randint(0, len(xt), (256,), device=dev)
        loss = (m(xt[i]) - yt[i]).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    yield "CEILING supervised CNN tilt read-out", {}, lambda xh, x: (m(xh) - m(x)).pow(2).sum(1)


# ------------------------------------------- idea G: remove what the robot's own proprioception explains
def proprio_feats(P, dev, n_rff=256, bw=0.5):
    """(T, 5) proprio (effector xyz, yaw, gripper) -> standardised linear terms + random Fourier features."""
    ps = np.load(OUT / "proprio_stats.npz") if (OUT / "proprio_stats.npz").exists() else None
    if ps is None:
        eps = se.fit_episodes(300, seed=1)
        pp = np.concatenate([se.g["proprio"][se.STARTS[e]:se.ENDS[e]:5] for e in eps]).astype(np.float64)
        np.savez(OUT / "proprio_stats.npz", mu=pp.mean(0), sd=pp.std(0))
        ps = np.load(OUT / "proprio_stats.npz")
    g_ = torch.Generator().manual_seed(0)
    Om = (torch.randn(5, n_rff, generator=g_, dtype=torch.float64) / bw).to(dev)
    ph = (torch.rand(n_rff, generator=g_, dtype=torch.float64) * 2 * np.pi).to(dev)
    q = (torch.as_tensor(P, dtype=torch.float64, device=dev) - torch.as_tensor(ps["mu"], device=dev)) / torch.as_tensor(ps["sd"], device=dev)
    return torch.cat([q, np.sqrt(2.0 / n_rff) * torch.cos(q @ Om + ph) * 3], 1)


def joint_stats(dev, n_fit=1000):
    """Second moments of z = [x (1024), phi(proprio) (261)]: total, within-episode, dt=1 and dt=5 differences."""
    f = OUT / "loop_stats_proprio.npz"
    if f.exists():
        return dict(np.load(f))
    D = 1024 + 261
    z64 = lambda: torch.zeros(D, D, dtype=torch.float64, device=dev)
    S1, S2, SW, n = torch.zeros(D, dtype=torch.float64, device=dev), z64(), z64(), 0
    SD_, MD = {dt: z64() for dt in (1, 5)}, {dt: 0 for dt in (1, 5)}
    for k, e in enumerate(se.fit_episodes(n_fit)):
        x = se.c["latents"][se.STARTS[e]:se.ENDS[e]].astype(np.float32)
        xs = torch.from_numpy(se.std_lat(x).reshape(len(x), -1)).to(dev).double()
        z = torch.cat([xs, proprio_feats(se.g["proprio"][se.STARTS[e]:se.ENDS[e]], dev)], 1)
        S1 += z.sum(0); S2 += z.T @ z; n += len(z)
        zc = z - z.mean(0); SW += zc.T @ zc
        for dt in (1, 5):
            dz = z[dt:] - z[:-dt]; SD_[dt] += dz.T @ dz; MD[dt] += len(dz)
        if k % 250 == 0:
            print("proprio stats", k, flush=True)
    mu = S1 / n
    out = dict(cov=S2 / n - torch.outer(mu, mu), covw=SW / n, cd1=SD_[1] / MD[1], cd5=SD_[5] / MD[5])
    out = {k_: v.cpu().numpy() for k_, v in out.items()}
    np.savez(f, **out)
    return out


def g_proprio(st, dev):
    js = joint_stats(dev)
    X, F = slice(0, 1024), slice(1024, None)
    for regw in ("cov", "covw"):                       # regression of x on phi(p): total or within-episode
        C = js[regw]
        B = np.linalg.solve(C[F, F] + 1e-3 * np.eye(C[F, F].shape[0]), C[F, X])          # (261, 1024)
        T = np.concatenate([np.eye(1024), -B], 0)                                         # z -> x - phi B
        res = {k_: T.T @ v @ T for k_, v in js.items()}                                   # residual second moments
        frac = np.trace(res[regw]) / np.trace(C[X, X])
        print(f"  proprio explains {100 * (1 - frac):.1f}% of the {regw} latent variance", flush=True)
        # (a) the residual subspace: top-k directions of residual variance relative to latent variance
        U, lam = gen_eig(res[regw], C[X, X])
        for k in (16, 64, 256):
            yield f"proprio-unexplained ({regw} reg) top{k}", dict(reg=regw, k=k), quad_form(U[:, :k], dev)
        # (b) SFA on the residual x - B phi(p) (whitened within-episode or total)
        for whit in ("covw", "cov"):
            for dt in (1, 5):
                W, Winv, R, _ = sfa_basis(res[whit], res[f"cd{dt}"])
                for k in (4, 8, 16, 32, 64):
                    yield (f"SFA on proprio-residual ({regw} reg, {'within' if whit == 'covw' else 'total'}) dt{dt} k{k}",
                           dict(reg=regw, whit=whit, dt=dt, k=k), quad_form(W @ R[:, :k], dev))



# --------------------------------------- idea H: contrastive, positives = same episode nearby, negatives = other
# episodes at the same robot proprioception (so only the scene - bar pose / tilt - can tell them apart)
def cmd_pcontrast(a):
    from sklearn.neighbors import NearestNeighbors
    dev = torch.device(a.device)
    torch.manual_seed(0)
    X, _, off, lens = se.train_data(1500, dev)
    eps = se.fit_episodes(1500, seed=3)                                     # same order as train_data
    Pr = np.concatenate([se.g["proprio"][se.STARTS[e]:se.ENDS[e]] for e in eps]).astype(np.float64)
    Pr = (Pr - Pr.mean(0)) / Pr.std(0)
    epi = np.repeat(np.arange(len(eps)), lens)
    pool = np.arange(0, len(Pr), 4)
    nn_ = NearestNeighbors(n_neighbors=max(48, 4 * a.n_hard)).fit(Pr[pool])
    _, nb = nn_.kneighbors(Pr[pool])
    nb = pool[nb]
    hard = np.full((len(pool), a.n_hard), -1, np.int64)
    for r in range(len(pool)):
        o = nb[r][epi[nb[r]] != epi[pool[r]]][:a.n_hard]
        hard[r, :len(o)] = o
    okr = (hard >= 0).all(1)
    pool, hard = pool[okr], hard[okr]
    d_med = np.median(np.linalg.norm(Pr[hard[:, 0]] - Pr[pool], axis=1))
    print(f"pool {len(pool)} anchors with {a.n_hard} other-episode proprio neighbours (median dist {d_med:.3f} sd)", flush=True)
    m = se.Enc(a.d).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    ep_start = off[epi]; ep_len = lens[epi]
    for it in range(a.steps):
        r = rng.integers(0, len(pool), a.batch)
        i0 = pool[r]
        dt = rng.integers(1, a.dt + 1, a.batch) * rng.choice([-1, 1], a.batch)
        i1 = np.clip(i0 + dt, ep_start[i0], ep_start[i0] + ep_len[i0] - 1)
        ih = hard[r].ravel()
        idx = torch.from_numpy(np.concatenate([i0, i1, ih]))
        f = torch.nn.functional.normalize(m(se.std_lat(X[idx].to(dev).float())), dim=1)
        B = a.batch
        fa, fp, fh = f[:B], f[B:2 * B], f[2 * B:].reshape(B, a.n_hard, -1)
        pos = (fa * fp).sum(1, keepdim=True)
        neg_b = fa @ fp.T                                                    # other anchors' positives
        neg_b = neg_b.masked_fill(torch.eye(B, dtype=torch.bool, device=dev), -1e4)
        neg_h = torch.einsum("bd,bkd->bk", fa, fh)
        logits = torch.cat([pos, neg_h, neg_b], 1) / a.tau
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == a.steps - 1:
            acc_h = float((pos > neg_h.max(1, keepdim=True).values).float().mean())
            print(dict(step=it, loss=round(float(loss), 4), beats_all_hard=round(acc_h, 3)), flush=True)
    torch.save(dict(state=m.state_dict(), d=a.d, dt=a.dt), OUT / f"pcontrast_d{a.d}_dt{a.dt}_h{a.n_hard}_tau{a.tau:g}_s{a.steps}.pt")


def g_pcontrast(st, dev):
    for f in sorted(OUT.glob("pcontrast_*.pt")):
        m = se.load_enc(f, dev)
        nf = lambda z, m=m: torch.nn.functional.normalize(m(z), dim=1)
        yield f"proprio-matched contrastive {f.stem}", dict(f=f.stem), lambda xh, x, nf=nf: (nf(xh) - nf(x)).pow(2).sum(1)


def unit_scale(dist, dev, n=4096):
    """Mean of a distance over random training frame pairs 5 frames apart (label-free scale)."""
    rng = np.random.default_rng(9)
    e = se.fit_episodes(1500)[rng.integers(0, 1500, n)]
    t = rng.integers(0, 900, n)
    i0 = np.sort(se.STARTS[e] + t)
    i1 = i0 + 5
    x0 = se.std_lat(torch.from_numpy(se.c["latents"].get_orthogonal_selection((i0,)).astype(np.float32)).to(dev))
    x1 = se.std_lat(torch.from_numpy(se.c["latents"].get_orthogonal_selection((i1,)).astype(np.float32)).to(dev))
    with torch.no_grad():
        return float(dist(x1, x0).mean())


COMBO_SLOW = "within"


def g_combo(st, dev):
    """Slow-subspace error (coarse tilt, detection) + proprio-matched contrastive error (fine tilt), each divided by
    its mean on training frame pairs 5 apart, mixed with weight w on the contrastive part."""
    W, Winv, R, _ = sfa_basis(st["covw"], st["cd1"])
    slow = quad_form(W @ R[:, :32], dev)
    s_slow = unit_scale(slow, dev)
    files = sorted(OUT.glob("pcontrast_*.pt"))
    if COMBO_SLOW == "proprio":                  # slow half = SFA on the proprio residual (covw reg, total, dt1, k16)
        js = joint_stats(dev)
        X, F = slice(0, 1024), slice(1024, None)
        C = js["covw"]
        B = np.linalg.solve(C[F, F] + 1e-3 * np.eye(C[F, F].shape[0]), C[F, X])
        T = np.concatenate([np.eye(1024), -B], 0)
        res = {k_: T.T @ v @ T for k_, v in js.items()}
        W, Winv, R, _ = sfa_basis(res["cov"], res["cd1"])
        slow = quad_form(W @ R[:, :16], dev)
        s_slow = unit_scale(slow, dev)
        files = [f for f in files if any(t in f.stem for t in ("dt1_h32_tau0.5", "dt2_h64_tau0.5"))]
    for f in files:
        m = se.load_enc(f, dev)
        nf = lambda z, m=m: torch.nn.functional.normalize(m(z), dim=1)
        con = lambda xh, x, nf=nf: (nf(xh) - nf(x)).pow(2).sum(1)
        raw = lambda xh, x, m=m: (m(xh) - m(x)).pow(2).sum(1)
        s_con, s_raw = unit_scale(con, dev), unit_scale(raw, dev)
        yield f"contrastive UNnormalised {f.stem}", dict(f=f.stem), raw
        for w in (0.5, 1, 2, 4):
            yield (f"{'proprio-resid SFA k16' if COMBO_SLOW == 'proprio' else 'within-SFA k32'} + {w:g} x contrastive {f.stem}", dict(f=f.stem, w=w, slow=COMBO_SLOW),
                   lambda xh, x, con=con, s_con=s_con, w=w: slow(xh, x) / s_slow + w * con(xh, x) / s_con)


def stream_feat_stats(feat, F, dev, n_fit, tag):
    f = OUT / f"loop_stats_{tag}.npz"
    if f.exists():
        return dict(np.load(f))
    z64 = lambda: torch.zeros(F, F, dtype=torch.float64, device=dev)
    S1, S2, SW, n = torch.zeros(F, dtype=torch.float64, device=dev), z64(), z64(), 0
    SD_, MD = {dt: z64() for dt in (1, 5)}, {dt: 0 for dt in (1, 5)}
    with torch.no_grad():
        for x in se.stream_episodes(se.fit_episodes(n_fit)):
            z = torch.from_numpy(se.std_lat(x.reshape(-1, 16, 8, 8))).to(dev)
            y = torch.cat([feat(z[i:i + 512]) for i in range(0, len(z), 512)]).double()
            S1 += y.sum(0); S2 += y.T @ y; n += len(y)
            yc = y - y.mean(0); SW += yc.T @ yc
            for dt in (1, 5):
                d_ = y[dt:] - y[:-dt]; SD_[dt] += d_.T @ d_; MD[dt] += len(d_)
    mu = S1 / n
    out = {k_: v.cpu().numpy() for k_, v in dict(mu=mu, cov=S2 / n - torch.outer(mu, mu), covw=SW / n,
                                                 cd1=SD_[1] / MD[1], cd5=SD_[5] / MD[5]).items()}
    np.savez(f, **out)
    return out


def g_con_sfa(st, dev):
    for f in sorted(OUT.glob("pcontrast_*.pt")):
        m = se.load_enc(f, dev)
        nf = lambda z, m=m: torch.nn.functional.normalize(m(z), dim=1)
        fs = stream_feat_stats(nf, m.f[-1].out_features, dev, 500, f.stem)
        for whit in ("covw", "cov"):
            for dt in (1, 5):
                W, Winv, R, _ = sfa_basis(fs[whit], fs[f"cd{dt}"])
                for k in (4, 8, 16, 32):
                    A = torch.as_tensor(np.ascontiguousarray(W @ R[:, :k]), dtype=torch.float32, device=dev)
                    yield (f"contrastive + {'within' if whit == 'covw' else 'total'} SFA dt{dt} k{k} {f.stem}",
                           dict(f=f.stem, whit=whit, dt=dt, k=k),
                           lambda xh, x, nf=nf, A=A: ((nf(xh) - nf(x)) @ A).pow(2).sum(1))


def g_pixel(st, dev, bench=None):
    """Error in pixel space through the frozen SD3 decoder, after a Gaussian blur of sigma px (0 = none)."""
    from world_model.encoders.sd3_vae import load_vae
    vae = load_vae(se.c.attrs["vae"], str(dev), se.c.attrs.get("vae_revision"))
    mu = torch.as_tensor(se.MU, device=dev)[:, None, None]; sd = torch.as_tensor(se.SD, device=dev)[:, None, None]
    sig = [0, 1, 2, 4]
    def blur(im, s_):
        if s_ == 0:
            return im
        r = int(3 * s_)
        k = torch.exp(-torch.arange(-r, r + 1, device=dev).float() ** 2 / (2 * s_ ** 2)); k = k / k.sum()
        im = torch.nn.functional.conv2d(im.reshape(-1, 1, *im.shape[2:]), k.view(1, 1, 1, -1), padding=(0, r))
        im = torch.nn.functional.conv2d(im, k.view(1, 1, -1, 1), padding=(r, 0))
        return im.reshape(-1, 3, *im.shape[2:])
    def dist(xh, x):
        out = []
        ims = [vae.decode((torch.cat([xh, x]) * sd + mu)[i:i + 96]).float() for i in range(0, 2 * len(x), 96)]
        ims = torch.cat(ims)
        ims = ims if ims.shape[1] == 3 else ims.permute(0, 3, 1, 2)
        a_, b_ = ims[:len(x)], ims[len(x):]
        return torch.stack([(blur(a_, s_) - blur(b_, s_)).pow(2).sum((1, 2, 3)) for s_ in sig], 1)
    yield "decoded-pixel MSE, blur", dict(), dist, dict(names=[f"sigma{s_}" for s_ in sig], heavy=True)


def pix_feat(im, pool):
    """(N, 3, 64, 64) in [0, 1] -> (N, 3 * (64/pool)^2): area-average pooling (a box blur + downsample)."""
    return torch.nn.functional.avg_pool2d(im, pool).flatten(1)


def g_pixsfa(st, dev):
    """Within-episode SFA in pixel space. Fit on the store's real 64 px frames (training episodes), apply to the
    decoded prediction vs the decoded real frame."""
    from world_model.encoders.sd3_vae import load_vae
    vae = load_vae(se.c.attrs["vae"], str(dev), se.c.attrs.get("vae_revision"))
    mu = torch.as_tensor(se.MU, device=dev)[:, None, None]; sd = torch.as_tensor(se.SD, device=dev)[:, None, None]
    for pool in (4, 2):
        F = 3 * (64 // pool) ** 2
        f = OUT / f"loop_stats_pix_pool{pool}.npz"
        if not f.exists():
            z64 = lambda: torch.zeros(F, F, dtype=torch.float64, device=dev)
            S1, S2, SW, n = torch.zeros(F, dtype=torch.float64, device=dev), z64(), z64(), 0
            SD_, MD = {dt: z64() for dt in (1, 5)}, {dt: 0 for dt in (1, 5)}
            for k, e in enumerate(se.fit_episodes(500)):
                im = torch.from_numpy(se.g["rgb"][se.STARTS[e]:se.ENDS[e]]).to(dev).permute(0, 3, 1, 2).float() / 255
                y = pix_feat(im, pool).double()
                S1 += y.sum(0); S2 += y.T @ y; n += len(y)
                yc = y - y.mean(0); SW += yc.T @ yc
                for dt in (1, 5):
                    d_ = y[dt:] - y[:-dt]; SD_[dt] += d_.T @ d_; MD[dt] += len(d_)
            m_ = S1 / n
            np.savez(f, **{k_: v.cpu().numpy() for k_, v in dict(mu=m_, cov=S2 / n - torch.outer(m_, m_), covw=SW / n,
                                                                  cd1=SD_[1] / MD[1], cd5=SD_[5] / MD[5]).items()})
        fs = dict(np.load(f))
        As, names = [], []
        for dt in (1, 5):
            W, Winv, R, _ = sfa_basis(fs["covw"], fs[f"cd{dt}"])
            for k in (8, 16, 32, 64, 128):
                As.append(W @ R[:, :k]); names.append(f"within dt{dt} k{k}")
        As = [torch.as_tensor(np.ascontiguousarray(A_), dtype=torch.float32, device=dev) for A_ in As]
        def dist(xh, x, As=As, pool=pool):
            ims = torch.cat([vae.decode((torch.cat([xh, x]) * sd + mu)[i:i + 96]).float() for i in range(0, 2 * len(x), 96)])
            ims = ims if ims.shape[1] == 3 else ims.permute(0, 3, 1, 2)
            d_ = pix_feat(ims[:len(x)], pool) - pix_feat(ims[len(x):], pool)
            return torch.stack([d_.pow(2).sum(1)] + [(d_ @ A_).pow(2).sum(1) for A_ in As], 1)
        yield f"pixel pool{pool} SFA", dict(pool=pool), dist, dict(names=["plain MSE"] + names, heavy=True)


def cmd_score(a):
    dev = torch.device(a.device)
    st = stats()
    bench = Bench(dev)
    for grp in a.groups:
        for item in GROUPS[grp](st, dev):
            name, extra, dist = item[:3]
            opt = item[3] if len(item) > 3 else {}
            if opt.get("heavy"):
                bench.score(name, dist, extra, names=opt.get("names"), rows=bench.subset_rows(), bs=384, draws=2)
            else:
                bench.score(name, dist, extra, names=opt.get("names"))


def g_combo_proprio(st, dev):
    global COMBO_SLOW
    COMBO_SLOW = "proprio"
    yield from g_combo(st, dev)


def g_combo_pixel(st, dev):
    """Slow latent subspace (SFA on the proprio residual, k16; ranks big tilt errors) + w x decoded-pixel MSE with a
    1 px blur (the only error that beat latent MSE on fine tilt in BOTH bench halves). Each divided by its mean on
    training frame pairs 5 apart."""
    from world_model.encoders.sd3_vae import load_vae
    vae = load_vae(se.c.attrs["vae"], str(dev), se.c.attrs.get("vae_revision"))
    mu = torch.as_tensor(se.MU, device=dev)[:, None, None]; sd = torch.as_tensor(se.SD, device=dev)[:, None, None]
    js = joint_stats(dev)
    X, F = slice(0, 1024), slice(1024, None)
    C = js["covw"]
    B = np.linalg.solve(C[F, F] + 1e-3 * np.eye(C[F, F].shape[0]), C[F, X])
    T = np.concatenate([np.eye(1024), -B], 0)
    res = {k_: T.T @ v @ T for k_, v in js.items()}
    W, Winv, R, _ = sfa_basis(res["cov"], res["cd1"])
    slow = quad_form(W @ R[:, :16], dev)
    r = 3
    k = torch.exp(-torch.arange(-r, r + 1, device=dev).float() ** 2 / 2); k = k / k.sum()
    def blur(im):
        im = torch.nn.functional.conv2d(im.reshape(-1, 1, *im.shape[2:]), k.view(1, 1, 1, -1), padding=(0, r))
        return torch.nn.functional.conv2d(im, k.view(1, 1, -1, 1), padding=(r, 0)).reshape(-1, 3, *im.shape[2:])
    def pix(xh, x):
        ims = torch.cat([vae.decode((torch.cat([xh, x]) * sd + mu)[i:i + 96]).float() for i in range(0, 2 * len(x), 96)])
        ims = ims if ims.shape[1] == 3 else ims.permute(0, 3, 1, 2)
        return (blur(ims[:len(x)]) - blur(ims[len(x):])).pow(2).sum((1, 2, 3))
    s_slow, s_pix = unit_scale(slow, dev), unit_scale(pix, dev, n=2048)
    ws = (0.5, 1, 2, 4)
    def dist(xh, x):
        a_, b_ = slow(xh, x) / s_slow, pix(xh, x) / s_pix
        return torch.stack([a_ + w * b_ for w in ws], 1)
    yield "proprio-resid SFA k16 + w x decoded-pixel sigma1", dict(), dist, dict(names=[f"w{w:g}" for w in ws], heavy=True)


GROUPS = dict(combo_pixel=g_combo_pixel, combo_proprio=g_combo_proprio, pixsfa=g_pixsfa, pixel=g_pixel, con_sfa=g_con_sfa, combo=g_combo, pcontrast=g_pcontrast, proprio=g_proprio, ceiling=g_ceiling, dwsfa=g_dwsfa, resid=g_resid, mse=g_mse, base=g_base, pca=g_pca, within=g_within, tmaha=g_tmaha, ratio=g_ratio,
              quad40=nonlin_group("quad", 40, 1500), conv1quad=nonlin_group("conv1quad", 16, 1500),
              conv2quad=nonlin_group("conv2quad", 24, 1500), conv2lin=nonlin_group("convlin2", 0, 1500))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["stats", "score", "rollouts", "dwsfa", "pcontrast"])
    p.add_argument("groups", nargs="*")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--n-fit", type=int, default=1500)
    p.add_argument("--n-ep", type=int, default=600)
    p.add_argument("--per-ep", type=int, default=3)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-bep", type=int, default=32)
    p.add_argument("--n-bt", type=int, default=32)
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--dt", type=int, default=1)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--cov", type=float, default=1.0)
    p.add_argument("--n-hard", type=int, default=8)
    p.add_argument("--tau", type=float, default=0.1)
    a = p.parse_args()
    se.MU, se.SD = se.channel_stats()
    dict(stats=cmd_stats, score=cmd_score, rollouts=cmd_rollouts, dwsfa=cmd_dwsfa, pcontrast=cmd_pcontrast)[a.cmd](a)


if __name__ == "__main__":
    main()
