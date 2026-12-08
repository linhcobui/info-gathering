"""Rate annealing, what the memory holds (docs/RATE_ANNEALING.md section 5, "factor read-out"): three probes of seven
state factors on the memory of every checkpoint of a run, plus label-free geometry of the memory.

Labels are used ONLY to score the probes. Nothing here trains or selects anything a model uses.

Rows (exactly scripts/z_factors_knn_sg.py, 3,412 rows): the 150 episodes of figures/triplet_tests/
tsne_triplet_static.json (training-store episodes 6702..7199, i.e. inside the memory's training data); in each, the
static frames after the first movement (mean |rgb_t - rgb_{t-1}| over the 224 px frame < 0.05 grey levels, at
t > the first frame where it is >= 0.05). Labels from data/shellgame_train04s.zarr:
  ball        cup the ball is under at t (ball_slot)
  ball_start  cup the ball started under (ball_start)
  swaps       swaps done = (number of swap-phase frames in 0..t) // 6
  lifts       end lifts started in 0..t (action changes to a non-zero lift in phase end_lift)
  phase       phase id at t
  tbin        t // 8
  nsw         the episode's total number of swaps
Memory m_t: teacher over frames 0..t (model.memory_all_frames, one episode per call, bf16 autocast, exactly as
z_factors_knn_sg.py; data/cache/shellgame_train04s_sd3_64px.zarr latents and actions): det z_t, or for
memory="gauss" the belief centre mu_t = g * r_t.

Probes (accuracy = fraction of rows whose prediction equals the label; chance = majority-class rate over the same
rows; every row is predicted by a probe that never saw its episode):
  knn10   unit-normalised m, cosine similarity, the 10 nearest rows from OTHER episodes, majority vote (ties -> the
          smallest label). Identical to z_factors_knn_sg.py.
  logreg  multinomial logistic regression (sklearn lbfgs, L2, C = 1, max_iter 3,000) on m standardised with the
          training fold's mean / std; 5-fold GroupKFold by episode (sklearn's deterministic fold assignment).
  mlp     512 -> 256 SiLU -> K classes on the same standardised m and the same folds. AdamW (lr 1e-3, weight decay
          1e-2), full batch, cross-entropy, up to 500 steps; early stopping: every 5th episode of the training fold
          (sorted by id) is an inner validation set, the weights with the lowest inner-validation loss (checked
          every 10 steps) are kept; trained on the other 4/5. Init and seed fixed (torch generator seed 0).
Note: knn10 / logreg / mlp are all invariant to the overall scale of m (cosine, or per-feature standardisation),
so a memory squeezed into a tiny ball still reads out; the geometry CSV gives the scale (trace) to check this.

Geometry (label-free, same rows), per space: raw = m as probed by logreg / mlp, unit = m / |m| as probed by knn10.
  trace_cov  sum of the covariance eigenvalues (total variance); participation_ratio (sum l)^2 / sum l^2;
  effective_rank exp(entropy of l / sum l) (Roy & Vetterli 2007, on the covariance eigenvalues).
  Gaussian memory only: sigma_med (median sigma over rows x 512 dims), active_dims and chan_info_sum (per-dimension
  0.5 log(1 + Var_rows(mu_u) / mean_rows(sigma_u^2)) > 0.01 nats, rate.py channel_info, on these rows).

Outputs figures/rate_annealing/probes/<run>.csv (run, ckpt, stage, lam, step, factor, probe, acc, chance, n_rows,
n_eps) and <run>_geometry.csv; checkpoints already in both are skipped, so it can be re-run as checkpoints appear.

    CUDA_DEVICE_ORDER=PCI_BUS_ID pixi run python scripts/rate_factor_probes.py --r0 --runs ra_m1_det_s0 ra_m1_gmc_s0
    ... --ckpts all | final | stage_03,stage_07
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rate_probe_common import (R0_RUN, TRAIN_CACHE, TRAIN_STORE, cap_gpu, ckpt_stage_order, list_ckpts,  # noqa: E402
                               load_ckpt, participation)

FACTORS = ["ball", "ball_start", "swaps", "lifts", "phase", "tbin", "nsw"]
OUT = ROOT / "figures/rate_annealing/probes"


def static_rows():
    """The 3,412 (episode, t) rows of z_factors_knn_sg.py with their labels (its code, unchanged)."""
    eps = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
    st = zarr.open_group(str(ROOT / TRAIN_STORE), mode="r")
    ends = st["episode_ends"][:]
    s0 = np.r_[0, ends[:-1]]
    rows = []
    for ep in eps:
        sl = slice(int(s0[ep]), int(ends[ep]))
        rgb = st["rgb"][sl].astype(np.float32)
        d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
        ph, act, bs = st["phase"][sl], st["action"][sl], st["ball_slot"][sl]
        moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
        ts = np.flatnonzero((d < 0.05) & (np.arange(len(ph)) > moved))
        swaps_done = np.cumsum(ph == 3) // 6
        lift_start = np.r_[False, (act[1:] != act[:-1]).any(1)] & act.any(1) & (ph == 4)
        lifts_done = np.cumsum(lift_start)
        for t in ts:
            rows.append(dict(ep=ep, t=int(t), ball=int(bs[t]), ball_start=int(st["ball_start"][ep]),
                             swaps=int(swaps_done[t]), lifts=int(lifts_done[t]), phase=int(ph[t]), tbin=int(t // 8),
                             nsw=int(st["n_swaps"][ep])))
    return eps, pd.DataFrame(rows)


@torch.no_grad()
def memories(m, eps, R, dev):
    """(n_rows, d) float32 memory at the rows, the same unit-normalised ON THE GPU (as z_factors_knn_sg.py: a CPU
    normalisation rounds differently and flips a near-tie neighbour), and (n_rows, d) log sigma^2 for a Gaussian
    memory (else None)."""
    st = zarr.open_group(str(ROOT / TRAIN_STORE), mode="r")
    ca = zarr.open_group(str(ROOT / TRAIN_CACHE), mode="r")
    ends = st["episode_ends"][:]
    s0 = np.r_[0, ends[:-1]]
    Z, ZN, LV = [], [], []
    for ep in eps:
        sl = slice(int(s0[ep]), int(ends[ep]))
        lat = torch.from_numpy(ca["latents"][sl]).to(dev)
        act = torch.from_numpy(st["action"][sl].astype(np.float32)).to(dev)
        ts = R.t.values[R.ep.values == ep]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if m.gauss:
                z, lv = m.belief_all_frames(lat, act)
                LV.append(lv.float().cpu().numpy()[ts])
            else:
                z = m.memory_all_frames(lat, act)
        Z.append(z.float().cpu().numpy()[ts])
        ZN.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy()[ts])
    return np.concatenate(Z), np.concatenate(ZN), (np.concatenate(LV) if LV else None)


def knn10(Zn, y, E):
    """z_factors_knn_sg.py's read-out, unchanged. Zn = unit-normalised memory (normalised on the GPU)."""
    sim = Zn @ Zn.T
    sim[E[:, None] == E[None, :]] = -np.inf
    nn_ = np.argpartition(-sim, 10, axis=1)[:, :10]
    k = y.max() + 1
    return np.array([np.bincount(y[r], minlength=k).argmax() for r in nn_])


def standardise(X, tr):
    """sklearn StandardScaler on rows tr (population std; a zero-variance feature keeps scale 1)."""
    mu = X[tr].mean(0)
    sd = X[tr].std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def logreg(Z, y, folds):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    pred = np.full_like(y, -1)
    with threadpool_limits(1):                     # 32 BLAS threads on a shared CPU made one fit take minutes
        for tr, te in folds:
            X = standardise(Z, tr)
            pred[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).predict(X[te])
    return pred


def mlp(Z, y, E, folds, dev, hidden=256, steps=500, every=10, seed=0):
    """All 5 folds trained at once (separate weights per fold; AdamW is per-element, so they do not interact)."""
    K, N, d = int(y.max() + 1), len(y), Z.shape[1]
    F = len(folds)
    Xs, mtr, mva, mte = [], np.zeros((F, N), bool), np.zeros((F, N), bool), np.zeros((F, N), bool)
    for f, (tr, te) in enumerate(folds):
        Xs.append(standardise(Z, tr))
        inner = np.unique(E[tr])[::5]                                   # every 5th training episode -> inner val
        va = tr[np.isin(E[tr], inner)]
        mtr[f, np.setdiff1d(tr, va)] = True
        mva[f, va] = True
        mte[f, te] = True
    X = torch.from_numpy(np.stack(Xs)).float().to(dev)                  # (F, N, d)
    Y = torch.from_numpy(y).long().to(dev)
    tr_m, va_m = (torch.from_numpy(v).float().to(dev) for v in (mtr, mva))
    g = torch.Generator().manual_seed(seed)
    u = lambda shape, fan: ((torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan)).to(dev).requires_grad_()
    P = [u((F, d, hidden), d), u((F, 1, hidden), d), u((F, hidden, K), hidden), u((F, 1, K), hidden)]
    opt = torch.optim.AdamW(P, lr=1e-3, weight_decay=1e-2)

    def logits(P):
        return torch.nn.functional.silu(X @ P[0] + P[1]) @ P[2] + P[3]          # (F, N, K)

    def ce(lg):
        return torch.nn.functional.cross_entropy(lg.reshape(-1, K), Y.repeat(F), reduction="none").view(F, N)

    best = [p.detach().clone() for p in P]
    best_loss = torch.full((F,), float("inf"), device=dev)
    best_step = torch.zeros(F, dtype=torch.long, device=dev)
    for s in range(steps + 1):
        if s % every == 0:
            with torch.no_grad():
                vl = (ce(logits(P)) * va_m).sum(1) / va_m.sum(1)
                imp = vl < best_loss
                best_loss = torch.where(imp, vl, best_loss)
                best_step = torch.where(imp, torch.full_like(best_step, s), best_step)
                for b, p in zip(best, P):
                    b[imp] = p.detach()[imp]
        if s == steps:
            break
        loss = ((ce(logits(P)) * tr_m).sum(1) / tr_m.sum(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pf = logits(best).argmax(-1).cpu().numpy()                          # (F, N)
    pred = np.full_like(y, -1)
    for f in range(F):
        pred[mte[f]] = pf[f, mte[f]]
    return pred, best_step.cpu().numpy()


def geometry(Z, LV):
    out = []
    for space, X in (("raw", Z), ("unit", Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12))):
        X = X.astype(np.float64)
        ev = np.linalg.eigvalsh(np.cov(X, rowvar=False))
        pr, er = participation(ev)
        row = dict(space=space, trace_cov=float(ev.clip(0).sum()), participation_ratio=pr, effective_rank=er,
                   top_eig_frac=float(ev.max() / max(ev.clip(0).sum(), 1e-300)))
        if LV is not None:
            info = 0.5 * np.log1p(Z.var(0) / np.exp(LV).mean(0).clip(1e-12))
            row.update(sigma_med=float(np.median(np.exp(0.5 * LV))), active_dims=int((info > 0.01).sum()),
                       chan_info_sum=float(info.sum()))
        else:
            row.update(sigma_med=np.nan, active_dims=np.nan, chan_info_sum=np.nan)
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[], help="run names under --logdir (or run directories)")
    p.add_argument("--r0", action="store_true", help=f"also the reference R0 = {R0_RUN}/final.pt")
    p.add_argument("--ckpts", default="all", help="all | final | comma list of checkpoint stems (stage_03,...)")
    p.add_argument("--logdir", default="logdir/smt_sd3")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-gb", type=float, default=4.0, help="hard cap on this process's GPU memory")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    dev = torch.device(a.device)
    cap_gpu(dev, a.gpu_gb)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for run in ([R0_RUN] if a.r0 else []) + a.runs:
        rd = Path(run) if Path(run).is_dir() and "/" in run else ROOT / a.logdir / run
        names = ["final"] if run == R0_RUN else (list_ckpts(rd) if a.ckpts == "all" else
                                                 [c.strip() for c in a.ckpts.split(",")] if a.ckpts != "final"
                                                 else ["final"])
        fp, fg = out / f"{rd.name}.csv", out / f"{rd.name}_geometry.csv"
        done = set()
        if fp.exists() and fg.exists() and not a.overwrite:
            done = set(pd.read_csv(fp).ckpt) & set(pd.read_csv(fg).ckpt)
        for n in names:
            if n in done:
                print(f"skip {rd.name}/{n} (in {fp.name})", flush=True)
            elif not (rd / f"{n}.pt").exists():
                print(f"skip {rd.name}/{n} (no checkpoint)", flush=True)
            else:
                jobs.append((rd, n))
    if not jobs:
        return
    t0 = time.perf_counter()
    eps, R = static_rows()
    E = R.ep.values
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(5).split(R, groups=E))
    print(f"{len(R)} rows of {len(eps)} episodes ({time.perf_counter() - t0:.0f} s)", flush=True)

    for rd, n in jobs:
        t0 = time.perf_counter()
        try:
            m, ck, meta = load_ckpt(rd / f"{n}.pt", dev)
        except RuntimeError as e:
            print(f"skip {rd.name}/{n}: {e}", flush=True)
            continue
        Z, ZN, LV = memories(m, eps, R, dev)
        del m
        torch.cuda.empty_cache()
        if not np.isfinite(Z).all():
            raise RuntimeError(f"{rd.name}/{n}: non-finite memory")
        base = dict(run=rd.name, ckpt=n, stage=meta["stage"], lam=meta["lam"], step=meta["step"])
        rows, steps_used = [], {}
        for key in FACTORS:
            y = R[key].values.astype(np.int64)
            chance = np.bincount(y).max() / len(y)
            preds = dict(knn10=knn10(ZN, y, E), logreg=logreg(Z, y, folds))
            preds["mlp"], steps_used[key] = mlp(Z, y, E, folds, dev)
            for probe, pr in preds.items():
                rows.append(dict(base, factor=key, probe=probe, acc=float((pr == y).mean()), chance=float(chance),
                                 n_rows=len(y), n_eps=len(np.unique(E))))
        sec = time.perf_counter() - t0
        geo = [dict(base, **g, n_rows=len(R), n_eps=len(np.unique(E)), memory=meta["memory"],
                    mlp_best_steps=" ".join(f"{k}:{'/'.join(map(str, v))}" for k, v in steps_used.items()),
                    seconds=round(sec, 1)) for g in geometry(Z, LV)]
        for f, new in ((out / f"{rd.name}.csv", rows), (out / f"{rd.name}_geometry.csv", geo)):
            df = pd.DataFrame(new)
            if f.exists():
                old = pd.read_csv(f)
                df = pd.concat([old[old.ckpt != n], df], ignore_index=True)
            df["_o"] = [ckpt_stage_order(c) for c in df.ckpt]
            df.sort_values("_o", kind="stable").drop(columns="_o").to_csv(f, index=False)
        tab = pd.DataFrame(rows).pivot(index="factor", columns="probe", values="acc").loc[FACTORS]
        tab["chance"] = [r["chance"] for r in rows if r["probe"] == "knn10"]
        g0 = geo[0]
        print(f"{rd.name}/{n} (stage {meta['stage']}, lam {meta['lam']:.3g}, step {meta['step']}) {sec:.0f} s; "
              f"raw PR {g0['participation_ratio']:.1f} erank {g0['effective_rank']:.1f} trace {g0['trace_cov']:.3g}\n"
              f"{tab.round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
