"""Check the batch mutual-information estimators in src/world_model/models/smt_sd3/rate.py on synthetic data where the
true I is known (docs/RATE_ESTIMATOR_CHECKS.md). CPU only; rate.py is imported, never changed.

Cases
  1  Gaussian channel. h ~ N(0, diag s^2) in d = 512 dims, s_u = 1 on k dims and 0 on the rest, z = h + N(0, sigma^2 I).
     True I(h; z) = 0.5 sum_u log(1 + s_u^2 / sigma^2). Tests rate_mc(z, mu = h, logvar = log sigma^2), rate_kl and
     channel_info(...).sum(). Extra: one scalar signal copied into k = 16 dims ("redundant"), true I = 0.5 log(1 + k / sigma^2).
  2  Discrete histories. h = cluster id c in {0..K-1} (uniform); centres m_c are random unit vectors; every history of a
     cluster has the same mean mu_i = m_{c_i}. rate_mc on the sample z = m_c + tau * noise; rate_det on the codes m_c.
     True I(c; m_c + noise) by Monte Carlo with the exact mixture over all K centres. "distinct" = K = 420,000 histories
     with every batch member different (the regime of a 512-d memory of 420k distinct histories).
  3  Jensen: rate_det(z, 0.5) >= -uniformity_loss(z) (smt_prelim/blocks.py) on random and clustered unit codes.
  4  Numerics: logvar in [-14, 4], d = 512, B = 128 and 512: finite values and gradients, bf16 autocast changes nothing,
     float32 vs a float64 re-implementation.
  5  Gradient direction: one descent step of rate_mc on logvar raises sigma; on mu it pulls nearest neighbours together
     (rate_det on z as well).

    pixi run python scripts/check_rate_estimators.py              # ~10 min on 16 cores
    pixi run python scripts/check_rate_estimators.py --quick      # smoke test (10 batches)

Writes outputs/rate_estimator_checks/{results.json, tables.md} and figures/rate_estimator_checks/gaussian_channel.png.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                       # CPU only (the GPUs are busy with other jobs)

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from world_model.models.smt_prelim.blocks import uniformity_loss  # noqa: E402
from world_model.models.smt_sd3.rate import channel_info, rate_det, rate_kl, rate_mc  # noqa: E402

D = 512                       # memory dimensions
K_DISTINCT = 420_000          # distinct histories in the "every batch member distinct" regime
LV_MIN = -14.0                # the model's logvar clamp is [-14, 4]
I_TARGETS = [0.05, 0.2, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
DPRIME = [1, 2, 4, 8, 32, 1750]          # centre separation / noise sd for rate_mc on clusters; 1750 ~ logvar -8 on
DET_SIGMAS = [0.1, 0.35, 0.5, 0.7]       # RMS-1 means (two random codes 32 apart, sigma = e^-4)
CENTRE_SEED = 10_000


def seed_of(key):
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


# ----------------------------------------------------------------------------------------------- worker jobs
def _init_worker(threads):
    torch.set_num_threads(threads)


def job_gauss(job, g):
    """Case 1: Gaussian channel, one config, job['n'] batches."""
    B, k, n = job["B"], job["k"], job["n"]
    logvar = torch.full((B, D), job["logvar"])
    sd = torch.exp(0.5 * logvar)
    mc, kl, ci = [], [], []
    for _ in range(n):
        h = torch.zeros(B, D)
        h[:, :k] = torch.randn(B, 1, generator=g) if job["redundant"] else torch.randn(B, k, generator=g)
        z = h + sd * torch.randn(B, D, generator=g)
        mc.append(float(rate_mc(z, h, logvar)))
        kl.append(float(rate_kl(h, logvar)))
        ci.append(float(channel_info(h, logvar).sum()))
    return dict(mc=mc, kl=kl, ci=ci)


def centres_for(K, seed=None):
    gc = torch.Generator().manual_seed(CENTRE_SEED + K if seed is None else seed)
    return unit(torch.randn(K, D, generator=gc))


def draw_codes(job, g, centres):
    """-> (B, D) unit means of the batch's histories, fraction of anchors that are alone in their cluster."""
    B, K, design = job["B"], job["K"], job["design"]
    if design == "distinct":
        return unit(torch.randn(B, D, generator=g)), 1.0
    if design == "iid":
        c = torch.randint(K, (B,), generator=g)
    else:                                                     # balanced: every cluster B/K members (+-1)
        c = (torch.arange(B) % K)[torch.randperm(B, generator=g)]
    counts = torch.bincount(c, minlength=K)
    return centres[c], float((counts[c] == 1).float().mean())


def job_cluster_mc(job, g):
    """Case 2, Gaussian memory: mu_i = m_{c_i}, z_i = mu_i + tau * noise, logvar = log tau^2."""
    centres = None if job["design"] == "distinct" else centres_for(job["K"])
    logvar = torch.full((job["B"], D), math.log(job["noise"] ** 2))
    mc, kl, ci, single = [], [], [], []
    for _ in range(job["n"]):
        mu, s = draw_codes(job, g, centres)
        z = mu + torch.exp(0.5 * logvar) * torch.randn(mu.shape, generator=g)
        mc.append(float(rate_mc(z, mu, logvar)))
        kl.append(float(rate_kl(mu, logvar)))
        ci.append(float(channel_info(mu, logvar).sum()))
        single.append(s)
    return dict(mc=mc, kl=kl, ci=ci, single=single)


def kt_with_self(u, sigma):
    """Kolchinsky & Tracey's batch form, self term KEPT (not in rate.py): -mean_i log 1/B sum_j exp(-|u_i-u_j|^2/2s^2)."""
    d2 = torch.cdist(u, u, compute_mode="donot_use_mm_for_euclid_dist").pow(2)
    return float(-(torch.logsumexp(-d2 / (2 * sigma ** 2), 1) - math.log(u.shape[0])).mean())


def job_cluster_det(job, g):
    """Case 2, deterministic codes: rate_det(m_{c_i}, sigma)."""
    centres = None if job["design"] == "distinct" else centres_for(job["K"])
    det, kt, single = [], [], []
    for _ in range(job["n"]):
        u, s = draw_codes(job, g, centres)
        det.append(float(rate_det(u, job["noise"])))
        kt.append(kt_with_self(u, job["noise"]))
        single.append(s)
    return dict(det=det, kt=kt, single=single)


def job_truth(job, g):
    """True I(c; m_c + noise * eps), c uniform over K unit centres: Monte Carlo over (c, eps) with the EXACT mixture
    over all K centres, log p(y|c) - log 1/K sum_c' p(y|c'). Logits <y, m> - |m|^2/2 come from one matmul, so the own
    logit and the log-sum share their rounding."""
    K, tau, n = job["K"], job["noise"], job["n"]
    if K == 1:
        return dict(mean=0.0, se=0.0)
    big = K > 1000
    centres = centres_for(K, seed=CENTRE_SEED + 7 if big else None)
    if not big:
        centres = centres.double()
    half_sq = 0.5 * centres.pow(2).sum(-1)
    vals, sub, chunk = [], 250, 32768
    for s0 in range(0, n, sub):
        m = min(sub, n - s0)
        c = torch.randint(K, (m,), generator=g)
        y = centres[c] + tau * torch.randn(m, D, generator=g, dtype=centres.dtype)
        lse = torch.full((m,), -math.inf, dtype=torch.float64)
        own = torch.empty(m, dtype=torch.float64)
        for k0 in range(0, K, chunk):
            lg = ((y @ centres[k0:k0 + chunk].T - half_sq[k0:k0 + chunk]) / tau ** 2).double()
            lse = torch.logaddexp(lse, torch.logsumexp(lg, 1))
            inside = (c >= k0) & (c < k0 + chunk)
            own[inside] = lg[inside, c[inside] - k0]
        vals.append(own - lse + math.log(K))
    v = torch.cat(vals)
    return dict(mean=float(v.mean()), se=float(v.std() / math.sqrt(len(v))))


def make_codes(kind, B, g):
    if kind == "random":
        return torch.randn(B, D, generator=g)
    K, zipf = (8, False) if kind == "clusters8" else (32, True)
    m = unit(torch.randn(K, D, generator=g))
    if zipf:                                                  # cluster sizes ~ 1/rank: crowded and sparse codes
        p = 1.0 / torch.arange(1, K + 1, dtype=torch.float)
        c = torch.multinomial(p / p.sum(), B, replacement=True, generator=g)
    else:
        c = torch.randint(K, (B,), generator=g)
    return m[c] + 0.33 * torch.randn(B, D, generator=g) / math.sqrt(D)


def job_jensen(job, g):
    det, un = [], []
    for _ in range(job["n"]):
        z = make_codes(job["codes"], job["B"], g)
        det.append(float(rate_det(z, 0.5)))
        un.append(float(uniformity_loss(z)))
    return dict(det=det, unif=un)


JOBS = dict(gauss=job_gauss, cluster_mc=job_cluster_mc, cluster_det=job_cluster_det, truth=job_truth,
            jensen=job_jensen)


def run_job(job):
    t0 = time.time()
    g = torch.Generator().manual_seed(job["seed"])
    torch.manual_seed(job["seed"])                            # uniformity_loss's randperm uses the global RNG
    with torch.no_grad():
        out = JOBS[job["kind"]](job, g)
    out.update(job)
    out["seconds"] = time.time() - t0
    return out


# ----------------------------------------------------------------------------------------------- job plan
def gauss_logvar(I, k, redundant):
    """log sigma^2 giving true I (s = 1), rounded to float32 like the tensor that carries it."""
    sig2 = k / math.expm1(2 * I) if redundant else 1.0 / math.expm1(2 * I / k)
    return float(np.float32(math.log(sig2)))


def gauss_truth(lv, k, redundant):
    sig2 = math.exp(lv)
    return 0.5 * math.log1p(k / sig2) if redundant else 0.5 * k * math.log1p(1.0 / sig2)


def gauss_targets(k):
    cap = 0.5 * k * math.log1p(math.exp(-LV_MIN))             # largest true I with logvar >= -14
    ts = [I for I in I_TARGETS if I <= cap]
    if cap >= 2 * ts[-1]:
        ts.append(cap)
    return ts


def plan(n, n_truth):
    jobs = []

    def add(kind, **p):
        key = kind + "|" + "|".join(f"{a}={p[a]}" for a in sorted(p))
        jobs.append(dict(kind=kind, key=key, seed=seed_of(key), n=p.pop("n", n), **p))

    for k in (1, 4, 16, 64):                                  # case 1
        for I in gauss_targets(k):
            lv = max(gauss_logvar(I, k, False), LV_MIN)
            add("gauss", B=128, k=k, I_target=I, logvar=lv, redundant=False)
            if k == 16:
                add("gauss", B=512, k=k, I_target=I, logvar=lv, redundant=False)
    for I in (0.05, 0.2, 1.0, 3.0, 7.0):
        add("gauss", B=128, k=16, I_target=I, logvar=gauss_logvar(I, 16, True), redundant=True)

    designs = [(K, "iid") for K in (1, 2, 3, 8, 32)] + [(K, "balanced") for K in (2, 8, 32)] + [(K_DISTINCT, "distinct")]
    for K, design in designs:                                 # case 2
        for dp in ([32] if K == 1 else DPRIME):
            add("cluster_mc", B=128, K=K, design=design, dprime=dp, noise=math.sqrt(2) / dp)
        for s in ([0.5] if K == 1 else DET_SIGMAS):
            add("cluster_det", B=128, K=K, design=design, noise=s)
    for K, design in ((32, "iid"), (K_DISTINCT, "distinct")):
        for dp in (4, 32):
            add("cluster_mc", B=512, K=K, design=design, dprime=dp, noise=math.sqrt(2) / dp)
        for s in (0.1, 0.5):
            add("cluster_det", B=512, K=K, design=design, noise=s)
    for K in (2, 3, 8, 32, K_DISTINCT):                       # truths, one per (K, noise level)
        for noise in sorted({math.sqrt(2) / dp for dp in DPRIME} | set(DET_SIGMAS)):
            add("truth", K=K, noise=noise, n=n_truth if K == K_DISTINCT else 20 * n_truth)

    for B, kinds in ((128, ("random", "clusters8", "zipf32")), (512, ("random", "zipf32"))):   # case 3
        for kind in kinds:
            add("jensen", B=B, codes=kind)
    cost = dict(gauss=1.0, cluster_mc=1.0, cluster_det=0.5, jensen=0.5)
    jobs.sort(key=lambda j: -(j["n"] * (j["B"] / 128) ** 2 * cost[j["kind"]] if j["kind"] != "truth"
                              else (j["n"] * j["K"] / 2e5 if j["K"] > 1000 else 0)))
    return jobs


# ----------------------------------------------------------------------------------------------- cases 4 and 5 (main process)
def rate_mc64(z, mu, lv):
    z, mu, lv = z.double(), mu.double(), lv.double()
    logq = -0.5 * ((z[:, None] - mu[None]).pow(2) * torch.exp(-lv)[None] + lv[None]).sum(-1)
    B = z.shape[0]
    other = torch.logsumexp(logq.masked_fill(torch.eye(B, dtype=torch.bool), -math.inf), 1) - math.log(B - 1)
    return float((logq.diagonal() - other).mean())


def rate_det64(z, sigma):
    u = F.normalize(z.double(), dim=-1)
    B = u.shape[0]
    lk = (-(u[:, None] - u[None]).pow(2).sum(-1) / (2 * sigma ** 2)).masked_fill(torch.eye(B, dtype=torch.bool), -math.inf)
    return float(-(torch.logsumexp(lk, 1) - math.log(B - 1)).mean())


def eval_all(mu0, lv0, eps):
    """Every estimator's value and gradients (float32 leaf inputs; z = mu + exp(lv/2) eps reparameterised)."""
    out = {}
    mu, lv = mu0.clone().requires_grad_(), lv0.clone().requires_grad_()
    z = mu + torch.exp(0.5 * lv) * eps
    z.retain_grad()
    v = rate_mc(z, mu, lv)
    v.backward()
    out["rate_mc"] = (v.detach(), dict(mu=mu.grad, logvar=lv.grad, z=z.grad))
    for name, fn in (("rate_kl", rate_kl), ("channel_info_sum", lambda a, b: channel_info(a, b).sum())):
        mu, lv = mu0.clone().requires_grad_(), lv0.clone().requires_grad_()
        v = fn(mu, lv)
        v.backward()
        out[name] = (v.detach(), dict(mu=mu.grad, logvar=lv.grad))
    for s in (0.05, 0.5):
        zz = (mu0 + torch.exp(0.5 * lv0) * eps).clone().requires_grad_()
        v = rate_det(zz, s)
        v.backward()
        out[f"rate_det_{s}"] = (v.detach(), dict(z=zz.grad))
    return out


def numerics(threads):
    torch.set_num_threads(threads)
    g = torch.Generator().manual_seed(4)
    rows = []
    for B in (128, 512):
        cfgs = [("logvar ~ U[-14, 4] per entry", "rms", "uniform"), ("logvar = -14", "rms", -14.0),
                ("logvar = +4", "rms", 4.0), ("identical means, logvar = -14", "same", -14.0)]
        for name, mk, lk in cfgs:
            mu0 = F.rms_norm(torch.randn(B if mk == "rms" else 1, D, generator=g), (D,)).expand(B, D).clone()
            lv0 = torch.rand(B, D, generator=g) * 18 - 14 if lk == "uniform" else torch.full((B, D), lk)
            eps = torch.randn(B, D, generator=g)
            plain = eval_all(mu0, lv0, eps)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                live = torch.mm(mu0[:2], mu0[:2].T).dtype == torch.bfloat16    # the context really is active
                auto = eval_all(mu0, lv0, eps)
            z = mu0 + torch.exp(0.5 * lv0) * eps
            ref = {"rate_mc": rate_mc64(z, mu0, lv0), "rate_det_0.05": rate_det64(z, 0.05),
                   "rate_det_0.5": rate_det64(z, 0.5)}
            # inputs rounded to bf16 first: how much the value would move if anything upstream ran in bf16
            zb, mb, lb = (t.bfloat16().float() for t in (z, mu0, lv0))
            bf16_in = {"rate_mc": float(rate_mc(zb, mb, lb)), "rate_det_0.05": float(rate_det(zb, 0.05))}
            for est, (val, grads) in plain.items():
                aval, agrads = auto[est]
                r = dict(B=B, config=name, estimator=est, value=float(val), finite=bool(torch.isfinite(val)),
                         out_dtype=str(aval.dtype), autocast_live=live,
                         autocast_value_diff=float((aval - val).abs()),
                         autocast_grad_diff=max(float((agrads[w] - grads[w]).abs().max()) for w in grads))
                for w, gr in grads.items():
                    r[f"grad_{w}_finite"] = bool(torch.isfinite(gr).all())
                    r[f"grad_{w}_nonzero"] = float((gr != 0).float().mean())
                    r[f"grad_{w}_norm"] = float(gr.norm())
                if est in ref:
                    r["f64_ref"] = ref[est]
                    r["f32_rel_err"] = abs(float(val) - ref[est]) / max(abs(ref[est]), 1e-12)
                if est in bf16_in:
                    r["bf16_inputs_value"] = bf16_in[est]
                rows.append(r)
    # collapse: identical codes, where pdist's sqrt has no derivative at 0
    zc = F.rms_norm(torch.randn(1, D, generator=g), (D,)).expand(128, D).clone().requires_grad_()
    v = rate_det(zc, 0.5)
    v.backward()
    gd = zc.grad.clone()
    zc.grad = None
    u = uniformity_loss(zc)
    u.backward()
    collapse = dict(rate_det=float(v), rate_det_grad_finite=bool(torch.isfinite(gd).all()),
                    uniformity=float(u), uniformity_grad_finite=bool(torch.isfinite(zc.grad).all()))
    return rows, collapse


def nn_analysis(x, step):
    """Nearest-neighbour change after x -> x + step: per-anchor relative change of the distance to its (pre-step)
    nearest neighbour, relative change of its mean distance to all others, cosine(step_i, x_nn(i) - x_i)."""
    B = x.shape[0]
    eye = torch.eye(B, dtype=torch.bool)
    d0 = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").double()
    d1 = torch.cdist(x + step, x + step, compute_mode="donot_use_mm_for_euclid_dist").double()
    dnn, nn = d0.masked_fill(eye, math.inf).min(1)
    ar = torch.arange(B)
    rel_nn = (d1[ar, nn] - dnn) / dnn
    off = ~eye
    rel_all = ((d1 - d0)[off].view(B, B - 1).mean(1)) / d0[off].view(B, B - 1).mean(1)
    cos = F.cosine_similarity(step.double(), (x[nn] - x).double(), dim=1)
    return dict(nn_rel_change_median=float(rel_nn.median()), nn_closer_frac=float((rel_nn < 0).float().mean()),
                all_rel_change_mean=float(rel_all.mean()), cos_step_to_nn_mean=float(cos.mean()))


def grad_direction(threads):
    torch.set_num_threads(threads)
    g = torch.Generator().manual_seed(5)
    B = 128
    rows = []
    centres = torch.randn(16, D, generator=g)
    mus = {"iid RMS-1 codes": F.rms_norm(torch.randn(B, D, generator=g), (D,)),
           "16 clusters x 8": F.rms_norm(centres[torch.arange(B) % 16] + 0.5 * torch.randn(B, D, generator=g), (D,))}
    for setup, mu0 in mus.items():
        for lv_c in (-8.0, 0.0, 2.0):
            eps = torch.randn(B, D, generator=g)
            mu = mu0.clone().requires_grad_()
            lv = torch.full((B, D), lv_c, requires_grad=True)
            R = rate_mc(mu + torch.exp(0.5 * lv) * eps, mu, lv)
            R.backward()
            gl, gm = lv.grad, mu.grad
            lv0 = torch.full((B, D), lv_c)
            with torch.no_grad():
                lv1 = lv0 - 0.01 * gl / gl.abs().max()                       # descent, largest |step| = 0.01
                R_lv = rate_mc(mu0 + torch.exp(0.5 * lv1) * eps, mu0, lv1)
                dnn = torch.cdist(mu0, mu0).masked_fill(torch.eye(B, dtype=torch.bool), math.inf).min(1).values
                step = -gm * (1e-3 * dnn.mean() / gm.norm(dim=1).mean())       # mean |step_i| = 0.1% of NN distance
                R_mu = rate_mc(mu0 + step + torch.exp(0.5 * lv0) * eps, mu0 + step, lv0)
            rows.append(dict(estimator="rate_mc", setup=setup, level=f"logvar {lv_c:+.0f}", rate=float(R),
                             dR_dlogvar_mean=float(gl.mean()), dR_dlogvar_neg_frac=float((gl < 0).float().mean()),
                             logvar_step_mean=float((lv1 - lv0).mean()), rate_change_after_logvar_step=float(R_lv - R),
                             rate_change_after_mu_step=float(R_mu - R), grad_mu_norm=float(gm.norm()),
                             grad_logvar_norm=float(gl.norm()), **nn_analysis(mu0, step)))
        for s in (0.1, 0.5):                                                  # deterministic codes on the sphere
            u0 = F.normalize(mu0, dim=-1)
            z = mu0.clone().requires_grad_()
            R = rate_det(z, s)
            R.backward()
            with torch.no_grad():
                dnn = torch.cdist(u0, u0).masked_fill(torch.eye(B, dtype=torch.bool), math.inf).min(1).values
                step = -z.grad * (1e-3 * dnn.mean() / z.grad.norm(dim=1).mean())
                R1 = rate_det(mu0 + step, s)
                u1 = F.normalize(mu0 + step, dim=-1)
            rows.append(dict(estimator="rate_det", setup=setup, level=f"sigma {s}", rate=float(R),
                             rate_change_after_mu_step=float(R1 - R), grad_mu_norm=float(z.grad.norm()),
                             **nn_analysis(u0, u1 - u0)))
    return rows


# ----------------------------------------------------------------------------------------------- tables
def fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    a = abs(x)
    if a >= 1e5:
        return f"{x:.2e}"
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    if a >= 1:
        return f"{x:.2f}"
    if a >= 0.01 or a == 0:
        return f"{x:.3f}"
    return f"{x:.1e}"


def ms(v):
    v = np.asarray(v, dtype=np.float64)
    return f"{fmt(float(v.mean()))} ± {fmt(float(v.std(ddof=1)))}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def kname(K):
    return "420k" if K == K_DISTINCT else str(K)


def build_tables(res, num_rows, collapse, grad_rows, n):
    md = []
    by = {}
    for r in res:
        by.setdefault(r["kind"], []).append(r)
    truth = {(r["K"], round(r["noise"], 9)): r for r in by["truth"]}

    # ---- case 1
    g = by["gauss"]
    rows = []
    for r in sorted([r for r in g if not r["redundant"] and r["B"] == 128], key=lambda r: (r["k"], r["I_target"])):
        It = gauss_truth(r["logvar"], r["k"], False)
        mc = np.mean(r["mc"])
        pred = math.expm1(2 * It) / (2 * 127)
        big = [q for q in g if q["B"] == 512 and q["k"] == r["k"] and q["I_target"] == r["I_target"] and not q["redundant"]]
        rows.append([r["k"], f"{r['logvar']:.2f}", fmt(It), ms(r["mc"]), fmt(mc - It), fmt(pred) if pred < 1 else "—",
                     ms(big[0]["mc"]) if big else "", fmt(np.mean(big[0]["mc"]) - It) if big else ""])
    md.append("### Case 1a: rate_mc on the Gaussian channel\n")
    md.append(table(["k", "logvar", "true I", "rate_mc B=128", "bias B=128", "predicted bias (e^{2I}-1)/(2(B-1))",
                     "rate_mc B=512", "bias B=512"], rows))
    rows = []
    for r in sorted([r for r in g if not r["redundant"] and r["B"] == 128], key=lambda r: (r["k"], r["I_target"])):
        It = gauss_truth(r["logvar"], r["k"], False)
        s2, k = math.exp(r["logvar"]), r["k"]
        kl_exp = 0.5 * (k * (1 + s2 - 1 - r["logvar"]) + (D - k) * (s2 - 1 - r["logvar"]))
        gap_inactive = 0.5 * (D - k) * (s2 - 1 - r["logvar"])
        rows.append([k, fmt(It), ms(r["ci"]), fmt(np.mean(r["ci"]) - It), ms(r["kl"]), fmt(kl_exp),
                     fmt(np.mean(r["kl"]) - It), fmt(kl_exp - It), fmt(gap_inactive)])
    md.append("\n### Case 1b: channel_info and rate_kl on the Gaussian channel (B = 128)\n")
    md.append(table(["k", "true I", "channel_info sum", "bias", "rate_kl", "rate_kl closed form",
                     "rate_kl - true I", "closed-form gap KL(q(z)||N(0,I))", "of which inactive dims"], rows))
    rows = []
    for r in sorted([r for r in g if r["redundant"]], key=lambda r: r["I_target"]):
        It = gauss_truth(r["logvar"], r["k"], True)
        rows.append([fmt(It), f"{r['logvar']:.2f}", ms(r["mc"]), ms(r["ci"]), fmt(np.mean(r["ci"]) / It)])
    md.append("\n### Case 1c: redundant code, one scalar signal copied into k = 16 dims (B = 128)\n")
    md.append(table(["true I", "logvar", "rate_mc", "channel_info sum", "channel_info / true I"], rows))

    # ---- case 2
    def design_rows(kind, B, noises, label, valkey):
        rows = []
        order = [(1, "iid"), (2, "iid"), (3, "iid"), (8, "iid"), (32, "iid"), (2, "balanced"), (8, "balanced"),
                 (32, "balanced"), (K_DISTINCT, "distinct")]
        for K, design in order:
            rs = [r for r in by[kind] if r["K"] == K and r["design"] == design and r["B"] == B]
            if not rs:
                continue
            cells = []
            for nz in noises:
                q = [r for r in rs if abs(r["noise"] - nz) < 1e-9]
                if not q:
                    cells.append("")
                    continue
                t = truth.get((K, round(nz, 9)), dict(mean=0.0, se=0.0)) if K > 1 else dict(mean=0.0, se=0.0)
                cells.append(f"{ms(q[0][valkey])} [{fmt(t['mean'])}]")
            single = np.mean(rs[0]["single"]) if K > 1 else 0.0
            rows.append([kname(K), design, fmt(float(single)), *cells])
        return rows

    noises_mc = [math.sqrt(2) / dp for dp in DPRIME]
    md.append("\n### Case 2a: rate_mc on discrete histories, B = 128 (cells: estimate mean ± sd [true I])\n")
    md.append(table(["K", "design", "singletons", *[f"d'={dp}" for dp in DPRIME]],
                    design_rows("cluster_mc", 128, noises_mc, "", "mc")))
    md.append("\n### Case 2b: rate_det on the codes m_c, B = 128 (cells: estimate mean ± sd [true I(c; m_c + sigma eps)])\n")
    md.append(table(["K", "design", "singletons", *[f"sigma={s}" for s in DET_SIGMAS]],
                    design_rows("cluster_det", 128, DET_SIGMAS, "", "det")))
    md.append("\n### Case 2c: Kolchinsky-Tracey batch form WITH the self term (not in rate.py), B = 128\n")
    md.append(table(["K", "design", "singletons", *[f"sigma={s}" for s in DET_SIGMAS]],
                    design_rows("cluster_det", 128, DET_SIGMAS, "", "kt")))
    md.append("\n### Case 2d: channel_info sum and rate_kl on discrete histories, B = 128 (cells: mean ± sd [true I])\n")
    md.append(table(["K", "design", "singletons", *[f"d'={dp}" for dp in DPRIME]],
                    design_rows("cluster_mc", 128, noises_mc, "", "ci")))
    md.append("")
    md.append(table(["K", "design", "singletons", *[f"d'={dp}" for dp in DPRIME]],
                    design_rows("cluster_mc", 128, noises_mc, "", "kl")))
    md.append("\n### Case 2e: B = 512\n")
    md.append(table(["K", "design", "singletons", "rate_mc d'=4", "rate_mc d'=32"],
                    design_rows("cluster_mc", 512, [math.sqrt(2) / 4, math.sqrt(2) / 32], "", "mc")))
    md.append("")
    md.append(table(["K", "design", "singletons", "rate_det sigma=0.1", "rate_det sigma=0.5"],
                    design_rows("cluster_det", 512, [0.1, 0.5], "", "det")))
    md.append("\nTrue I with its Monte Carlo standard error:\n")
    rows = []
    for (K, nz), t in sorted(truth.items()):
        rows.append([kname(K), fmt(nz), f"{math.sqrt(2) / nz:.3g}", f"{t['mean']:.4f} ± {t['se']:.4f}", t["n"]])
    md.append(table(["K", "noise sd", "d' = sqrt(2)/sd", "true I (MC mean ± se)", "MC samples"], rows))

    # ---- case 3
    rows = []
    for r in sorted(by["jensen"], key=lambda r: (r["B"], r["codes"])):
        det, un = np.asarray(r["det"]), np.asarray(r["unif"])
        gap = det + un
        rows.append([r["codes"], r["B"], ms(det), ms(-un), ms(gap), f"{gap.min():.2e}", int((gap < 0).sum())])
    md.append("\n### Case 3: Jensen check rate_det(z, 0.5) >= -uniformity_loss(z)\n")
    md.append(table(["codes", "B", "rate_det(0.5)", "-uniformity_loss", "gap", "min gap", "batches with gap < 0"], rows))

    # ---- case 4
    rows = []
    for r in num_rows:
        gr = [w for w in ("mu", "logvar", "z") if f"grad_{w}_finite" in r]
        rows.append([r["B"], r["config"], r["estimator"], fmt(r["value"]), "yes" if r["finite"] else "NO",
                     ", ".join(f"{w}: {'ok' if r[f'grad_{w}_finite'] else 'NaN/inf'} ({r[f'grad_{w}_nonzero']:.2f} nonzero)"
                               for w in gr),
                     f"{r['autocast_value_diff']:.1e} / {r['autocast_grad_diff']:.1e}",
                     f"{r['f32_rel_err']:.1e}" if "f32_rel_err" in r else "",
                     fmt(r["bf16_inputs_value"]) if "bf16_inputs_value" in r else ""])
    md.append("\n### Case 4: numerics\n")
    md.append(table(["B", "inputs", "estimator", "value", "finite", "gradients (fraction of entries non-zero)",
                     "autocast diff value / grad", "f32 vs f64 rel err", "value with bf16-rounded inputs"], rows))
    md.append(f"\nAutocast context active (a matmul inside it returned bf16): {all(r['autocast_live'] for r in num_rows)}; "
              f"output dtype inside autocast: {sorted({r['out_dtype'] for r in num_rows})}.")
    md.append(f"\nCollapsed codes (128 identical rows): {collapse}")

    # ---- case 5
    rows = []
    for r in grad_rows:
        rows.append([r["estimator"], r["setup"], r["level"], fmt(r["rate"]),
                     fmt(r.get("dR_dlogvar_mean")), fmt(r.get("dR_dlogvar_neg_frac")),
                     fmt(r.get("rate_change_after_logvar_step")), fmt(r["rate_change_after_mu_step"]),
                     f"{r['nn_rel_change_median']:.2e}", f"{r['all_rel_change_mean']:.2e}", fmt(r["nn_closer_frac"]),
                     fmt(r["cos_step_to_nn_mean"])])
    md.append("\n### Case 5: one descent step (B = 128)\n")
    md.append(table(["estimator", "means", "noise", "rate", "mean dR/dlogvar", "frac dR/dlogvar < 0",
                     "rate change, logvar step", "rate change, mu step", "NN distance rel. change (median)",
                     "mean distance to all others, rel. change", "frac anchors NN closer", "cos(step, toward NN)"], rows))
    md.append(f"\n{n} batches per configuration unless stated.")
    return "\n".join(md)


# ----------------------------------------------------------------------------------------------- figure
def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_style import HIGHLIGHT, INTERESTING, apply
    apply()
    g = [r for r in res if r["kind"] == "gauss" and not r["redundant"]]
    cols = {1: INTERESTING[0], 4: INTERESTING[1], 16: INTERESTING[2], 64: INTERESTING[3]}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))

    def series(a, rs, key, colour, label, ls="-"):
        rs = sorted(rs, key=lambda r: r["I_target"])
        t = np.array([gauss_truth(r["logvar"], r["k"], False) for r in rs])
        m = np.array([np.mean(r[key]) for r in rs])
        s = np.array([np.std(r[key], ddof=1) for r in rs])
        a.plot(t, m / t, ls, color=colour, marker="o", ms=3, lw=1.3, label=label)
        a.fill_between(t, np.clip((m - s) / t, 1e-3, None), (m + s) / t, color=colour, alpha=0.15, lw=0)

    for k in (1, 4, 16, 64):
        series(ax[0], [r for r in g if r["k"] == k and r["B"] == 128], "mc", cols[k], f"k = {k}, B = 128")
    series(ax[0], [r for r in g if r["k"] == 16 and r["B"] == 512], "mc", HIGHLIGHT, "k = 16, B = 512", "--")
    for k in (1, 4, 16, 64):
        series(ax[1], [r for r in g if r["k"] == k and r["B"] == 128], "ci", cols[k], f"k = {k}")
        series(ax[2], [r for r in g if r["k"] == k and r["B"] == 128], "kl", cols[k], f"k = {k}")
    ax[0].set_title("rate_mc ÷ true I")
    ax[1].set_title("channel_info sum ÷ true I")
    ax[2].set_title("rate_kl ÷ true I")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("true I(h; z)  [nats]")
    ax[0].set_yscale("log")
    ax[2].set_yscale("log")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.suptitle("Gaussian channel, d = 512, k informative dims; mean over 200 batches, band = ±1 sd", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--truth-samples", type=int, default=1000, help="MC samples for the K = 420k truths (x20 for K <= 32)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4, help="torch threads per worker")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=str(ROOT / "outputs/rate_estimator_checks"))
    p.add_argument("--fig", default=str(ROOT / "figures/rate_estimator_checks/gaussian_channel.png"))
    args = p.parse_args()
    if args.quick:
        args.batches, args.truth_samples = 10, 200
    t0 = time.time()
    jobs = plan(args.batches, args.truth_samples)
    print(f"{len(jobs)} jobs, {args.workers} workers x {args.threads} threads", flush=True)
    res = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(args.threads,)) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            res.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} jobs  {time.time() - t0:.0f} s", flush=True)
    threads = args.workers * args.threads
    num_rows, collapse = numerics(threads)
    grad_rows = grad_direction(threads)
    print(f"cases 4-5 done  {time.time() - t0:.0f} s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = build_tables(res, num_rows, collapse, grad_rows, args.batches)
    (out / "tables.md").write_text(tables + "\n")
    json.dump(dict(jobs=res, numerics=num_rows, collapse=collapse, grad_direction=grad_rows, args=vars(args),
                   seconds=time.time() - t0), open(out / "results.json", "w"))
    figure(res, Path(args.fig))
    print(tables)
    print(f"\nwrote {out / 'tables.md'}, {out / 'results.json'}, {args.fig}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
