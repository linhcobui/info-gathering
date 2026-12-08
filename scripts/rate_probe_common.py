"""Shared helpers of the rate-annealing evaluations (scripts/rate_reward_probe.py, scripts/rate_factor_probes.py).

Read-only: nothing here writes into a zarr store or cache. Labels are never touched here.

    memory      what is probed: the teacher's z_t for memory="det"; the belief centre mu_t = g * r_t for
                memory="gauss" (r_t = the RMS-normalised register output, g = the per-dimension gain). Partial
                (teacher-only, bf16) stage checkpoints hold exactly what this needs.
    ckpt meta   stage / lam / step of a checkpoint: from the payload (stage_*.pt); for final.pt / step_*.pt the
                trainer's own schedule (scripts/train_smt_sd3.py Schedule) is replayed at step - 1, as the trainer
                does when it saves a stage checkpoint. A run without a rate schedule (R0) has stage = NaN, lam = 0.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

R0_RUN = "sg04s_smt_reward_unif0p1_s0"
TRAIN_STORE = "data/shellgame_train04s.zarr"
TRAIN_CACHE = "data/cache/shellgame_train04s_sd3_64px.zarr"
EVAL_STORE = "data/shellgame_eval_v2.zarr"
EVAL_CACHE = "data/cache/shellgame_eval_v2_sd3_64px.zarr"


def cap_gpu(dev, gb):
    """Hard cap on this process's CUDA allocations (the GPU is shared with training jobs): we OOM, they don't."""
    if dev.type == "cuda" and gb:
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 1e9 / total), dev)


def ckpt_stage_order(name):
    """Sort key: stage_m1, stage_00 .. stage_15, step_<n>, final."""
    if name == "stage_m1":
        return (0, -1)
    if name.startswith("stage_"):
        return (0, int(name[6:]))
    if name.startswith("step_"):
        return (1, int(name[5:]))
    return (2, 0)


def list_ckpts(run_dir):
    """Every evaluable checkpoint of a run (stage_*.pt, step_*.pt, final.pt; never latest.pt), in stage order."""
    names = [p.stem for p in Path(run_dir).glob("*.pt") if p.stem.startswith(("stage_", "step_")) or p.stem == "final"]
    return sorted(names, key=ckpt_stage_order)


def ckpt_meta(ck):
    """(stage, lam, step) of a loaded checkpoint payload."""
    step = int(ck.get("step", -1))
    if "stage" in ck and "lam" in ck:
        return float(ck["stage"]), float(ck["lam"]), step
    a = ck["config"].get("arguments", {})
    mode = a.get("lam_mode", "none")
    if mode == "fixed":
        return math.nan, float(a.get("lam", 0.0)), step
    if mode != "stairs":
        return math.nan, 0.0, step
    values = (ck["config"].get("schedule") or {}).get("lam_values") or \
        [a["lam0"] * a["lam_factor"] ** k for k in range(a["n_stages"])]
    s = step - 1
    k = -1 if s < a["stage_start"] else min((s - a["stage_start"]) // a["stage_steps"], a["n_stages"] - 1)
    return float(k), (0.0 if k < 0 else float(values[k])), step


def load_ckpt(path, dev, settle_s=30):
    """-> (model on dev, payload without weights, meta dict). Refuses a file written in the last settle_s seconds
    (the trainer writes stage checkpoints in place, so a fresh one may still be incomplete)."""
    path = Path(path)
    age = time.time() - path.stat().st_mtime
    if age < settle_s:
        raise RuntimeError(f"{path} was modified {age:.0f} s ago (may still be being written)")
    m, ck = smt_from_checkpoint(path, map_location="cpu")
    m = m.to(dev)
    stage, lam, step = ckpt_meta(ck)
    meta = dict(ckpt_path=str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path),
                run=path.parent.name, ckpt=path.stem, stage=stage, lam=lam, step=step,
                memory=m.cfg["memory"], rate=m.cfg["rate"], partial=bool(getattr(m, "partial", False)))
    ck = {k: v for k, v in ck.items() if k not in ("model", "optimizer")}
    return m, ck, meta


def to_memory(m, r):
    """Teacher output r (..., d) -> the probed memory: z = r (det) or mu = g * r (gauss), float32."""
    return m.mem_gain * r.float() if m.gauss else r.float()


@torch.no_grad()
def memory_every_frame(m, lat_gpu, act_gpu, starts, lengths, dev, max_tokens=16384):
    """Memory for every frame t of every episode: teacher over frames 0..t of t's episode, bf16 autocast, returned
    as (N, d) float16 on dev (the precision of the smt_z caches, scripts/cache_smt_memory.py).

    Batching: all episodes' prefixes of the same length t+1 go together at window t+1, so there is no padding.
    teacher_z masks padding and uses relative (rotary) positions only, so this is the same function as the cache
    script's left-padded window of 76; only bf16 rounding differs (on R0: mean |diff| ~1e-3, max ~0.02, against
    the cache script's own batched-vs-single self-check of 0.010).
    lat_gpu (N, C, h, w) raw latents, act_gpu (N, A) raw actions, starts / lengths per episode (numpy int64)."""
    N, d = int(lat_gpu.shape[0]), int(m.cfg["d_model"])
    Z = torch.full((N, d), float("nan"), dtype=torch.float16, device=dev)
    st = torch.from_numpy(np.asarray(starts, np.int64)).to(dev)
    ln = torch.from_numpy(np.asarray(lengths, np.int64)).to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for t in range(int(np.max(lengths))):
            eps = torch.nonzero(ln > t).squeeze(1)
            chunk = max(1, max_tokens // (t + 2))
            for i in range(0, len(eps), chunk):
                e = eps[i:i + chunk]
                idx = st[e][:, None] + torch.arange(t + 1, device=dev)[None]           # frames 0..t
                x = m.norm_latent(lat_gpu[idx])
                prev = m.incoming(m.norm_action(act_gpu[idx]))
                r = m.teacher_z(x, prev, torch.full((len(e), 1), t, device=dev), window=t + 1)[:, 0]
                Z[st[e] + t] = to_memory(m, r).half()
    return Z


def participation(cov_eig):
    """Participation ratio (sum l)^2 / sum l^2 and effective rank exp(H(l / sum l)) of covariance eigenvalues."""
    lam = np.clip(np.asarray(cov_eig, np.float64), 0, None)
    s = lam.sum()
    if s <= 0:
        return 0.0, 0.0
    p = lam / s
    p = p[p > 0]
    return float(s ** 2 / (lam ** 2).sum()), float(np.exp(-(p * np.log(p)).sum()))


@torch.no_grad()
def logvar_every_frame(m, lat_gpu, act_gpu, starts, lengths, dev, max_tokens=16384):
    """Gaussian memory: log sigma_t^2 for every frame (teacher over frames 0..t), (N, d) float16, same batching as
    memory_every_frame (added 2026-12-02 for --read noisy)."""
    N, d = int(lat_gpu.shape[0]), int(m.cfg["d_model"])
    LV = torch.full((N, d), float("nan"), dtype=torch.float16, device=dev)
    st = torch.from_numpy(np.asarray(starts, np.int64)).to(dev)
    ln = torch.from_numpy(np.asarray(lengths, np.int64)).to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for t in range(int(np.max(lengths))):
            eps = torch.nonzero(ln > t).squeeze(1)
            chunk = max(1, max_tokens // (t + 2))
            for i in range(0, len(eps), chunk):
                e = eps[i:i + chunk]
                idx = st[e][:, None] + torch.arange(t + 1, device=dev)[None]
                x = m.norm_latent(lat_gpu[idx])
                prev = m.incoming(m.norm_action(act_gpu[idx]))
                r = m.teacher_z(x, prev, torch.full((len(e), 1), t, device=dev), window=t + 1)[:, 0]
                LV[st[e] + t] = m.logvar(r).half()
    return LV


@torch.no_grad()
def carry(m, x0, xs, prev_actions):
    """The posterior-carried belief over one batch of sequences (added 2026-12-02 for --read carried).
    x0 (B, D) standardised frame 0, xs (B, T, D) standardised frames 1..T, prev_actions (B, T, A) standardised a_{t-1}
    for t = 1..T. m_0 = teacher over frame 0 alone; m_t = f_post(m_{t-1}, x_t, a_{t-1}). Returns per step the belief
    centre (B, T+1, d) and, for Gaussian memories, its log-variance (else None). No later frame ever enters m_t."""
    B = x0.shape[0]
    r = m.teacher_z(x0[:, None], torch.zeros(B, 1, prev_actions.shape[-1], device=x0.device, dtype=x0.dtype),
                    torch.zeros(B, 1, dtype=torch.long, device=x0.device), window=1)[:, 0]
    mus, lvs = [], []
    if m.gauss:
        lv = m.logvar(r)
        mu = m.mem_gain * r.float()
        mus.append(mu); lvs.append(lv)
        for t in range(xs.shape[1]):
            r, lv = m.posterior(mu, xs[:, t], prev_actions[:, t], logvar=lv)
            mu = m.mem_gain * r.float()
            mus.append(mu); lvs.append(lv.float())
        return torch.stack(mus, 1), torch.stack(lvs, 1)
    z = r.float()
    mus.append(z)
    for t in range(xs.shape[1]):
        z = m.posterior(z, xs[:, t], prev_actions[:, t]).float()
        mus.append(z)
    return torch.stack(mus, 1), None


@torch.no_grad()
def carried_every_frame(m, lat_gpu, act_gpu, starts, lengths, dev, chunk=1024):
    """Carried belief for every frame of every episode: (N, d) float16 centre and (N, d) float16 log-variance (None
    for det). Episodes in chunks, padded to the chunk's longest episode (padding steps are discarded)."""
    N, d = int(lat_gpu.shape[0]), int(m.cfg["d_model"])
    Z = torch.full((N, d), float("nan"), dtype=torch.float16, device=dev)
    LV = torch.full((N, d), float("nan"), dtype=torch.float16, device=dev) if m.gauss else None
    order = np.argsort(lengths)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for i in range(0, len(order), chunk):
            e = order[i:i + chunk]
            Lmax = int(lengths[e].max())
            idx = np.minimum(starts[e][:, None] + np.arange(Lmax)[None], (starts[e] + lengths[e] - 1)[:, None])
            idx_t = torch.from_numpy(idx).to(dev)
            x = m.norm_latent(lat_gpu[idx_t])                                     # (B, Lmax, D)
            a = m.norm_action(act_gpu[idx_t])
            mu, lv = carry(m, x[:, 0], x[:, 1:], a[:, :-1])
            for j, ep in enumerate(e):
                L = int(lengths[ep]); s = int(starts[ep])
                Z[s:s + L] = mu[j, :L].half()
                if LV is not None:
                    LV[s:s + L] = lv[j, :L].half()
    return Z, LV
