"""Train the SD3-latent flow-matching world model (submodules/adaptive_wm/IsaacLab_wm) on one latent cache.

    pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train_sd3_64px.zarr --run-name sg3_h8f16 \
        --vram-limit-gb 10
    pixi run python scripts/train_sd3fm.py --cache data/cache/drawercube_train_sd3_64px.zarr --holdout-last 500 \
        --run-name dc_h8f16 --vram-limit-gb 10

Model, objective and sampler are imported unchanged from the submodule: `model.WorldModel`,
`flow_matching.training_loss` / `rollout`. The optimiser recipe copies its train.py: AdamW (betas 0.9/0.99, weight
decay on matrices only), linear warm-up then constant LR, gradient clipping, bf16 autocast, warm-started EMA used for
validation. Defaults are the user's settings (2026-11-08): n_history 8 + H 16, x-prediction, diffusion forcing,
frameskip 1 (the cache's), temporal RoPE (since 2026-11-11), no proprio (the state input is a constant zero with loss weight 0), batch 256,
10 epochs.

Validation (every --validate-every steps, on the EMA weights) uses held-out episodes when --holdout-last > 0
(prefix `val/`), otherwise fixed training windows (prefix `fit/`):
    flow_loss        the training objective (x-MSE on future frames) at fixed noise, over --val-windows windows
    rollout_mse/h    mean squared error per latent number between the generated and the real latent, h frames after
                     the context (16 denoising steps, staggered schedule), over --rollout-windows windows
    copy_mse/h       the same error for "repeat the last context frame", a no-dynamics reference
Every --video-every validations, a few rollouts are decoded with the SD3 VAE: real (left) | generated (right).

P_txt (--events FILE, 2026-11-12): the WM becomes EventLogAdaLNWM (src/world_model/models/sd3fm/event_encoder.py): a
bidirectional encoder over the ordered event log (RoPE on event order, no timestamps) gives one 512-d vector that
conditions every block by AdaLN; encoder, AdaLN layers and WM are trained together from scratch on the flow loss.
Each window's log = every event written at or before its last context frame (docs/ABLATIONS.md §3a).
P_key-frames (--events FILE --key-frames, 2026-11-13): same, and each event token also gets FrameEnc of the SD3 latent at
the event's write frame.
Recurrent student, stage 2 (--events FILE --recurrent-student DIR --init-from CKPT, docs/ABLATIONS.md §10): the event
encoder is replaced by the recurrent student f_u of DIR (stage 1, scripts/train_recurrent_student.py); each window's
memory is f_u rolled out over the events written at or before its last context frame (each event's input = the
8 real frames + actions up to its write frame), and WM + AdaLN + f_u train on the flow loss with full BPTT through
those <= n_max updates. --init-from loads a P_txt checkpoint's WM ("wm.*" of 'model' and 'ema'); with plain --events
(no student) it loads the whole P_txt model (the equal-steps control). Both start a fresh optimiser at step 0.
P_SMT (--memory-key smt_z/<run>, 2026-11-17, H4): the WM becomes MemoryAdaLNWM; each window's memory is the frozen
SMT teacher's z at its LAST CONTEXT FRAME (teacher over frames 0..t of the episode), read from that array of the
latent cache zarr (scripts/cache_smt_memory.py), broadcast to all frames of the window. WM + AdaLN from scratch.
SMT fine-tune (--smt-finetune DIR --smt-memory posterior|teacher, user 2026-11-18, IMPRINT-style): the SMT teacher
(+ posterior) of DIR/final.pt trains WITH a new MemoryAdaLNWM (src/world_model/models/smt_sd3/finetune.py). posterior:
memory of a window ending at frame t+1 = f_post(z_t, x_{t+1}, a_t), + --coef-post x MSE(that, teacher z_{t+1}) (both
live) + --coef-unif x uniformity; teacher: memory = teacher z_{t+1}, + uniformity. One AdamW, EMA over everything.
Per-frame clock (--frame-student DIR instead of --recurrent-student, 2026-11-14, "BPTT through all time"): f_u updates
z at EVERY frame (FrameRecurrentStudent); each step samples --episodes-per-step training episodes and batch-size /
episodes-per-step windows in each, rolls f_u once over each episode from frame 0 to its latest window, and backprops
the flow loss through the whole rollout (no truncation).
"""
import functools
import argparse
import copy
import json
import math
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders.sd3_vae import import_adaptive_wm  # noqa: E402
from world_model.models.sd3fm.data import LatentWindows  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs  # noqa: E402
from world_model.models.sd3fm.recurrent_student import (RecurrentMemoryWM, event_obs_bank, frame_memory,  # noqa: E402
                                                        frame_student_from_dir, student_from_dir)

import_adaptive_wm()
from flow_matching import FlowConfig, rollout, training_loss  # noqa: E402
from model import ModelConfig, WorldModel  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--logdir", default="logdir/sd3fm")
    p.add_argument("--holdout-last", type=int, default=0, help="last N episodes held out for validation")
    p.add_argument("--n-history", type=int, default=8)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--prediction-type", choices=["x", "v"], default="x")
    p.add_argument("--loss-type", choices=["auto", "x", "v"], default="auto")
    p.add_argument("--diffusion-forcing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--timestep-sampling", choices=["uniform", "logit_normal"], default="uniform")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=2)
    p.add_argument("--condition", choices=["additive", "tokens"], default="additive")
    p.add_argument("--temporal-rope", action=argparse.BooleanOptionalAction, default=True,
                   help="RoPE over frame index in temporal attention instead of the additive sinusoidal frame "
                        "embedding (default on since 2026-11-11; runs before then used --no-temporal-rope)")
    p.add_argument("--batch-size", type=int, default=256, help="windows per optimiser step")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per step (batch-size must divide)")
    p.add_argument("--epochs", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=None, help="total optimiser steps; overrides --epochs when given")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--denoising-steps", type=int, default=16)
    p.add_argument("--validate-every", type=int, default=2000)
    p.add_argument("--val-windows", type=int, default=1024)
    p.add_argument("--rollout-windows", type=int, default=64)
    p.add_argument("--video-every", type=int, default=5, help="decode videos every N validations (0: never)")
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vram-limit-gb", type=float, default=None,
                   help="cap this process's PyTorch allocations (torch.cuda.set_per_process_memory_fraction)")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests); the schedule still uses --epochs")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wandb-project", default="info-gathering-wm")
    p.add_argument("--wandb-group", default="sd3fm")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--events", default=None, help="P_txt: npz of premade event lists (frame, cls, ep_ptr), e.g. a "
                   "student's events_all.npz; enables the event-log encoder + AdaLN memory")
    p.add_argument("--memory-dim", type=int, default=512, help="P_txt: encoder width = AdaLN memory size")
    p.add_argument("--key-frames", action="store_true", help="P_key-frames: add FrameEnc(SD3 latent at each event's "
                   "write frame) to its token (needs --events)")
    p.add_argument("--recurrent-student", default=None, help="stage-1 recurrent student dir (model.pt): replaces "
                   "the event encoder (needs --events)")
    p.add_argument("--frame-student", default=None, help="per-frame recurrent student dir (model.pt): per-frame clock, "
                   "full BPTT from frame 0 (needs --events)")
    p.add_argument("--episodes-per-step", type=int, default=8, help="per-frame clock: episodes sampled per step")
    p.add_argument("--init-from", default=None, help="checkpoint to start from (weights only, fresh optimiser): "
                   "a P_txt latest.pt / final_ema.pt")
    p.add_argument("--n-max", type=int, default=None, help="P_txt: padded log length (default: longest log)")
    p.add_argument("--smt-finetune", default=None, help="SMT run dir (final.pt): fine-tune its teacher with the WM")
    p.add_argument("--smt-memory", choices=["posterior", "teacher"], default="posterior")
    p.add_argument("--coef-post", type=float, default=1.0, help="SMT fine-tune: posterior consistency weight")
    p.add_argument("--coef-unif", type=float, default=0.1, help="SMT fine-tune: uniformity weight")
    p.add_argument("--smt-b-dim", type=int, default=0, help="SMT fine-tune: > 0 = the WM reads an 8-d bottleneck b = "
                   "mu(h(z)) through its own posterior f_b instead of z (docs/CARRIED_B.md stage 1.5)")
    p.add_argument("--smt-b-init", default=None, help="stage-1 bottleneck net.pt to initialise h from")
    p.add_argument("--smt-cache", default=None, help="SMT fine-tune when the SMT runs at a frameskip (OGBar k5, "
                   "2026-11-22): its latent cache; step j = raw frame k*j of the same episode. The memory of a window "
                   "whose last context frame is raw frame r is the SMT's at step floor(r / k) (frames <= r only)")
    p.add_argument("--smt-frameskip", type=int, default=1)
    p.add_argument("--lift-key", default=None, help="(N,) uint8 event array in the cache (e.g. lift_onset, from the "
                   "actions only): --lift-frac of every batch is drawn from windows whose PREDICTED frames contain one")
    p.add_argument("--lift-frac", type=float, default=0.0)
    p.add_argument("--init-wm-from", default=None, help="plain WorldModel checkpoint (e.g. P_ctx final_ema.pt) to "
                   "initialise the memory WM's backbone from (model and EMA; memory layers keep their zero init)")
    p.add_argument("--episode-code", type=int, default=0, help="OGBar fit test (2026-11-23): >0 = one free learned "
                   "vector of this size per episode as the AdaLN memory (auto-decoder, label-free; train episodes only)")
    p.add_argument("--code-lr-mult", type=float, default=30.0, help="episode codes: LR = this x --lr, no weight decay")
    p.add_argument("--code-init-std", type=float, default=0.1)
    p.add_argument("--memory-key", default=None, help="P_SMT: array in the cache zarr with a frozen memory per frame "
                   "(e.g. smt_z/sg04s_smt_s0); window memory = its row at the last context frame")
    return p


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def evenly(starts, n):
    if len(starts) == 0:
        return starts
    return starts[np.linspace(0, len(starts) - 1, min(n, len(starts))).astype(int)]


FRAME = {}                                                                     # per-frame clock: lat, act, starts
MEMORY = {}                                                                    # P_SMT: z (N, d) fp16 per frame
AUX_LOG = {}                                                                   # SMT fine-tune: last flow / post / unif
SMTFT = {}                                                                     # SMT fine-tune: raw lat/act, bounds
EPCODE = {}                                                                    # episode codes: episode_ends


def smt_bind(model, starts, n_history, device):
    """SMT fine-tune: model.wm bound to the memory of each window's last context frame (graph kept when grads are on),
    and the extra losses."""
    from world_model.models.smt_sd3.finetune import episode_rows
    starts = np.asarray(starts)
    last = starts + n_history - 1                                              # global last context frame
    ep = np.searchsorted(SMTFT["ends"], last, side="right")
    e0 = SMTFT["starts"][ep]
    t_last = last - e0
    if SMTFT.get("k", 1) > 1:                                                  # SMT at a frameskip (OGBar k5)
        t_last = t_last // SMTFT["k"]
        e0 = SMTFT["s5"][ep]
        if (t_last < 1).any():
            raise ValueError("a window ends before SMT step 1 (needs n_history >= frameskip)")
    lat, act = episode_rows(SMTFT["lat"], SMTFT["act"], e0, t_last, model.smt.window)
    m, aux = model.memory(lat.to(device, non_blocking=True), act.to(device, non_blocking=True),
                          torch.from_numpy(t_last).to(device))
    return functools.partial(model.wm, memory=m), aux


def window_memory(Z, starts, n_history):
    """Frozen per-frame memory of each window: the row of its last context frame (built from frames <= it only)."""
    return Z[torch.as_tensor(np.asarray(starts), dtype=torch.long) + n_history - 1]


def frame_bind(model, starts, n_history, device):
    """Per-frame clock: model.wm with the memory after each window's last context frame (graph kept for BPTT)."""
    starts = np.asarray(starts)
    ep = np.searchsorted(FRAME["ends"], starts, side="right")
    z = frame_memory(model.student, FRAME["lat"], FRAME["act"], FRAME["starts"][ep], starts + n_history - 1, device,
                     chunk=None if torch.is_grad_enabled() else 16)
    return functools.partial(model.wm, memory=z)


@torch.no_grad()
def bind(model, logs, starts, n_history, device):
    """The model with this batch's event log bound (P_txt), or the model itself."""
    if FRAME:
        return frame_bind(model, starts, n_history, device)
    if SMTFT:
        return smt_bind(model, starts, n_history, device)[0]
    if MEMORY:
        return functools.partial(model, memory=window_memory(MEMORY["z"], starts, n_history).to(device).float())
    if EPCODE:                                     # the code lookup runs inside model.forward, so it gets gradients
        ep = np.searchsorted(EPCODE["ends"], np.asarray(starts) + n_history - 1, side="right")
        return functools.partial(model, ep=torch.from_numpy(ep).to(device))
    if logs is None:
        return model
    if getattr(logs, "obs_bank", None) is not None:                            # recurrent student
        rows, mask = logs.rows(starts, n_history)
        return functools.partial(model, obs=logs.obs_bank[rows].to(device, non_blocking=True).float(),
                                 mask=mask.to(device))
    out = logs.gather(starts, n_history)
    kw = dict(events=out[0].to(device), mask=out[1].to(device))
    if len(out) == 3:                                                          # P_key-frames
        kw["frames"] = out[2].to(device, non_blocking=True)
    return functools.partial(model, **kw)


def validate(ema, data, starts, fc, args, device, out_dir, decode_vae=None, logs=None):
    ema.eval()
    gen = torch.Generator(device).manual_seed(args.seed + 1000)
    losses = []
    loss_starts = evenly(starts, args.val_windows)
    for i in range(0, len(loss_starts), args.batch_size):
        z, a = data.gather(loss_starts[i:i + args.batch_size])
        z, a = z.to(device), a.to(device)
        q = torch.zeros(*z.shape[:2], 1, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16" and device.type == "cuda"):
            loss, _ = training_loss(bind(ema, logs, loss_starts[i:i + args.batch_size], args.n_history, device),
                                    z, q, a, fc, generator=gen)
        losses.append(float(loss) * len(z))
    metrics = {"flow_loss": sum(losses) / len(loss_starts)}

    K, H = args.n_history, args.horizon
    roll_starts = evenly(starts, args.rollout_windows)
    z, a = data.gather(roll_starts)
    z, a = z.to(device), a.to(device)
    q = torch.zeros(*z.shape[:2], 1, device=device)
    pred, _ = rollout(bind(ema, logs, roll_starts, K, device), z[:, :K], q[:, :K], a[:, K - 1:], args.prediction_type, args.denoising_steps,
                      prediction_horizon=H, schedule="staggered" if args.diffusion_forcing else "lockstep",
                      generator=gen, n_history=K, history_actions=a[:, :K - 1] if K > 1 else None)
    real = z[:, K:]
    err = (pred.float() - real).square().mean(dim=(0, 2, 3, 4, 5))            # (H,) per frame after the context
    copy_err = (z[:, K - 1:K] - real).square().mean(dim=(0, 2, 3, 4, 5))
    metrics["rollout_mse/mean"] = float(err.mean())
    metrics["copy_mse/mean"] = float(copy_err.mean())
    for h in (1, 4, 8, H):
        if h <= H:
            metrics[f"rollout_mse/{h}"] = float(err[h - 1])
            metrics[f"copy_mse/{h}"] = float(copy_err[h - 1])

    videos = []
    if decode_vae is not None:
        import imageio
        from world_model.encoders.sd3_vae import decode_latents
        out_dir.mkdir(parents=True, exist_ok=True)
        for v in range(min(args.videos, len(z))):
            real_rgb = decode_latents(decode_vae, z[v, :, 0])                     # (T, 64, 64, 3): context + future
            gen_rgb = np.concatenate([real_rgb[:K], decode_latents(decode_vae, pred[v, :, 0])])
            frames = np.concatenate([real_rgb, gen_rgb], axis=2).repeat(4, 1).repeat(4, 2)
            path = out_dir / f"rollout_{v}.mp4"
            imageio.mimwrite(path, frames, fps=10, macro_block_size=1)
            videos.append(path)
    return metrics, videos


def main(argv=None):
    args = parser().parse_args(argv)
    if args.batch_size % args.grad_accum:
        raise ValueError("--grad-accum must divide --batch-size")
    device = torch.device(args.device)
    if device.type == "cuda" and args.vram_limit_gb:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_limit_gb * 2**30 / total), device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.logdir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and (out / "config.json").exists():
        # RoPE buffers are not in the state dict, so a checkpoint would load silently into the wrong variant
        saved = json.loads((out / "config.json").read_text())["model"].get("temporal_rope", False)
        if saved != args.temporal_rope:
            print(f"resume: temporal_rope taken from the run's config ({saved})", flush=True)
            args.temporal_rope = saved

    data = LatentWindows(args.cache, args.n_history, args.horizon, args.holdout_last)
    C, h, w = data.latent_shape
    mc = ModelConfig(latent_channels=C, latent_size=h, latent_height=h, latent_width=w, cameras=1, state_dim=1,
                     action_dim=data.action_dim, width=args.width, depth=args.depth, heads=args.heads,
                     patch_size=args.patch_size, condition=args.condition, temporal_rope=args.temporal_rope)
    fc = FlowConfig(prediction_type=args.prediction_type, diffusion_forcing=args.diffusion_forcing,
                    state_loss_weight=0.0, n_history=args.n_history, timestep_sampling=args.timestep_sampling,
                    loss_type=args.loss_type)
    logs = None
    if args.events:
        logs = EventLogs(args.events, data.episode_ends, args.n_max)
        meta = Path(args.events).with_suffix(".json")
        n_classes = len(json.loads(meta.read_text())["classes"]) - 1 if meta.exists() else logs.n_classes
        if args.key_frames:
            logs.attach_latents(data.latents)
        if args.frame_student:
            import zarr
            student, _ = frame_student_from_dir(Path(args.frame_student) / "model.pt")
            FRAME.update(lat=data.latents.reshape(len(data.latents), -1),
                         act=torch.from_numpy(zarr.open_group(args.cache, mode="r")["action"][:].astype(np.float32)),
                         starts=np.r_[0, data.episode_ends[:-1]], ends=data.episode_ends)
            model = RecurrentMemoryWM(mc, student, memory_dim=args.memory_dim).to(device)
        elif args.recurrent_student:
            student, _ = student_from_dir(Path(args.recurrent_student) / "model.pt")
            ev = np.load(args.events)
            import zarr
            logs.obs_bank = event_obs_bank(student, data.latents, zarr.open_group(args.cache, mode="r")["action"][:],
                                           data.episode_ends, ev["frame"], ev["ep_ptr"])
            print(f"event obs bank: {tuple(logs.obs_bank.shape)} ({logs.obs_bank.numel() * 2 / 1e9:.2f} GB, CPU)",
                  flush=True)
            model = RecurrentMemoryWM(mc, student, memory_dim=args.memory_dim).to(device)
        else:
            model = EventLogAdaLNWM(mc, n_classes, memory_dim=args.memory_dim, key_frames=args.key_frames).to(device)
    elif args.smt_finetune:
        import zarr
        from world_model.models.smt_sd3.finetune import SmtFinetuneWM
        from world_model.models.smt_sd3.model import smt_from_checkpoint
        smt, _ = smt_from_checkpoint(Path(args.smt_finetune) / "final.pt")
        smt.cfg["unif_sample"] = smt.cfg.get("unif_sample", 512)
        if args.smt_cache:                       # SMT at a frameskip: its own cache, raw frame r -> step r // k
            g5 = zarr.open_group(args.smt_cache, mode="r")
            e5 = g5["episode_ends"][:].astype(np.int64)
            if len(e5) != len(data.episode_ends):
                raise ValueError("--smt-cache has a different episode count")
            l5 = torch.empty(g5["latents"].shape, dtype=torch.float16)
            for i0 in range(0, l5.shape[0], 1 << 20):
                l5[i0:i0 + (1 << 20)] = torch.from_numpy(g5["latents"][i0:i0 + (1 << 20)])
            SMTFT.update(lat=l5, act=torch.from_numpy(g5["action"][:].astype(np.float32)), k=int(args.smt_frameskip),
                         starts=np.r_[0, data.episode_ends[:-1]], ends=data.episode_ends, s5=np.r_[0, e5[:-1]])
        else:
            SMTFT.update(lat=data.latents, act=torch.from_numpy(zarr.open_group(args.cache, mode="r")["action"][:].astype(np.float32)),
                         starts=np.r_[0, data.episode_ends[:-1]], ends=data.episode_ends)
        model = SmtFinetuneWM(mc, smt.train(), mode=args.smt_memory, b_dim=args.smt_b_dim,
                              b_init=args.smt_b_init).to(device)
    elif args.episode_code:
        from world_model.models.sd3fm.adaln_memory import EpisodeCodeWM
        EPCODE.update(ends=data.episode_ends)
        model = EpisodeCodeWM(mc, len(data.episode_ends), args.episode_code, args.code_init_std).to(device)
    elif args.memory_key:
        import zarr
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        arr = zarr.open_group(args.cache, mode="r")[args.memory_key]
        if arr.shape[0] != len(data.latents):
            raise ValueError(f"{args.memory_key} has {arr.shape[0]} rows, the cache {len(data.latents)} frames")
        MEMORY.update(z=torch.from_numpy(arr[:]), attrs=dict(arr.attrs))
        model = MemoryAdaLNWM(mc, memory_dim=arr.shape[1]).to(device)
    else:
        model = WorldModel(mc).to(device)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        strip = lambda sd: {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
        src_model, src_ema = strip(ck0.get("model", ck0["ema"])), strip(ck0["ema"])
        if args.recurrent_student or args.frame_student:
            model.wm.load_state_dict({k.removeprefix("wm."): v for k, v in src_model.items() if k.startswith("wm.")})
        else:
            model.load_state_dict(src_model)
        print(f"initialised from {args.init_from} (step {ck0.get('step')})", flush=True)
    if args.init_wm_from:                       # P_ctx backbone into the memory WM (memory layers stay zero-init)
        ck0 = torch.load(args.init_wm_from, map_location="cpu", weights_only=False)
        wm_ = model.wm.wm if (hasattr(model, "smt") or hasattr(model, "codes")) else model.wm
        wm_.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck0["ema"].items()})
        print(f"backbone initialised from {args.init_wm_from} (step {ck0.get('step')})", flush=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if args.init_from:
        if args.recurrent_student or args.frame_student:
            ema.wm.load_state_dict({k.removeprefix("wm."): v for k, v in src_ema.items() if k.startswith("wm.")})
        else:
            ema.load_state_dict(src_ema)
    code_p = [model.codes.weight] if args.episode_code else []
    rest = [p for p in model.parameters() if all(p is not q for q in code_p)]
    groups = [{"params": [p for p in rest if p.ndim >= 2], "weight_decay": args.weight_decay},
              {"params": [p for p in rest if p.ndim < 2], "weight_decay": 0.0}]
    if code_p:
        groups.append({"params": code_p, "weight_decay": 0.0, "lr_mult": args.code_lr_mult})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99))
    n_params = sum(p.numel() for p in model.parameters())

    W = len(data.train_starts)
    LIFT_STARTS = None
    if args.lift_key and args.lift_frac > 0:   # windows whose predicted frames (after the n_history context) hold an event
        import zarr
        ev = zarr.open_group(args.cache, mode="r")[args.lift_key][:].astype(bool)
        cs_ = np.r_[0, np.cumsum(ev)]
        lo, hi = data.train_starts + args.n_history, data.train_starts + data.length
        LIFT_STARTS = data.train_starts[cs_[hi] - cs_[lo] > 0]
        print(f"{args.lift_key}: {len(LIFT_STARTS)} of {W} train windows hold an event in their predicted frames; "
              f"{args.lift_frac:.0%} of each batch drawn from them", flush=True)
    batches_per_epoch = W // args.batch_size
    total_steps = args.steps if args.steps else int(math.ceil(args.epochs * batches_per_epoch))
    val_starts, prefix = (data.val_starts, "val") if len(data.val_starts) else (data.train_starts, "fit")
    config = dict(arguments=vars(args), model=asdict(mc), flow=asdict(fc), data=data.metadata(),
                  parameters=n_params, total_steps=total_steps, batches_per_epoch=batches_per_epoch,
                  windows_seen=total_steps * args.batch_size, frames_per_window=data.length,
                  events=None if logs is None else dict(path=args.events, n_max=logs.n_max, n_classes=n_classes,
                                                        key_frames=bool(args.key_frames),
                                                        mean_events=float(logs.lengths.mean()),
                                                        recurrent_student=args.recurrent_student,
                                                        frame_student=args.frame_student,
                                                        clock="frame" if args.frame_student else "event"),
                  init_from=args.init_from,
                  smt_finetune=None if not args.smt_finetune else dict(run=args.smt_finetune, mode=args.smt_memory,
                                                                       smt_cache=args.smt_cache, smt_frameskip=args.smt_frameskip,
                                                                       coef_post=args.coef_post, coef_unif=args.coef_unif,
                                                                       b_dim=args.smt_b_dim, b_init=args.smt_b_init),
                  episode_code=None if not args.episode_code else dict(dim=args.episode_code, lr_mult=args.code_lr_mult,
                                                                       init_std=args.code_init_std),
                  memory=None if not MEMORY else dict(key=args.memory_key, dim=int(MEMORY["z"].shape[1]),
                                                      source=MEMORY["attrs"]),
                  git_commit=git_commit(), submodule_commit=subprocess.run(
                      ["git", "-C", str(ROOT / "submodules/adaptive_wm"), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip() or None)

    step = 0
    if args.resume and (out / "latest.pt").exists():
        ckpt = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt["step"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu(), device)
        print(f"resumed {out / 'latest.pt'} at step {step}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(f"{n_params:,} parameters; {W:,} train windows of {data.length} frames; {len(val_starts):,} {prefix} "
          f"windows; {total_steps:,} steps of {args.batch_size} ({total_steps / batches_per_epoch:.2f} epochs)", flush=True)

    run = None
    if args.wandb:
        import wandb
        id_file = out / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id + "\n")
        run = wandb.init(project=args.wandb_project, group=args.wandb_group, name=args.run_name, config=config,
                         dir=str(out), id=run_id, resume="allow")
    decode_vae = None
    if args.video_every and device.type == "cuda":
        from world_model.encoders.sd3_vae import load_vae
        decode_vae = load_vae(data.attrs.get("vae"), str(device), data.attrs.get("vae_revision"))
        decode_vae.model.encoder = None                                    # decoding only

    if args.recurrent_student or args.frame_student or args.smt_finetune:   # compile the WM only (memory stays eager)
        if args.compile:
            model.wm.compile()
        fwd = model
    else:
        fwd = torch.compile(model) if args.compile else model
    use_amp = args.precision == "bf16" and device.type == "cuda"
    micro = args.batch_size // args.grad_accum
    epoch, skip = divmod(step, batches_per_epoch)
    n_val = step // args.validate_every
    last_stop = args.max_steps if args.max_steps is not None else total_steps
    tick, windows_since = time.perf_counter(), 0
    try:
        while step < min(total_steps, last_stop):
            order = torch.randperm(W, generator=torch.Generator().manual_seed(args.seed + epoch)).numpy()
            for b in range(skip, batches_per_epoch):
                if step >= min(total_steps, last_stop):
                    break
                batch = data.train_starts[order[b * args.batch_size:(b + 1) * args.batch_size]]
                if LIFT_STARTS is not None:
                    n_l = int(round(args.lift_frac * len(batch)))
                    rl = np.random.default_rng(args.seed * 7_919 + step)
                    batch = batch.copy(); batch[:n_l] = LIFT_STARTS[rl.integers(0, len(LIFT_STARTS), n_l)]
                    batch = batch[rl.permutation(len(batch))]
                if FRAME:                                          # per-frame clock: a few episodes, many windows each
                    rs = np.random.default_rng(args.seed * 1_000_003 + step)
                    eps = rs.choice(data.train_episodes, args.episodes_per_step, replace=False)
                    per = args.batch_size // args.episodes_per_step
                    st, en = FRAME["starts"][eps], FRAME["ends"][eps] - data.length
                    batch = (st[:, None] + (rs.random((len(eps), per)) * (en - st + 1)[:, None]).astype(np.int64)).ravel()
                lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup_steps))
                for g in optimizer.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for m in range(args.grad_accum):
                    mb = batch[m * micro:(m + 1) * micro]
                    z, a = data.gather(mb)
                    z, a = z.to(device, non_blocking=True), a.to(device, non_blocking=True)
                    q = torch.zeros(*z.shape[:2], 1, device=device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        aux = None
                        if SMTFT:
                            f_, aux = smt_bind(model, mb, args.n_history, device)
                        else:
                            f_ = frame_bind(model, mb, args.n_history, device) if FRAME else bind(fwd, logs, mb, args.n_history, device)
                        loss, _ = training_loss(f_, z, q, a, fc)
                        if aux is not None:
                            AUX_LOG.update(flow=float(loss.detach()), post=float(aux["post"].detach()),
                                           unif=float(aux["unif"].detach()))
                            loss = loss + args.coef_post * aux["post"] + args.coef_unif * aux["unif"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {step}")
                    (loss / args.grad_accum).backward()
                    total_loss = total_loss + loss.detach() / args.grad_accum
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                windows_since += len(batch)
                decay = min(args.ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for t, s in zip(ema.parameters(), model.parameters()):
                        t.lerp_(s, 1 - decay)
                if step == 1 or step % 50 == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    now = time.perf_counter()
                    log = dict(step=step, epoch=step / batches_per_epoch, loss=float(total_loss), lr=lr, **AUX_LOG,
                               grad_norm=float(norm), windows_per_s=windows_since / (now - tick))
                    if device.type == "cuda":
                        log["gpu_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                    tick, windows_since = now, 0
                    with (out / "training.jsonl").open("a") as f:
                        f.write(json.dumps(log) + "\n")
                    print(json.dumps(log), flush=True)
                    if run:
                        run.log({f"train/{k}": v for k, v in log.items() if k != "step"}, step=step)
                if step % args.validate_every == 0 or step == min(total_steps, last_stop):
                    n_val += 1
                    want_video = decode_vae is not None and args.video_every and n_val % args.video_every == 0
                    metrics, videos = validate(ema, data, val_starts, fc, args, device,
                                               out / "validation" / f"step_{step:07d}",
                                               decode_vae if (want_video or step == total_steps) else None, logs)
                    payload = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                                   step=step, config=config, torch_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
                    torch.save(payload, out / "latest.pt.tmp")
                    (out / "latest.pt.tmp").replace(out / "latest.pt")
                    line = {f"{prefix}/{k}": v for k, v in metrics.items()}
                    with (out / "validation.jsonl").open("a") as f:
                        f.write(json.dumps(dict(step=step, **line)) + "\n")
                    print(json.dumps(dict(step=step, **line)), flush=True)
                    if run:
                        import wandb
                        line.update({f"{prefix}/video_{i}": wandb.Video(str(p), format="mp4") for i, p in enumerate(videos)})
                        run.log(line, step=step)
                    tick, windows_since = time.perf_counter(), 0
            epoch += 1
            skip = 0
        if step >= total_steps:
            torch.save(dict(ema=ema.state_dict(), config=config, step=step), out / "final_ema.pt")
            print(f"done: {out / 'final_ema.pt'}", flush=True)
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
