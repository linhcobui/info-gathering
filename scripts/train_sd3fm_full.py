"""Train the full-context SD3-latent flow world model: every target chunk conditions on its episode's whole real past.

    pixi run python scripts/train_sd3fm_full.py --cache data/cache/drawercube_train_sd3_64px.zarr --holdout-last 500 \
        --episodes-per-step 4 --run-name dc_sd3fm_full_s0
    pixi run python scripts/train_sd3fm_full.py --cache data/cache/shellgame_train_sd3_64px.zarr \
        --episodes-per-step 0 --run-name sg3_sd3fm_full_s0

Same model, objective and optimiser as scripts/train_sd3fm.py (the 8-frame runs): adaptive_wm WorldModel (width 256,
4 blocks, 4 heads, patch 2), x-prediction, diffusion forcing on the targets (each its own noise level ~ U(0, 1)),
clean context, x-MSE on targets only; AdamW 1e-4 (betas 0.9/0.99, wd 0.01 on matrices), 500-step warm-up then
constant, grad clip 1, warm-started EMA 0.9999, bf16, compiled. Changes: the context is the whole real past (no
8-frame cut), computed with whole-episode segments and a block attention mask (world_model.models.sd3fm.full_context),
and temporal RoPE (relative frame positions) instead of the additive frame-index code. One step = 128 target chunks
x 16 frames = 2,048 target frames (as 128 windows x 16), drawn from --episodes-per-step episodes (0: as many as
needed). Fixed number of steps (--steps, 250k rule).

Validation (EMA weights; held-out episodes when --holdout-last > 0, prefix val/, else training episodes, prefix fit/):
    flow_loss       the training loss on a fixed set of chunks and noise
    rollout_mse/h   one chunk generated from its whole real past (16 denoising steps, staggered), mean squared error
                    per latent number against the real latent h frames into the chunk, over --rollout-windows windows
    copy_mse/h      the same for repeating the last real frame
"""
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
from world_model.models.sd3fm.episodes import ChunkSampler, EpisodeStore, pack, segment  # noqa: E402
from world_model.models.sd3fm.full_context import NOISY, FullContextWM, ModelConfig, block_mask_for  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--logdir", default="logdir/sd3fm")
    p.add_argument("--holdout-last", type=int, default=0)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--chunks-per-step", type=int, default=128)
    p.add_argument("--episodes-per-step", type=int, default=0, help="0: as many as needed for --chunks-per-step")
    p.add_argument("--slots-per-mb", type=int, default=4096, help="slots per micro-batch (memory)")
    p.add_argument("--steps", type=int, default=250000)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=2)
    p.add_argument("--norm-before-rope", action=argparse.BooleanOptionalAction, default=True,
                   help="QK norm before RoPE: attention sees only frame-index differences (off = sg3_sd3fm_full_s0)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--denoising-steps", type=int, default=16)
    p.add_argument("--validate-every", type=int, default=10000)
    p.add_argument("--val-chunks", type=int, default=512)
    p.add_argument("--rollout-windows", type=int, default=64)
    p.add_argument("--video-every", type=int, default=5)
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vram-limit-gb", type=float, default=None)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wandb-project", default="info-gathering-wm")
    p.add_argument("--wandb-group", default="sd3fm_full")
    p.add_argument("--resume", action="store_true")
    return p


def to_dev(mb, device):
    return {k: v.to(device, non_blocking=True) for k, v in mb.items()}


def noise_targets(mb, gen):
    """tau = 1 on clean / pad slots, U(0, 1) on noisy ones; noisy latents mixed tau * x + (1 - tau) * eps."""
    noisy = mb["kind"] == NOISY
    tau = torch.where(noisy, torch.rand(noisy.shape, device=noisy.device, generator=gen), torch.ones_like(noisy, dtype=torch.float32))
    eps = torch.randn(mb["latents"].shape, device=noisy.device, generator=gen)
    t = tau[..., None, None, None]
    mixed = torch.where(noisy[..., None, None, None], t * mb["latents"] + (1 - t) * eps, mb["latents"])
    return mixed, tau, noisy


def sq_error(model, mb, gen, n_tokens, amp):
    mixed, tau, noisy = noise_targets(mb, gen)
    bm = block_mask_for(mb["kind"], mb["pos"], mb["start"], mb["seg"], n_tokens)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        pred = model(mixed, mb["actions"], tau, mb["pos"], bm)
    err = (pred.float() - mb["latents"]).square() * noisy[..., None, None, None]
    return err.sum(), int(noisy.sum())


@torch.no_grad()
def generate(model, mb, steps, n_tokens, amp, gen):
    """Generate every noisy slot from noise given the clean slots (staggered schedule, x-prediction)."""
    noisy = mb["kind"] == NOISY
    d = torch.where(noisy, mb["pos"] - mb["start"], torch.zeros_like(mb["pos"])).float()
    x = torch.where(noisy[..., None, None, None], torch.randn(mb["latents"].shape, device=noisy.device, generator=gen),
                    mb["latents"])
    bm = block_mask_for(mb["kind"], mb["pos"], mb["start"], mb["seg"], n_tokens)
    n_steps = steps + int(d.max()) if noisy.any() else 0
    for k in range(n_steps):
        tau = torch.where(noisy, ((k - d) / steps).clamp(0, 1), torch.ones_like(d))
        nxt = torch.where(noisy, ((k + 1 - d) / steps).clamp(0, 1), torch.ones_like(d))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            xhat = model(x, mb["actions"], tau, mb["pos"], bm).float()
        v = (xhat - x) / (1 - tau).clamp_min(1e-6)[..., None, None, None]
        x = torch.where(noisy[..., None, None, None], x + (nxt - tau)[..., None, None, None] * v, x)
    return x


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main(argv=None):
    args = parser().parse_args(argv)
    torch._dynamo.config.cache_size_limit = 64
    device = torch.device(args.device)
    if device.type == "cuda" and args.vram_limit_gb:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_limit_gb * 2**30 / total), device)
    torch.manual_seed(args.seed)
    out = Path(args.logdir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    amp = args.precision == "bf16" and device.type == "cuda"

    if args.resume and (out / "config.json").exists():    # RoPE order is not in the state dict: take the run's own
        args.norm_before_rope = json.loads((out / "config.json").read_text())["arguments"].get("norm_before_rope", False)
    store = EpisodeStore(args.cache, args.holdout_last)
    C, h, w = store.latent_shape
    mc = ModelConfig(latent_channels=C, latent_size=h, latent_height=h, latent_width=w, cameras=1, state_dim=1,
                     action_dim=store.action_dim, width=args.width, depth=args.depth, heads=args.heads,
                     patch_size=args.patch_size, temporal_rope=True)
    model = FullContextWM(mc, norm_before_rope=args.norm_before_rope).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_tokens = model.n_tokens
    groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": args.weight_decay},
              {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.99))
    fwd = torch.compile(model, dynamic=False) if args.compile else model

    sampler = ChunkSampler(store, store.train_episodes, args.chunk, args.chunks_per_step, args.episodes_per_step,
                           seed=args.seed)
    val_eps, prefix = ((store.val_episodes, "val") if len(store.val_episodes) else (store.train_episodes, "fit"))
    vs = ChunkSampler(store, val_eps, args.chunk, args.chunks_per_step, args.episodes_per_step, seed=args.seed + 1)
    val_segments = []
    while sum(int((s["kind"] == NOISY).sum()) for s in val_segments) < args.val_chunks * args.chunk:
        val_segments += vs.step()
    val_mbs = pack(store, val_segments, slots_per_mb=args.slots_per_mb)
    rng = np.random.default_rng(args.seed + 2)
    windows = []
    for e in rng.choice(val_eps, size=args.rollout_windows, replace=len(val_eps) < args.rollout_windows):
        L = int(store.lengths[e])
        windows.append((int(e), int(rng.integers(1, L - args.chunk + 1))))
    roll_mbs = pack(store, [segment(store, e, [s], args.chunk) for e, s in windows], slots_per_mb=args.slots_per_mb)

    n_params = sum(p.numel() for p in model.parameters())
    config = dict(arguments=vars(args), model=asdict(mc), data=store.metadata(), parameters=n_params,
                  target_frames_per_step=args.chunks_per_step * args.chunk, git_commit=git("rev-parse", "HEAD"),
                  submodule_commit=git("-C", str(ROOT / "submodules/adaptive_wm"), "rev-parse", "HEAD"),
                  rollout_windows=windows)
    step = 0
    if args.resume and (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        step = int(ck["step"])
        sampler.rng = np.random.default_rng([args.seed, step])
        print(f"resumed at step {step}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(f"{n_params:,} parameters; {len(store.train_episodes):,} train episodes (longest "
          f"{int(store.lengths.max())} frames); {args.steps:,} steps x {args.chunks_per_step} chunks x {args.chunk}",
          flush=True)

    run = None
    if args.wandb:
        import wandb
        id_file = out / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id + "\n")
        run = wandb.init(project=args.wandb_project, group=args.wandb_group, name=args.run_name, config=config,
                         dir=str(out), id=run_id, resume="allow")
    vae = None
    if args.video_every and device.type == "cuda":
        from world_model.encoders.sd3_vae import load_vae
        vae = load_vae(store.attrs.get("vae"), str(device), store.attrs.get("vae_revision"))
        vae.model.encoder = None

    def validate(step, with_video):
        gen = torch.Generator(device).manual_seed(args.seed + 1000)
        tot, n = 0.0, 0
        with torch.no_grad():
            for mb in val_mbs:
                e, k = sq_error(ema, to_dev(mb, device), gen, n_tokens, amp)
                tot, n = tot + float(e), n + k
        metrics = {"flow_loss": tot / (n * C * h * w)}
        err = torch.zeros(args.chunk, device=device)
        cerr = torch.zeros(args.chunk, device=device)
        cnt = torch.zeros(args.chunk, device=device)
        gens = []
        for mb in roll_mbs:
            mb = to_dev(mb, device)
            x = generate(ema, mb, args.denoising_steps, n_tokens, amp, gen)
            noisy = mb["kind"] == NOISY
            d = (mb["pos"] - mb["start"])[noisy]
            e2 = (x[noisy] - mb["latents"][noisy]).square().mean(dim=(1, 2, 3))
            err.index_add_(0, d, e2)
            cnt.index_add_(0, d, torch.ones_like(e2))
            gens.append((mb, x))
        for e, s in windows:
            g0 = int(store.starts[e])
            last = store.latents[g0 + s - 1].float()
            real = store.latents[g0 + s:g0 + min(s + args.chunk, int(store.lengths[e]))].float()
            ce = (real - last).square().mean(dim=(1, 2, 3)).to(device)
            cerr[:len(ce)] += ce
        cnt_c = torch.tensor([sum(1 for e, s in windows if s + j < store.lengths[e]) for j in range(args.chunk)],
                             device=device, dtype=torch.float32)
        r, c = err / cnt.clamp_min(1), cerr / cnt_c.clamp_min(1)
        metrics["rollout_mse/mean"], metrics["copy_mse/mean"] = float(r.mean()), float(c.mean())
        for j in (1, 4, 8, args.chunk):
            metrics[f"rollout_mse/{j}"], metrics[f"copy_mse/{j}"] = float(r[j - 1]), float(c[j - 1])
        videos = []
        if with_video and vae is not None:
            import imageio
            from world_model.encoders.sd3_vae import decode_latents
            vd = out / "validation" / f"step_{step:07d}"
            vd.mkdir(parents=True, exist_ok=True)
            for v in range(min(args.videos, len(windows))):
                e, s = windows[v]
                g0 = int(store.starts[e])
                # locate window v's noisy slots (packing reorders segments): its chunk start and first real latent
                hit = None
                for mb, x in gens:
                    for r_ in range(mb["kind"].shape[0]):
                        sel = (mb["kind"][r_] == NOISY) & (mb["start"][r_] == s)
                        if sel.any() and torch.equal(mb["latents"][r_][sel][0].half().cpu(), store.latents[g0 + s]):
                            hit = (x, r_, sel)
                            break
                    if hit:
                        break
                if hit is None:
                    continue
                x, r_, sel = hit
                ctx = store.latents[g0 + max(0, s - 8):g0 + s].float()
                real = store.latents[g0 + s:g0 + s + int(sel.sum())].float()
                real_rgb = decode_latents(vae, torch.cat([ctx, real]).to(device))
                gen_rgb = np.concatenate([real_rgb[:len(ctx)], decode_latents(vae, x[r_][sel])])
                frames = np.concatenate([real_rgb, gen_rgb], axis=2).repeat(4, 1).repeat(4, 2)
                path = vd / f"rollout_{v}_ep{e}_t{s}.mp4"
                imageio.mimwrite(path, frames, fps=10, macro_block_size=1)
                videos.append(path)
        return metrics, videos

    gen = torch.Generator(device).manual_seed(args.seed)
    last_stop = min(args.steps, args.max_steps or args.steps)
    n_val = step // args.validate_every
    tick, frames_since = time.perf_counter(), 0
    try:
        while step < last_stop:
            mbs = pack(store, sampler.step(), slots_per_mb=args.slots_per_mb)
            n_target = sum(int((mb["kind"] == NOISY).sum()) for mb in mbs)
            lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup_steps))
            for g in optimizer.param_groups:
                g["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for mb in mbs:
                e, _ = sq_error(fwd, to_dev(mb, device), gen, n_tokens, amp)
                loss = e / (n_target * C * h * w)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                loss.backward()
                total = total + loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            frames_since += n_target
            decay = min(args.ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for t, s in zip(ema.parameters(), model.parameters()):
                    t.lerp_(s, 1 - decay)
            if step == 1 or step % 100 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                log = dict(step=step, loss=float(total), lr=lr, grad_norm=float(norm), micro_batches=len(mbs),
                           target_frames=n_target, target_frames_per_s=frames_since / (now - tick),
                           steps_per_s=(100 if step > 1 else 1) / (now - tick))
                if device.type == "cuda":
                    log["gpu_peak_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
                tick, frames_since = now, 0
                with (out / "training.jsonl").open("a") as f:
                    f.write(json.dumps(log) + "\n")
                print(json.dumps(log), flush=True)
                if run:
                    run.log({f"train/{k}": v for k, v in log.items() if k != "step"}, step=step)
            if step % args.validate_every == 0 or step == last_stop:
                n_val += 1
                metrics, videos = validate(step, bool(args.video_every) and (n_val % args.video_every == 0
                                                                              or step == args.steps))
                payload = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                               step=step, config=config)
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
                tick, frames_since = time.perf_counter(), 0
        if step >= args.steps:
            torch.save(dict(ema=ema.state_dict(), config=config, step=step), out / "final_ema.pt")
            print(f"done: {out / 'final_ema.pt'}", flush=True)
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
