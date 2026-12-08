"""Diffusion Policy (XPolicyLab DP, unchanged model and hyper-parameters) on press_button, with and without memory
(docs/PRESS_BUTTON.md §6). Trained on all 50 released demos (no validation split).

DP as shipped (policy/DP/diffusion_policy/config/robot_dp.yaml + default_task.yaml + train.sh): observation =
head camera (3x240x320, ResNet-18 with GroupNorm, ImageNet norm, no crop) + agent_pos (14 joint states); 3 obs steps,
horizon 8, 6 actions executed; DDPM 100 steps, epsilon prediction, ConditionalUnet1D (256, 512, 1024), global
conditioning; AdamW 1e-4 (betas 0.95/0.999, wd 1e-6), cosine with 500 warm-up steps, batch 128, 600 epochs, EMA
(power 0.75, max 0.9999). Windows exactly as its SequenceSampler: 8 frames from start s in [-2, L-3], indices clamped
to the episode (pad 2 before, 5 after).

Arms (the only difference is an extra low-dim observation "mem", normalised like agent_pos):
    none     DP as is
    carried  mem = b_t, the carried memory of the frozen DMT updater, cached on the demos (version 1)
    imprint  mem = mu_t of the memory encoder h -> m (stage teacher, shared rate-limited view), fine-tuned end to end
             with the DP loss; an EMA copy (0.999) of the encoder is kept and used at eval (version 2, as IMPRINT)

One change from DP's loader, the same for all arms: a batch = 8 episodes x 16 windows (the imprint arm has to run the
encoder over whole episodes), instead of 128 windows drawn from all episodes.

    pixi run -e rmbench python scripts/dp_mem_train.py --arm carried --device cuda:0
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DP = ROOT / "submodules/rmbench/XPolicyLab/policy/DP"
sys.path.insert(0, str(DP)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler  # noqa: E402
from diffusion_policy.common.normalize_util import get_image_range_normalizer  # noqa: E402
from diffusion_policy.model.common.lr_scheduler import get_scheduler  # noqa: E402
from diffusion_policy.model.common.normalizer import LinearNormalizer  # noqa: E402
from diffusion_policy.model.diffusion.ema_model import EMAModel  # noqa: E402
from diffusion_policy.model.vision.model_getter import get_resnet  # noqa: E402
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder  # noqa: E402
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy  # noqa: E402

OUT = ROOT / "outputs/pb_dp"
CACHE = ROOT / "data/rmbench/pb50_dino"
N_OBS, HORIZON, N_ACT, PAD_BEFORE, PAD_AFTER = 3, 8, 6, 2, 5


def build_policy(mem_dim):
    obs = dict(head_cam=dict(shape=[3, 240, 320], type="rgb"), agent_pos=dict(shape=[14], type="low_dim"))
    if mem_dim:
        obs["mem"] = dict(shape=[mem_dim], type="low_dim")
    shape_meta = dict(obs=obs, action=dict(shape=[14]))
    sched = DDPMScheduler(num_train_timesteps=100, beta_start=0.0001, beta_end=0.02,
                          beta_schedule="squaredcos_cap_v2", variance_type="fixed_small", clip_sample=True,
                          prediction_type="epsilon")
    enc = MultiImageObsEncoder(shape_meta=shape_meta, rgb_model=get_resnet("resnet18", weights=None),
                               resize_shape=None, crop_shape=None, random_crop=True, use_group_norm=True,
                               share_rgb_model=False, imagenet_norm=True)
    return DiffusionUnetImagePolicy(shape_meta=shape_meta, noise_scheduler=sched, obs_encoder=enc, horizon=HORIZON,
                                    n_action_steps=N_ACT, n_obs_steps=N_OBS, num_inference_steps=100,
                                    obs_as_global_cond=True, diffusion_step_embed_dim=128,
                                    down_dims=[256, 512, 1024], kernel_size=5, n_groups=8, cond_predict_scale=True)


def make_normalizer(act, state, mem):
    nz = LinearNormalizer()
    data = dict(action=torch.from_numpy(act), agent_pos=torch.from_numpy(state))
    if mem is not None:
        data["mem"] = torch.from_numpy(mem)
    nz.fit(data=data, last_n_dims=1, mode="limits")
    nz["head_cam"] = get_image_range_normalizer()
    return nz


class Windows:
    """DP's SequenceSampler windows, grouped by episode."""

    def __init__(self, lens):
        self.lens = np.asarray(lens)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]])
        self.n_windows = int(sum(L - HORIZON + PAD_BEFORE + PAD_AFTER + 1 for L in self.lens))

    def sample(self, rng, eps_per_batch, per_ep):
        eps = rng.choice(len(self.lens), eps_per_batch, replace=False)
        rows, t_in, ep_of = [], [], []
        for j, e in enumerate(eps):
            L = self.lens[e]
            s = rng.integers(-PAD_BEFORE, L - HORIZON + PAD_AFTER + 1, per_ep)
            t = np.clip(s[:, None] + np.arange(HORIZON)[None], 0, L - 1)          # (per_ep, 8) in-episode times
            rows.append(self.starts[e] + t); t_in.append(t); ep_of.append(np.full(per_ep, j))
        return eps, np.concatenate(rows), np.concatenate(t_in), np.concatenate(ep_of)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["none", "carried", "imprint"], required=True)
    ap.add_argument("--run", default="pb_klh48sv_s0")
    ap.add_argument("--stage", default="09")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--steps", type=int, default=0, help="total update steps (overrides --epochs)")
    ap.add_argument("--eps-per-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enc-ema", type=float, default=0.999)
    ap.add_argument("--save-every", type=int, default=20000)
    ap.add_argument("--max-steps-debug", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device
    name = f"dp_{a.arm}_s{a.seed}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)

    meta = json.load(open(CACHE / "meta.json"))
    W = Windows(meta["episode_lengths"])
    act = np.load(CACHE / "action.npy").astype(np.float32)
    state = np.load(CACHE / "qpos.npy").astype(np.float32)
    head = np.load(ROOT / "data/rmbench/pb50_head.npy", mmap_mode="r")
    act_t, state_t = torch.from_numpy(act).to(dev), torch.from_numpy(state).to(dev)

    mem_np, enc, enc_ema, D = None, None, None, None
    if a.arm == "carried":
        mem_np = np.load(ROOT / "outputs/pb_mem" / a.run / f"dmt_{a.stage}" / "carried_b_pb50.npy")
        mem_t = torch.from_numpy(mem_np).to(dev)
    elif a.arm == "imprint":
        from pb_mem import PBData, load_ckpt
        enc, ck = load_ckpt(ROOT / "outputs/pb_mem" / a.run / f"stage_{a.stage}.pt", dev)
        D = PBData(CACHE, dev, stats=ck["stats"])
        enc.eval()
        mem_np = np.zeros((len(act), enc.gain.shape[0]), np.float32)     # normaliser fitted on the initial mu
        with torch.no_grad():
            for i in range(0, D.E, 4):
                eps_ = list(range(i, min(D.E, i + 4)))
                with torch.autocast("cuda", torch.bfloat16):
                    x, q, aa, length, _ = D.episodes(eps_)
                    mu, _ = enc.memory(x, q, aa, length)
                for j, e in enumerate(eps_):
                    mem_np[D.starts[e]:D.ends[e]] = mu[j, :D.len[e]].float().cpu().numpy()
        enc.train()
        enc_ema = copy.deepcopy(enc).eval()
        for p in enc_ema.parameters():
            p.requires_grad_(False)
    mem_dim = 0 if mem_np is None else mem_np.shape[1]

    policy = build_policy(mem_dim).to(dev)
    policy.set_normalizer(make_normalizer(act, state, mem_np))
    policy.normalizer.to(dev)
    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)
    params = list(policy.parameters()) + ([p for p in enc.parameters()] if enc is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)
    steps_per_epoch = math.ceil(W.n_windows / 128)
    total = a.max_steps_debug or a.steps or steps_per_epoch * a.epochs
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=500, num_training_steps=total)
    per_ep = 128 // a.eps_per_batch
    cfg = dict(vars(a), name=name, total_steps=total, steps_per_epoch=steps_per_epoch, n_windows=W.n_windows,
               mem_dim=mem_dim)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    log = open(out / "log.jsonl", "a")
    print(json.dumps(cfg), flush=True)

    def save(path, step):
        st = dict(policy=ema_policy.state_dict(), mem_dim=mem_dim, arm=a.arm, step=step, run=a.run, stage=a.stage)
        if enc_ema is not None:
            st["encoder"] = enc_ema.state_dict()
            st["encoder_cfg"] = enc_ema_cfg
        torch.save(st, path)

    enc_ema_cfg = ck["cfg"] if a.arm == "imprint" else None
    t0, run_loss = time.time(), []
    for step in range(total):
        eps, rows, t_in, ep_of = W.sample(rng, a.eps_per_batch, per_ep)
        r = torch.from_numpy(rows).to(dev)                                    # (128, 8)
        img_rows = np.unique(rows[:, :N_OBS])
        img = torch.from_numpy(head[img_rows]).to(dev)                     # only the frames the batch needs
        pos = torch.from_numpy(np.searchsorted(img_rows, rows[:, :N_OBS])).to(dev)
        obs = dict(head_cam=img[pos].float() / 255.0, agent_pos=state_t[r[:, :N_OBS]])
        if a.arm == "carried":
            obs["mem"] = mem_t[r[:, :N_OBS]]
        elif a.arm == "imprint":
            with torch.autocast("cuda", torch.bfloat16):
                x, q, aa, length, _ = D.episodes(eps)
                mu, _ = enc.memory(x, q, aa, length)                       # (8, T, d_mem), gradients flow
            tt = torch.from_numpy(t_in[:, :N_OBS]).to(dev)
            obs["mem"] = mu.float()[torch.from_numpy(ep_of).to(dev)[:, None], tt]
        loss = policy.compute_loss(dict(obs=obs, action=act_t[r]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema.step(policy)
        if enc_ema is not None:
            with torch.no_grad():
                for pe, p in zip(enc_ema.parameters(), enc.parameters()):
                    pe.lerp_(p, 1 - a.enc_ema)
                for be, b in zip(enc_ema.buffers(), enc.buffers()):
                    be.copy_(b)
        run_loss.append(float(loss))
        if (step + 1) % 500 == 0 or a.max_steps_debug:
            rec = dict(step=step + 1, loss=float(np.mean(run_loss)), lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            run_loss = []
        if (step + 1) % a.save_every == 0:
            save(out / f"ckpt_{step + 1}.pt", step + 1)
    save(out / "final.pt", total)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
