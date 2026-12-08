"""A new decoder for the frozen cube-drawer DreamerV3 (user 2026-12-01: "just change the decoder"): Dreamer state ->
SD3-VAE latent (16 x 8 x 8), then the frozen SD3 VAE renders the 64 px frame, i.e. the same pixel path as the SD3
flow-matching models, so the slot reader sees frames of the same quality.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pixi run python scripts/dreamer_sd3_decoder_dc.py \
        --checkpoint logdir/world_model/dreamerv3_dcv3red_tbptt256/<run>/checkpoints/wm_step0150000.pt

The Dreamer is frozen. Its POSTERIOR state (stoch 32x16 one-hots flattened + deter 2048 = 2560 numbers) is computed by
filtering whole training episodes from frame 0 (as at eval), for --episodes training episodes (0..N-1, every
--stride-th frame kept); target = the cached SD3 latent of the same frame (data/cache/drawercube_v3red_train_sd3_64px.zarr).
Decoder: Linear 2560 -> 256x4x4, ConvTranspose to 128x8x8, 2 conv blocks, conv to 16 (GELU), MSE on the latents,
AdamW 3e-4, --steps x --batch. Monitored on episodes 4400-4499 (training episodes not used for the decoder): latent MSE
vs the mean-latent baseline, and the slot reader on the decoded first_open frame (the ceiling).
Writes outputs/dreamer_sd3dec/<name>/decoder.pt + metrics.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
STORE = "data/drawercube_v3red_train.zarr"
CACHE = "data/cache/drawercube_v3red_train_sd3_64px.zarr"


class Dec(nn.Module):
    def __init__(self, F=2560):
        super().__init__()
        self.fc = nn.Sequential(nn.LayerNorm(F), nn.Linear(F, 256 * 16), nn.GELU())
        self.net = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.GELU(),
                                 nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(128, 16, 3, padding=1))

    def forward(self, f):
        return self.net(self.fc(f).view(-1, 256, 4, 4))


def feat(post):
    """post TensorDict (..., stoch (32, 16), deter 2048) -> (..., 2560) float32."""
    return torch.cat([post["stoch"].flatten(-2).float(), post["deter"].float()], -1)


@torch.no_grad()
def posteriors(model, g, eps, dev, batch=2):
    """Per episode: (T, 2560) posterior features over all its frames, filtered from frame 0."""
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    out = {}
    for b0 in range(0, len(eps), batch):
        bt = eps[b0:b0 + batch]
        lens = [int(ends[e] - starts[e]) for e in bt]
        T = max(lens)
        img = np.zeros((len(bt), T, 64, 64, 3), np.uint8)
        prev = np.zeros((len(bt), T, 5), np.float32)
        first = np.zeros((len(bt), T), bool)
        first[:, 0] = True
        for i, e in enumerate(bt):
            s0, n = int(starts[e]), lens[i]
            img[i, :n] = g["rgb"][s0:s0 + n]
            prev[i, 1:n] = g["action"][s0:s0 + n - 1]
        post = model.observe({"image": torch.from_numpy(img).to(dev), "prev_action": torch.from_numpy(prev).to(dev),
                              "is_first": torch.from_numpy(first).to(dev)})
        f = feat(post).half().cpu()
        for i, e in enumerate(bt):
            out[e] = f[i, :lens[i]]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", default="dcv3red_s150k")
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    from eval_shellgame import load_model
    from drawercube.slot_reader import SlotReader, features
    from world_model.encoders.sd3_vae import decode_latents, load_vae
    dev = torch.device(a.device)
    model, state, _ = load_model(str(ROOT / a.checkpoint), a.device, action_dim=5)
    g = zarr.open_group(ROOT / STORE, mode="r")
    c = zarr.open_group(ROOT / CACHE, mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    rng = np.random.default_rng(0)
    tr_eps = sorted(rng.choice(4400, a.episodes, replace=False).tolist())
    print(f"posteriors for {len(tr_eps)} training episodes", flush=True)
    P = posteriors(model, g, tr_eps, dev)
    X, Y = [], []
    for e in tr_eps:
        idx = np.arange(0, len(P[e]), a.stride)
        X.append(P[e][idx])
        Y.append(torch.from_numpy(c["latents"][int(starts[e]):int(ends[e])][idx].astype(np.float16)))
    X, Y = torch.cat(X), torch.cat(Y)
    print(f"{len(X):,} frames", flush=True)
    va_eps = list(range(4400, 4500))
    PV = posteriors(model, g, va_eps, dev)
    XV = torch.cat([PV[e][::4] for e in va_eps]).to(dev).float()
    YV = torch.cat([torch.from_numpy(c["latents"][int(starts[e]):int(ends[e])][::4].astype(np.float32))
                    for e in va_eps]).to(dev)
    mean_lat = Y.float().mean(0, keepdim=True).to(dev)
    base = ((YV - mean_lat) ** 2).mean().item()
    dec = Dec().to(dev)
    opt = torch.optim.AdamW(dec.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    Xd, Yd = X.to(dev), Y.to(dev)
    for s in range(1, a.steps + 1):
        b = torch.randint(0, len(Xd), (a.batch,), device=dev)
        loss = ((dec(Xd[b].float()) - Yd[b].float()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 2000 == 0 or s == a.steps:
            with torch.no_grad():
                v = np.mean([((dec(XV[i:i + 4096]) - YV[i:i + 4096]) ** 2).mean().item() for i in range(0, len(XV), 4096)])
            print(f"step {s}: train {loss.item():.4f}  held-out {v:.4f}  (mean-latent baseline {base:.4f})", flush=True)
    # ceiling on the held-out monitor episodes: decoded posterior at first_open, read by the slot reader
    L = [json.loads(line) for line in open(ROOT / STORE / "episodes.jsonl")]
    vae = load_vae(c.attrs["vae"], a.device, c.attrs.get("vae_revision"))
    reader = SlotReader.load(ROOT / "figures/drawercube_slot_reader/reader_v3red.json")
    fo = [L[e]["marks"]["first_open"] for e in va_eps]
    with torch.no_grad():
        z = dec(torch.stack([PV[e][f] for e, f in zip(va_eps, fo)]).to(dev).float())
    r_dec = reader.read(features(decode_latents(vae, z)))
    truth = np.stack([g["content"][int(starts[e]) + f, 0] + 1 for e, f in zip(va_eps, fo)])
    real = decode_latents(vae, torch.from_numpy(np.stack([c["latents"][int(starts[e]) + f] for e, f in zip(va_eps, fo)])
                                                .astype(np.float32)).to(dev))
    r_real = reader.read(features(real))
    m = dict(name=a.name, checkpoint=a.checkpoint, step=state.get("step"), frames=len(X), episodes=len(tr_eps),
             heldout_mse=float(v), mean_baseline_mse=base,
             ceiling_decoded_posterior=float((r_dec == truth).all(1).mean()),
             ceiling_sd3_real=float((r_real == truth).all(1).mean()))
    out = ROOT / "outputs/dreamer_sd3dec" / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": dec.state_dict(), "meta": m}, out / "decoder.pt")
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
