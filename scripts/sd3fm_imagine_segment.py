"""Videos of the SD3-latent flow world model imagining any segment of a drawercube episode, several noise draws.

    pixi run python scripts/sd3fm_imagine_segment.py --run logdir/sd3fm/dcv3_sd3fm_h8f16_s0 \
        --store data/drawercube_v3_train.zarr --episode 4504 --context-end 100 --frames 80 --samples 3 --name loading

The model gets the n_history real latents ending at --context-end (episode-local frame) and imagines the next --frames
frames with the real recorded actions, --samples times with different noise. Panels: REAL | sample 1 | sample 2 | ...
(grid of --cols columns). The context frames are shown first (all panels real, green label), then the imagined part.
Also writes <name>_last.png: every panel at the last imagined frame.
"""
import argparse
import json
import sys
from pathlib import Path

import imageio
import numpy as np
import torch
import zarr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402

SCALE = 4


def panel(frame, title, sub, colour):
    img = Image.fromarray(frame).resize((64 * SCALE, 64 * SCALE), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + 30), (20, 20, 20))
    canvas.paste(img, (0, 30))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), title, fill=(255, 255, 255))
    d.text((4, 15), sub, fill=colour)
    return canvas


def grid(panels, cols, header):
    rows = -(-len(panels) // cols)
    w, h = panels[0].size
    sheet = Image.new("RGB", (w * cols, h * rows + 18), (0, 0, 0))
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % cols) * w, 18 + (i // cols) * h))
    ImageDraw.Draw(sheet).text((4, 3), header, fill=(255, 255, 255))
    return sheet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="logdir/sd3fm/dcv3_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--context-end", type=int, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--cols", type=int, default=0)
    p.add_argument("--name", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination")
    args = p.parse_args()

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(Path(args.run) / "final_ema.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    model.load_state_dict(ck["ema"])
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    norm = cfg["data"]["action_norm"]
    mean, std = np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)
    cache = zarr.open_group(cfg["data"]["cache"], mode="r")
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    g = zarr.open_group(args.store, mode="r")
    ends = g["episode_ends"][:]
    s0 = 0 if args.episode == 0 else int(ends[args.episode - 1])
    n_ep = int(ends[args.episode]) - s0
    h, S = args.context_end, args.samples
    stop = min(h + args.frames, n_ep - 1)
    nf = stop - h
    if args.episode < cfg["data"]["val_episodes"][0]:
        print(f"warning: episode {args.episode} was used for training")
    rgb = g["rgb"][s0:s0 + stop + 1]
    act = (g["action"][s0:s0 + stop].astype(np.float32) - mean) / std
    z = torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32)).to(dev)
    gen = torch.Generator(dev).manual_seed(args.seed)
    with torch.no_grad():
        pred, _ = rollout(model, z[None, :, None].repeat(S, 1, 1, 1, 1, 1), torch.zeros(S, K, 1, device=dev),
                          torch.from_numpy(act[h:h + nf]).to(dev)[None].repeat(S, 1, 1),
                          cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                          schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep", generator=gen,
                          n_history=K, history_actions=torch.from_numpy(act[h - K + 1:h]).to(dev)[None].repeat(S, 1, 1))
    with torch.no_grad():                                                   # decode in chunks (shared GPU)
        imagined = [np.concatenate([decode_latents(vae, pred[s, i:i + 64, 0]) for i in range(0, nf, 64)])
                    for s in range(S)]
    cols = args.cols or S + 1
    split = "held out" if args.episode >= cfg["data"]["val_episodes"][0] else "TRAINING episode"
    header = f"ep {args.episode} ({split}): {args.note}  |  context = 8 real frames ending at t={h}, then imagined with real actions"
    frames = []
    for t in range(h - K + 1, stop + 1):
        if t <= h:
            panels = [panel(rgb[t], "REAL" if i == 0 else f"sample {i}", f"context {t - h + K}/{K}", (120, 220, 120))
                      for i in range(S + 1)]
        else:
            panels = [panel(rgb[t], "REAL", f"t={t}", (200, 200, 200))]
            panels += [panel(imagined[s][t - h - 1], f"sample {s + 1}", f"IMAGINED +{t - h}", (255, 170, 60))
                       for s in range(S)]
        frames.append(np.asarray(grid(panels, cols, header)))
    imageio.mimwrite(out / f"{args.name}.mp4", frames, fps=20, macro_block_size=1, quality=8)
    Image.fromarray(frames[-1]).save(out / f"{args.name}_last.png")
    print(f"{args.name}: ep {args.episode}, context ..{h}, imagined {nf} frames x {S} -> {out / args.name}.mp4", flush=True)


if __name__ == "__main__":
    main()
