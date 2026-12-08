"""Videos of the SD3-latent flow-matching world model imagining a drawer being reopened (drawercube, held-out episodes).

    pixi run python scripts/sd3fm_drawer_open_videos.py --run logdir/sd3fm/dc_sd3fm_h8f16_s0 \
        --episodes 4500 4502 4503 4505 4507 4512 --samples 3

For each episode the whole real episode plays from the start, so the viewer sees which cubes went into which drawer.
The model is given only the last n_history real latents up to `hidden_end` (both drawers closed), then imagines
every frame from there to `first_open` + --tail with the real recorded actions (approach, grasp, pull, release),
--samples times with different noise. Panels: real | the same model imagining with noise draw 1 | 2 | ...
Before the context the model panels show the real frame dimmed ("not given to the model"); the context frames are
shown at full brightness ("given"). Frames before the context play at --skip x speed (every --skip-th frame),
the context and the imagined part at 1x.

Also writes <episode>_still.png: real at `loaded` (cubes in drawers) | real at first_open | each imagined sample at
first_open.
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
GREY = (150, 150, 150)


def label(img, lines, colour=(255, 255, 255)):
    """Write text lines on a dark strip above an upscaled frame."""
    h = 14 * len(lines) + 4
    canvas = Image.new("RGB", (img.width, img.height + h), (20, 20, 20))
    canvas.paste(img, (0, h))
    d = ImageDraw.Draw(canvas)
    for i, (text, c) in enumerate(lines):
        d.text((4, 2 + 14 * i), text, fill=c or colour)
    return canvas


def tile(panels, cols, header):
    """Panels on a grid of `cols` columns (0: one row) under a one-line header."""
    cols = cols or len(panels)
    rows = -(-len(panels) // cols)
    w, h = panels[0].width, panels[0].height
    sheet = Image.new("RGB", (w * cols, h * rows + 16), (0, 0, 0))
    for i, pnl in enumerate(panels):
        sheet.paste(pnl, ((i % cols) * w, 16 + (i // cols) * h))
    ImageDraw.Draw(sheet).text((4, 2), header, fill=(255, 255, 255))
    return sheet


def up(frame):
    return Image.fromarray(frame).resize((64 * SCALE, 64 * SCALE), Image.NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="logdir/sd3fm/dc_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_train.zarr")
    p.add_argument("--episodes", type=int, nargs="+", default=[4500, 4502, 4503, 4505, 4507, 4512])
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--tail", type=int, default=20, help="imagined frames after first_open")
    p.add_argument("--skip", type=int, default=3)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="figures/sd3fm_drawercube")
    p.add_argument("--cols", type=int, default=0, help="grid columns (0: one row)")
    p.add_argument("--mean", action="store_true", help="add a panel with the pixel mean of the samples")
    p.add_argument("--tag", default="", help="suffix for the output file names")
    p.add_argument("--context-end", type=int, default=None,
                   help="episode-local frame where the real context ends (default: hidden_end)")
    args = p.parse_args()

    run, dev, out = Path(args.run), torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run / "final_ema.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    model.load_state_dict(ck["ema"])
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    steps = cfg["arguments"]["denoising_steps"]
    pred_type = cfg["flow"]["prediction_type"]
    schedule = "staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep"
    norm = cfg["data"]["action_norm"]
    mean, std = np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)
    cache = zarr.open_group(cfg["data"]["cache"], mode="r")
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))

    g = zarr.open_group(args.store, mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    meta = [json.loads(l) for l in open(Path(args.store) / "episodes.jsonl")]
    val_lo = cfg["data"]["val_episodes"][0] if cfg["data"]["val_episodes"] else None
    gen = torch.Generator(dev).manual_seed(args.seed)
    S = args.samples

    for ep in args.episodes:
        if val_lo is None or ep < val_lo:
            print(f"warning: episode {ep} was a training episode of this run")
        m, info = meta[ep]["marks"], meta[ep]
        s0 = int(starts[ep])
        h, fo = int(m["hidden_end"]), int(m["first_open"])
        if args.context_end is not None:
            h = args.context_end
            if not h < fo:
                raise ValueError("--context-end must come before first_open")
        stop = min(fo + args.tail, int(ends[ep] - starts[ep]) - 1)
        n_future = stop - h
        rgb = g["rgb"][s0:s0 + stop + 1]
        act = (g["action"][s0:s0 + stop].astype(np.float32) - mean) / std     # action[t] -> frame t+1
        z = torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32)).to(dev)
        ctx = z[None, :, None].repeat(S, 1, 1, 1, 1, 1)                          # (S, K, 1, 16, 8, 8)
        q = torch.zeros(S, K, 1, device=dev)
        fut_a = torch.from_numpy(act[h:h + n_future]).to(dev)[None].repeat(S, 1, 1)
        hist_a = torch.from_numpy(act[h - K + 1:h]).to(dev)[None].repeat(S, 1, 1)
        with torch.no_grad():
            pred, _ = rollout(model, ctx, q, fut_a, pred_type, steps, prediction_horizon=H, schedule=schedule,
                              generator=gen, n_history=K, history_actions=hist_a)
        imagined = [decode_latents(vae, pred[s, :, 0]) for s in range(S)]        # S x (n_future, 64, 64, 3)

        what = (f"ep {ep}: {info['n']} cubes {', '.join(info['colors'])}; far drawer gets "
                f"{[info['colors'][c] for c in info['plan'].get('far', [])]}, near gets "
                f"{[info['colors'][c] for c in info['plan'].get('near', [])]}; first reopened: {info['after'][0]}")
        frames = []
        order = list(range(0, h - K + 1, args.skip)) + list(range(h - K + 1, stop + 1))
        for t in order:
            phase = ["start", "load", "close", "hidden", "after", "end"][int(g["phase"][s0 + t])]
            speed = f"{args.skip}x" if t <= h - K else "1x"
            real = label(up(rgb[t]), [(f"REAL  t={t}  {phase}  {speed}", None),
                                      ("(whole episode)", GREY)])
            panels = [real]
            for s in range(S):
                if t <= h - K:
                    f = (rgb[t] * 0.35).astype(np.uint8)
                    lines = [(f"SAME MODEL, sample {s + 1}", None), ("not given to the model", GREY)]
                elif t <= h:
                    f = rgb[t]
                    lines = [(f"SAME MODEL, sample {s + 1}", None), (f"context: real frame given ({t - h + K}/{K})", (120, 220, 120))]
                else:
                    f = imagined[s][t - h - 1]
                    lines = [(f"SAME MODEL, sample {s + 1}", None), (f"IMAGINED +{t - h}" + ("  (first_open)" if t == fo else ""),
                                                         (255, 170, 60))]
                panels.append(label(up(f), lines))
            if args.mean:
                if t <= h:
                    f, lines = (rgb[t] * (0.35 if t <= h - K else 1)).astype(np.uint8), [("MEAN of the samples", None), ("", GREY)]
                else:
                    f = np.mean([imagined[s][t - h - 1].astype(np.float32) for s in range(S)], 0).astype(np.uint8)
                    lines = [("MEAN of the samples", None), ("pixel average: blur = disagreement", (255, 170, 60))]
                panels.append(label(up(f), lines))
            frames.append(np.asarray(tile(panels, args.cols, what)))
        path = out / f"ep{ep}_drawer_open{args.tag}.mp4"
        imageio.mimwrite(path, frames, fps=args.fps, macro_block_size=1, quality=8)

        still = [label(up(rgb[int(m["loaded"])]), [("REAL at 'loaded'", None), ("cubes in drawers", GREY)]),
                 label(up(rgb[fo]), [("REAL at first_open", None), (info["after"][0], GREY)])]
        still += [label(up(imagined[s][fo - h - 1]), [(f"IMAGINED sample {s + 1}", None), ("at first_open", (255, 170, 60))])
                  for s in range(S)]
        if args.mean:
            still.append(label(up(np.mean([imagined[s][fo - h - 1].astype(np.float32) for s in range(S)], 0)
                                  .astype(np.uint8)), [("MEAN of the samples", None), ("at first_open", (255, 170, 60))]))
        tile(still, args.cols, what).save(out / f"ep{ep}_still{args.tag}.png")
        at = pred[:, fo - h - 1].float().flatten(1)
        pair = torch.cdist(at, at).square() / at.shape[1]
        print(f"ep {ep}: mean pairwise latent MSE between samples at first_open "
              f"{float(pair[~torch.eye(S, dtype=torch.bool, device=pair.device)].mean()):.4f}", flush=True)
        mse = [float((pred[s, fo - h - 1].float() - torch.from_numpy(
            cache["latents"][s0 + fo].astype(np.float32)).to(dev)[None]).square().mean()) for s in range(S)]
        print(f"ep {ep}: context frames {h - K + 1}..{h}, imagined {n_future} frames ({h + 1}..{stop}); "
              f"latent MSE at first_open per sample {[round(v, 4) for v in mse]} -> {path}", flush=True)


if __name__ == "__main__":
    main()
