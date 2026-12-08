"""Fit the drawercube v3 slot reader with an UNREADABLE class and draw contact sheets to check it by eye.

    pixi run python scripts/drawercube_slot_reader.py --device cuda:1

For v3 (4 colours) and v3red (all red):
1. Real `first_open` frames (drawer open, arm lifted), SD3-VAE encoded+decoded (what an imagined frame looks like at
   best). Class means fitted on training episodes 0-999; thresholds from the same episodes' correct reads:
   min_margin = 2nd percentile of their margins, max_dist = 99.9th percentile of their nearest distances
   (src/drawercube/slot_reader.py). Scored on held-out 4500-4999. Reader saved as <out>/reader_<tag>.json.
2. Imagined `first_open` frames: the run's model, context = 8 real frames ending the frame before the drawer starts to
   move, real actions up to first_open, --samples noise draws for --episodes random held-out episodes with >= 1 cube
   in the drawer.
Sheets (each tile: full frame | drawer close-up x8 with each slot's 3x3 patch outlined in the colour it was read as,
white = UNREADABLE; text: truth / read per slot 0-3, margin of each unreadable slot):
  real_<tag>_unreadable.png      held-out real frames with >= 1 unreadable slot
  real_<tag>_confident_wrong.png held-out real frames with a readable slot read wrong
  imagined_<tag>.png             all imagined frames
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drawercube.slot_reader import PIXELS, UNREADABLE, SlotReader, features  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402

DATA = {"v3": ("data/drawercube_v3_train.zarr", "logdir/sd3fm/dcv3_sd3fm_h8f16_s0"),
        "v3red": ("data/drawercube_v3red_train.zarr", "logdir/sd3fm/dcv3red_sd3fm_h8f16_s0")}
COL = {0: (150, 150, 150), 1: (241, 49, 75), 2: (250, 214, 30), 3: (170, 80, 220), 4: (40, 220, 60), 5: (255, 255, 255)}
SHORT = {0: "E", 1: "R", 2: "Y", 3: "P", 4: "G", 5: "?"}
R0, R1, C0, C1, Z = 20, 44, 26, 54, 8          # drawer close-up crop and zoom


def tile(frame, read, truth, margin, title):
    full = Image.fromarray(frame).resize((192, 192), Image.NEAREST)
    crop = Image.fromarray(frame[R0:R1, C0:C1]).resize(((C1 - C0) * Z, (R1 - R0) * Z), Image.NEAREST)
    d = ImageDraw.Draw(crop)
    for s, (r, c) in enumerate(PIXELS):
        x, y = (c - 1 - C0) * Z, (r - 1 - R0) * Z
        d.rectangle([x, y, x + 3 * Z - 1, y + 3 * Z - 1], outline=COL[int(read[s])], width=3 if read[s] == UNREADABLE else 2)
        d.text((x + 2, y + 2), str(s), fill=(255, 255, 255))
    t = Image.new("RGB", (192 + crop.width, 192 + 44), (20, 20, 20))
    t.paste(full, (0, 44)); t.paste(crop, (192, 44))
    d = ImageDraw.Draw(t)
    d.text((4, 2), title, fill=(255, 255, 255))
    d.text((4, 15), "truth " + (" ".join(SHORT[int(v)] for v in truth) if truth is not None else "-"), fill=(200, 200, 200))
    x = 4
    d.text((x, 28), "read ", fill=(200, 200, 200)); x += 30
    for s in range(4):
        d.text((x, 28), SHORT[int(read[s])], fill=COL[int(read[s])]); x += 12
    flagged = [f"s{s} m{margin[s]:.0f}" for s in range(4) if read[s] == UNREADABLE]
    d.text((x + 8, 28), "  ".join(flagged), fill=(255, 255, 255))
    return t


def sheet(tiles, path, header, cols=4):
    if not tiles:
        return
    w, h = tiles[0].size
    rows = -(-len(tiles) // cols)
    im = Image.new("RGB", (w * cols, h * rows + 20), (0, 0, 0))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % cols) * w, 20 + (i // cols) * h))
    ImageDraw.Draw(im).text((4, 4), header, fill=(255, 255, 255))
    im.save(path)
    print(f"  wrote {path} ({len(tiles)} tiles)")


def pull_onset(slide, marks):
    """Last frame before the drawer leaves its closed position (episode-local)."""
    d = slide[marks["hidden_end"]:marks["first_open"] + 1]
    return marks["hidden_end"] + int(np.argmax(d < d[0] - 0.002)) - 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--margin-pct", type=float, default=2.0)
    p.add_argument("--dist-pct", type=float, default=99.9)
    p.add_argument("--out", default="figures/drawercube_slot_reader")
    a = p.parse_args()
    out, dev = ROOT / a.out, torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    for tag, (store, run) in DATA.items():
        g = zarr.open_group(ROOT / store, mode="r")
        ck = torch.load(ROOT / run / "final_ema.pt", map_location=dev, weights_only=False)
        cfg = ck["config"]
        cache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
        vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
        ends = g["episode_ends"][:]
        starts = np.r_[0, ends[:-1]]
        L = [json.loads(line) for line in open(ROOT / store / "episodes.jsonl")]
        dec = lambda lat: np.concatenate([decode_latents(vae, torch.from_numpy(lat[k:k + 100].astype(np.float32)).to(dev))
                                          for k in range(0, len(lat), 100)])

        # 1. real first_open frames through the VAE
        fit_eps, test_eps = np.arange(0, 1000), np.arange(4500, 5000)
        def real(eps):
            t = [int(starts[i]) + L[i]["marks"]["first_open"] for i in eps]
            return dec(np.stack([cache["latents"][j] for j in t])), np.stack([g["content"][j, 0] for j in t]) + 1
        Ff, Yf = real(fit_eps)
        Ft, Yt = real(test_eps)
        Xf, Xt = features(Ff), features(Ft)
        reader = SlotReader.fit(Xf, Yf)
        lab, dist, mar = reader.scores(Xf)
        ok = lab == Yf
        reader.min_margin = float(np.percentile(mar[ok], a.margin_pct))
        reader.max_dist = float(np.percentile(dist[ok], a.dist_pct))
        reader.save(out / f"reader_{tag}.json")
        nearest, dist_t, mar_t = reader.scores(Xt)
        rd = reader.read(Xt)
        kept = rd != UNREADABLE
        print(f"[{tag}] min_margin {reader.min_margin:.1f}, max_dist {reader.max_dist:.1f} levels | held-out 500 eps x 4 slots: "
              f"unreadable {(~kept).mean():.3f} of slots ({(~kept).sum()}; {(rd == UNREADABLE).any(1).sum()} episodes), "
              f"by margin {(mar_t < reader.min_margin).sum()}, by distance {(dist_t > reader.max_dist).sum()}; "
              f"readable slots right {(rd[kept] == Yt[kept]).mean():.4f} ({(rd[kept] != Yt[kept]).sum()} wrong); "
              f"wrong nearest-mean reads caught {((~kept) & (nearest != Yt)).sum()}/{(nearest != Yt).sum()}; "
              f"fully readable drawers {kept.all(1).sum()}, all right {(rd == Yt)[kept.all(1)].all(1).mean():.4f}")
        un = np.where(~kept.all(1))[0]
        un = un[np.argsort(mar_t[un].min(1))]
        sheet([tile(Ft[i], rd[i], Yt[i], mar_t[i], f"ep {test_eps[i]} (held out, real, VAE)") for i in un],
              out / f"real_{tag}_unreadable.png",
              f"{tag}: held-out real first_open frames (VAE) with >= 1 UNREADABLE slot (white box), lowest margin first; "
              f"min_margin {reader.min_margin:.1f}, max_dist {reader.max_dist:.1f}; E empty R red Y yellow P purple G green ? unreadable")
        wr = np.where(((rd != Yt) & kept).any(1))[0]
        sheet([tile(Ft[i], rd[i], Yt[i], mar_t[i], f"ep {test_eps[i]} (held out, real, VAE)") for i in wr],
              out / f"real_{tag}_confident_wrong.png", f"{tag}: held-out real first_open frames with a READABLE slot read WRONG")

        # 2. imagined first_open frames from the pull onset
        model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
        model.load_state_dict(ck["ema"])
        K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
        mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
        rng = np.random.default_rng(0)
        eps = rng.choice([i for i in test_eps if L[i]["m"][0] >= 1], a.episodes, replace=False)
        tiles, all_reads = [], []
        gen = torch.Generator(dev).manual_seed(0)
        for ep in eps:
            s0, mk = int(starts[ep]), L[ep]["marks"]
            h, fo = pull_onset(g["drawer_slide"][s0:int(ends[ep]), 0], mk), mk["first_open"]
            act = (g["action"][s0:s0 + fo].astype(np.float32) - mean) / std
            z = torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32)).to(dev)
            S = a.samples
            with torch.no_grad():
                pred, _ = rollout(model, z[None, :, None].repeat(S, 1, 1, 1, 1, 1), torch.zeros(S, K, 1, device=dev),
                                  torch.from_numpy(act[h:fo]).to(dev)[None].repeat(S, 1, 1), cfg["flow"]["prediction_type"],
                                  cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                                  schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep", generator=gen,
                                  n_history=K, history_actions=torch.from_numpy(act[h - K + 1:h]).to(dev)[None].repeat(S, 1, 1))
            fr = dec(pred[:, -1, 0].float().cpu().numpy())
            X = features(fr)
            rdi, (_, _, mi) = reader.read(X), reader.scores(X)
            truth = g["content"][s0 + fo, 0] + 1
            all_reads.append(rdi)
            tiles += [tile(fr[s], rdi[s], truth, mi[s], f"ep {ep} imagined, draw {s + 1} (ctx ends t={h})") for s in range(S)]
        R = np.concatenate(all_reads)
        print(f"[{tag}] imagined: {len(R)} frames, unreadable {(R == UNREADABLE).mean():.3f} of slots, "
              f"{(R == UNREADABLE).any(1).sum()} frames with >= 1; read classes {dict(zip(*np.unique(R, return_counts=True)))}")
        sheet(tiles, out / f"imagined_{tag}.png",
              f"{tag} model {Path(run).name}: imagined first_open frames ({a.episodes} held-out eps x {a.samples} draws); "
              f"'truth' = the real episode's contents (the model cannot know them)")


if __name__ == "__main__":
    main()
