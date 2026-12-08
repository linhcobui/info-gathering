"""Fit the OGBar v4 tilt reader (src/ogbar/tilt.py): 64 px SD3-VAE-decoded frame -> image tilt of the bar (degrees).

    pixi run python scripts/ogbar_tilt_reader.py --device cuda:1

Frames: every --stride-th frame from the start of each probe's lift to the end of its hold (the frames the recall eval
reads), training episodes --fit-first..--fit-last; decoded from the SD3 cache, so real frames look like imagined ones
will (same VAE decoder). Target: ogbar.tilt.image_tilt of the privileged bar pose. Held-out check on episodes
4500-4999 at the last 10 hold frames of every probe (the frames the eval averages). Writes
<out>/tilt_reader.pt and <out>/tilt_reader.json (held-out errors), plus a contact sheet of the worst held-out reads.
"""
import os as _os
OGV = _os.environ.get("OGBAR_VER", "v4")   # OGBar store version: v4, or v5 = two-tone bar (2026-12-02)
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import TiltReader, angle_diff, image_tilt, probe_events, save_json  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, load_vae  # noqa: E402

STORE, CACHE = f"data/ogbar_{OGV}_train.zarr", f"data/cache/ogbar_{OGV}_train_sd3_64px.zarr"


def frames_for(g, eps, starts, stride, last_n=None):
    SN, GN = list(g.attrs["probe_stages"]), list(g.attrs["play_segments"])
    idx = []
    for e in eps:
        for p in probe_events(g, e, starts, SN, GN):
            if last_n:
                ts = range(max(p["hold_start"], p["hold_end"] - last_n + 1), p["hold_end"] + 1)
            else:
                ts = range(p["lift_start"], p["hold_end"] + 1, stride)
            idx += [int(starts[e]) + t for t in ts]
    return np.array(sorted(set(idx)))


def decode(vae, lat, idx, dev, bs=64):
    out = []
    for i in range(0, len(idx), bs):
        z = torch.from_numpy(lat.get_orthogonal_selection((idx[i:i + bs],)).astype(np.float32)).to(dev)
        out.append(decode_latents(vae, z))
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--fit-first", type=int, default=0)
    p.add_argument("--fit-last", type=int, default=1999)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--out", default="figures/ogbar_tilt_reader")
    a = p.parse_args()
    dev, out = torch.device(a.device), ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(ROOT / STORE, mode="r")
    cache = zarr.open_group(ROOT / CACHE, mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    tr = frames_for(g, range(a.fit_first, a.fit_last + 1), starts, a.stride)
    te = frames_for(g, range(4500, 5000), starts, 1, last_n=10)
    print(f"fit frames {len(tr)}, held-out frames {len(te)}", flush=True)
    tgt = lambda idx: image_tilt(g["bar_pos"].get_orthogonal_selection((idx,)),
                                 g["bar_quat"].get_orthogonal_selection((idx,))).astype(np.float32)
    Xtr, Ytr = decode(vae, cache["latents"], tr, dev), tgt(tr)
    Xte, Yte = decode(vae, cache["latents"], te, dev), tgt(te)
    print("decoded", flush=True)

    torch.manual_seed(0)
    model = TiltReader().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    n, bs = len(Xtr), 256
    steps = a.epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    Xg, Yg = torch.from_numpy(Xtr), torch.from_numpy(Ytr)            # on the CPU: the 3060 Ti is shared
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n))
        tot = 0.0
        for i in range(n // bs):
            b = perm[i * bs:(i + 1) * bs]
            x, y = Xg[b].to(dev, non_blocking=True), Yg[b].to(dev)
            if rng.random() < 0.5:                                   # brightness jitter (imagined frames drift)
                x = (x.float() * float(rng.uniform(0.9, 1.1))).clamp(0, 255).to(torch.uint8)
            r = torch.deg2rad(2 * y)
            loss = torch.nn.functional.mse_loss(model.vec(x), torch.stack([torch.cos(r), torch.sin(r)], 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        pr = model.read(Xte, dev, batch=256)
        err = np.abs(angle_diff(pr, Yte))
        big = (np.abs(Yte) > 5) & (np.abs(Yte) < 85)                   # sign is defined away from level and vertical
        print(f"epoch {ep + 1}: train loss {tot / (n // bs):.4f}  held-out MAE {err.mean():.2f} deg, median "
              f"{np.median(err):.2f}, sign right (|tilt| > 5) {np.mean(np.sign(pr[big]) == np.sign(Yte[big])):.3f}",
              flush=True)
    res = dict(n_fit=int(n), n_heldout=int(len(te)), mae_deg=float(err.mean()), median_abs_err_deg=float(np.median(err)),
               p90_abs_err_deg=float(np.percentile(err, 90)),
               sign_right_5_to_85=float(np.mean(np.sign(pr[big]) == np.sign(Yte[big]))),
               level_vs_tilted_right=float(np.mean((np.abs(pr) < 5) == (np.abs(Yte) < 5))),
               frac_near_vertical=float(np.mean(np.abs(Yte) >= 85)))
    model.save(out / "tilt_reader.pt", meta=res)
    save_json(out / "tilt_reader.json", res)
    print(res)
    worst = np.argsort(-err)[:24]
    tiles = []
    for i in worst:
        im = Image.fromarray(Xte[i]).resize((192, 192), Image.NEAREST)
        ImageDraw.Draw(im).text((3, 3), f"true {Yte[i]:+.0f} read {pr[i]:+.0f}", fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    sheet = np.concatenate([np.concatenate(tiles[r * 6:(r + 1) * 6], 1) for r in range(4)], 0)
    Image.fromarray(sheet).save(out / "worst_heldout.png")


if __name__ == "__main__":
    main()
