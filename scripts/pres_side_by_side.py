"""Talk video: ground truth vs the world model's imagination, side by side, for one cube-drawer model.

    pixi run python scripts/pres_side_by_side.py [--run dcv3red_sd3fm_full_c32_s0] [--name "History of observations"]

Reads the frame dumps written by drawercube_recall_eval.py --save-video (imagined frames from t_open to first_open, 4
draws; draw --draw is shown) under figures/qualitative_checks/{,exp1/,h2/,h3/}cube-drawer/frames/recall_v3red_<run>_eps,
and the real 64 px frames of the v3red store. Left = real frames; right = what the model sees (the same real frames,
until the drawer starts to reopen) then what it imagines. Both upscaled 64 -> 384 px the same way.
Clip = the last --pre real frames of the shut period, then the imagined reopening, all --slow x slowed down.
Timeline under the panels (whole episode): drawer shut period (t_close .. t_open) in grey, imagined part in the
model's plot colour (exp_models.MODELS), as is the imagined panel's outline.
Output: figures/qualitative_checks/pres/<run>_<ep>.mp4 (+ _still.png of the last frame), yuv420p H.264 for slides.
"""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import zarr
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "figures/qualitative_checks"
FONT_DIR = Path("/usr/share/fonts/opentype/urw-base35")
BG, INK, MUTED, GREY, ORANGE, GREEN, RED = ((255, 255, 255), (20, 20, 20), (110, 110, 110), (200, 200, 200),
                                            (255, 149, 0), (40, 160, 80), (241, 49, 75))
UP, PAD, HEAD, FOOT = 6, 28, 70, 120
CELL = 64 * UP


def font(size, bold=False, italic=False):
    name = "P052-Bold.otf" if bold else "P052-Italic.otf" if italic else "P052-Roman.otf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def up(fr):
    return np.asarray(Image.fromarray(fr).resize((CELL, CELL), Image.LANCZOS))


def find_dump(run, ep):
    for sub in ("", "exp1/", "h2/", "h3/"):
        f = Q / f"{sub}cube-drawer/frames/recall_v3red_{run}_eps/{ep}.npz"
        if f.exists():
            return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dcv3red_sd3fm_full_c32_s0")
    ap.add_argument("--name", default="History of observations")
    ap.add_argument("--episodes", type=int, nargs="+", default=None, help="default: every episode with a dump")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--pre", type=int, default=30, help="real frames (drawer still shut) shown before the imagined part")
    ap.add_argument("--slow", type=int, default=3, help="the whole clip is shown this many times slower than real time")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    from exp_models import MODELS
    hexc = next((m["colour"] for m in MODELS.values() if m.get("dc") == args.run), "#0b44a8")
    HL = tuple(int(hexc.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))      # the model's colour in the plots

    eps = args.episodes or sorted({int(f.stem) for sub in ("", "exp1/", "h2/", "h3/")
                                   for f in (Q / f"{sub}cube-drawer/frames/recall_v3red_{args.run}_eps").glob("*.npz")})
    res = pd.read_csv(ROOT / f"figures/drawercube_recall/recall_v3red_{args.run}.csv", dtype={"truth": str}).set_index("ep")
    g = zarr.open_group(ROOT / "data/drawercube_v3red_train.zarr", mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    out = Q / "pres"
    out.mkdir(parents=True, exist_ok=True)
    W, H = 2 * CELL + 3 * PAD, HEAD + CELL + FOOT
    W, H = W + W % 2, H + H % 2
    fH, fS, fT = font(34), font(24), font(22, italic=True)

    for ep in eps:
        f = find_dump(args.run, ep)
        if f is None:
            print("no dump for", ep, file=sys.stderr)
            continue
        d = np.load(f)
        ctx, fo, tc, to = (int(d[k]) for k in ("ctx_end", "first_open", "t_close", "t_open"))
        real = g["rgb"][int(starts[ep]):int(starts[ep]) + fo + 1]
        imag = d["imagined"][args.draw]                                     # frames ctx+1 .. fo
        row = res.loc[ep]
        read = row.imagined.split()[args.draw].zfill(4)
        right = read == str(row.truth).zfill(4)
        xL, xR, y0 = PAD, 2 * PAD + CELL, HEAD

        def frame(t, final=False):
            im = Image.new("RGB", (W, H), BG)
            dr = ImageDraw.Draw(im)
            dr.text((xL + CELL / 2, HEAD / 2), "Ground truth", font=fH, fill=INK, anchor="mm")
            dr.text((xR + CELL / 2, HEAD / 2), args.name, font=fH, fill=INK, anchor="mm")
            im.paste(Image.fromarray(up(real[t])), (xL, y0))
            imagined = t > ctx
            im.paste(Image.fromarray(up(imag[t - ctx - 1] if imagined else real[t])), (xR, y0))
            tag, col = ("imagined", HL) if imagined else ("watching (real input)", MUTED)
            dr.rectangle([xR - 4, y0 - 4, xR + CELL + 3, y0 + CELL + 3], outline=col, width=4 if imagined else 2)
            # timeline
            ty, x0, x1 = y0 + CELL + 34, xL, xR + CELL
            X = lambda s: x0 + (x1 - x0) * s / fo
            dr.rounded_rectangle([x0, ty, x1, ty + 14], radius=7, fill=(235, 235, 235))
            dr.rectangle([X(tc), ty, X(to), ty + 14], fill=GREY)
            dr.rectangle([X(ctx + 1), ty, x1, ty + 14], fill=HL)
            dr.ellipse([X(t) - 10, ty - 3, X(t) + 10, ty + 17], fill=INK)
            dr.text(((X(tc) + X(to)) / 2, ty + 34), f"drawer shut: {(to - tc) / 20:.0f} s", font=fT, fill=MUTED, anchor="mm")
            dr.text((X(ctx + 1) + 6, ty + 34), "imagined", font=fT, fill=HL, anchor="lm")
            if t < tc:
                phase = "cubes go into the drawer"
            elif t <= ctx:
                phase = "drawer shut, contents hidden"
            else:
                phase = "drawer reopens: the model imagines what is inside"
            dr.text((x0, ty + 34), f"{t / 20:4.1f} s", font=fT, fill=MUTED, anchor="lm")
            dr.text((W / 2, H - 22), phase, font=fS, fill=INK, anchor="mm")
            if imagined:                                                   # white on a model-colour chip
                bx = dr.textbbox((xR + CELL - 14, y0 + 12), tag, font=fT, anchor="ra")
                dr.rounded_rectangle([bx[0] - 8, bx[1] - 5, bx[2] + 8, bx[3] + 6], radius=6, fill=HL)
                dr.text((xR + CELL - 14, y0 + 12), tag, font=fT, fill=(255, 255, 255), anchor="ra")
            else:
                dr.text((xR + CELL - 8, y0 + 8), tag, font=fT, fill=(230, 230, 230), anchor="ra",
                        stroke_width=2, stroke_fill=(60, 60, 60))
            if final:
                ok, c = ("contents match", GREEN) if right else ("contents wrong", RED)
                bx = dr.textbbox((xR + CELL / 2, y0 + CELL - 34), ok, font=fS, anchor="mm")
                dr.rounded_rectangle([bx[0] - 14, bx[1] - 8, bx[2] + 14, bx[3] + 8], radius=10, fill=BG, outline=c,
                                     width=3)
                dr.text((xR + CELL / 2, y0 + CELL - 34), ok, font=fS, fill=c, anchor="mm")
            return np.asarray(im)

        ts = [t for t in range(max(tc, ctx + 1 - args.pre), fo + 1) for _ in range(args.slow)]
        path = out / f"{args.run}_{ep}.mp4"
        last = frame(fo, final=True)
        with imageio.get_writer(path, fps=20, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                                ffmpeg_params=["-crf", "18"]) as w:
            for t in ts:
                w.append_data(frame(t))
            for _ in range(50):
                w.append_data(last)
        Image.fromarray(last).save(path.with_name(path.stem + "_still.png"))
        print(path, "right" if right else "wrong", read, row.truth)


if __name__ == "__main__":
    main()
