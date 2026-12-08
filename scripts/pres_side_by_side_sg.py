"""Talk video, shell game: ground truth vs one imagined sample, side by side, whole episode, for one SD3-FM model.

    pixi run python scripts/pres_side_by_side_sg.py [--run sg3_sd3fm_full_s0] [--gallery v2_n0-4_k16] --ep 3 --cup 1 --sample 0

Reads the gallery dump of logdir/sd3fm/<run>/eval_shellgame/<gallery>_gallery (frames[i, cup, sample, 12 branch
frames]; per_question.csv sample0 = the reader's answer on sample 0) and eval store data/shellgame_eval_v2.zarr (real
context, 64 px cache; real branch = the store's lift of that cup, BOX-resized 224 -> 64 like the model's frames).
Left = real frames; right = the same real frames while the model watches (grey outline), then its imagined lift of
--cup (outline in the model's plot colour, exp_models.MODELS). Both upscaled 64 -> 384 px the same way. Timeline:
reveal (light), swaps (grey), imagined lift (model colour). Output figures/qualitative_checks/pres/<run>_sg_ep<e>_cup<c>_s<s>.mp4
"""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import zarr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pres_side_by_side import BG, CELL, FOOT, GREEN, GREY, HEAD, INK, MUTED, PAD, RED, font, up  # noqa: E402

NAMES = ["left", "middle", "right"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sg3_sd3fm_full_s0")
    ap.add_argument("--name", default="History of observations")
    ap.add_argument("--gallery", default="v2_n0-4_k16")
    ap.add_argument("--ep", type=int, default=3)
    ap.add_argument("--cup", type=int, default=None, help="cup lifted (default: the one holding the ball)")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--peak", type=int, default=6, help="branch frame where the cup is highest: the clip ends and holds there")
    ap.add_argument("--slow", type=int, default=5, help="each frame shown this many times (20 fps output)")
    args = ap.parse_args()
    from exp_models import MODELS
    hexc = next((m["colour"] for m in MODELS.values() if m.get("sg") and m["sg"][0] == args.run), "#0048a6")
    HL = tuple(int(hexc.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))

    gd = ROOT / "logdir/sd3fm" / args.run / "eval_shellgame" / f"{args.gallery}_gallery"
    dump = np.load(gd / "frames.npz")
    i = int(np.where(dump["episodes"] == args.ep)[0][0])
    g = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
    rgb64 = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_64px.zarr", mode="r")["rgb"]
    e = args.ep
    s0 = int(np.r_[0, g["episode_ends"][:-1]][e])
    L, n = int(g["context_len"][e]), int(g["n_swaps"][e])
    ball = int(np.argmax(g["branches/ball_here"][e]))
    cup = ball if args.cup is None else args.cup
    phase = g["phase"][s0:s0 + L]
    real = list(rgb64[s0:s0 + L])
    real += [np.asarray(Image.fromarray(f).resize((64, 64), Image.BOX)) for f in g["branches/rgb"][e][cup]]
    imag = dump["frames"][i, cup, args.sample]                           # 12 imagined branch frames
    q = pd.read_csv(gd / "per_question.csv")
    r = q[(q.ep == e) & (q.slot == cup)].iloc[0]
    if args.sample != 0:
        raise SystemExit("per_question.csv only stores the reader's answer for sample 0")
    sees_ball, has_ball = bool(r.sample0), bool(r.ball_here)
    T = L + imag.shape[0]                                                # timeline length (whole branch)
    END = L + args.peak                                                  # last frame shown, held

    W, H = 2 * CELL + 3 * PAD, HEAD + CELL + FOOT
    W, H = W + W % 2, H + H % 2
    fH, fS, fT = font(34), font(24), font(22, italic=True)
    xL, xR, y0 = PAD, 2 * PAD + CELL, HEAD
    rev = np.where(phase == 1)[0]
    swp = np.where(phase == 3)[0]

    def frame(t, final=False):
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((xL + CELL / 2, HEAD / 2), "Ground truth", font=fH, fill=INK, anchor="mm")
        dr.text((xR + CELL / 2, HEAD / 2), args.name, font=fH, fill=INK, anchor="mm")
        im.paste(Image.fromarray(up(real[t])), (xL, y0))
        imagined = t >= L
        im.paste(Image.fromarray(up(imag[t - L] if imagined else real[t])), (xR, y0))
        col = HL if imagined else MUTED
        dr.rectangle([xR - 4, y0 - 4, xR + CELL + 3, y0 + CELL + 3], outline=col, width=4 if imagined else 2)
        if imagined:
            bx = dr.textbbox((xR + CELL - 14, y0 + 12), "imagined", font=fT, anchor="ra")
            dr.rounded_rectangle([bx[0] - 8, bx[1] - 5, bx[2] + 8, bx[3] + 6], radius=6, fill=HL)
            dr.text((xR + CELL - 14, y0 + 12), "imagined", font=fT, fill=(255, 255, 255), anchor="ra")
        else:
            dr.text((xR + CELL - 8, y0 + 8), "watching (real input)", font=fT, fill=(230, 230, 230), anchor="ra",
                    stroke_width=2, stroke_fill=(60, 60, 60))
        ty, x0, x1 = y0 + CELL + 34, xL, xR + CELL
        X = lambda s: x0 + (x1 - x0) * s / T
        dr.rounded_rectangle([x0, ty, x1, ty + 14], radius=7, fill=(235, 235, 235))
        if len(rev):
            dr.rectangle([X(rev[0]), ty, X(rev[-1] + 1), ty + 14], fill=(255, 210, 150))
            dr.text(((X(rev[0]) + X(rev[-1] + 1)) / 2, ty + 34), "ball shown", font=fT, fill=MUTED, anchor="mm")
        if len(swp):
            dr.rectangle([X(swp[0]), ty, X(swp[-1] + 1), ty + 14], fill=GREY)
            dr.text(((X(swp[0]) + X(swp[-1] + 1)) / 2, ty + 34), f"{n} swap" + ("s" if n != 1 else ""), font=fT,
                    fill=MUTED, anchor="mm")
        dr.rectangle([X(L), ty, x1, ty + 14], fill=HL)
        dr.text(((X(L) + x1) / 2, ty + 34), "imagined lift", font=fT, fill=HL, anchor="mm")
        dr.ellipse([X(t + 0.5) - 10, ty - 3, X(t + 0.5) + 10, ty + 17], fill=INK)
        if imagined:
            cap = f"lift the {NAMES[cup]} cup: the model imagines what is under it"
        else:
            cap = {0: "three cups", 1: f"the ball is shown under the {NAMES[int(g['ball_start'][e])]} cup",
                   2: "cups put down", 3: "the cups swap"}.get(int(phase[t]), "")
        dr.text((W / 2, H - 22), cap, font=fS, fill=INK, anchor="mm")
        if final:
            ok = sees_ball == has_ball
            msg = ("ball imagined" if sees_ball else "no ball imagined") if ok else (
                "missed the ball" if has_ball else "imagined a ball that is not there")
            c = GREEN if ok else RED
            bx = dr.textbbox((xR + CELL / 2, y0 + CELL - 34), msg, font=fS, anchor="mm")
            dr.rounded_rectangle([bx[0] - 14, bx[1] - 8, bx[2] + 14, bx[3] + 8], radius=10, fill=BG, outline=c, width=3)
            dr.text((xR + CELL / 2, y0 + CELL - 34), msg, font=fS, fill=c, anchor="mm")
        return np.asarray(im)

    out = ROOT / "figures/qualitative_checks/pres"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.run}_sg_ep{e}_cup{cup}_s{args.sample}.mp4"
    last = frame(END, final=True)
    with imageio.get_writer(path, fps=20, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                            ffmpeg_params=["-crf", "18"]) as w:
        for t in range(END + 1):
            for _ in range(args.slow):
                w.append_data(frame(t))
        for _ in range(60):
            w.append_data(last)
    Image.fromarray(last).save(path.with_name(path.stem + "_still.png"))
    print(path, f"{n} swaps, ball {int(g['ball_start'][e])}->{int(g['final_slot'][e])}, lifted {cup},"
                f" ball here {has_ball}, sample {args.sample} sees ball {sees_ball}, p_hat {r.p_hat:.2f}")


if __name__ == "__main__":
    main()
