"""Side-by-side videos of what each memory model imagines when the drawer is reopened (drawercube v3red recall eval).

    scripts/drawercube_recall_videos.sh          # dumps the imagined frames (recall eval --save-video), then run this
    pixi run python scripts/drawercube_recall_videos.py

Per episode: the real episode plays from frame 0 (3x speed until the context), so the viewer sees which cubes went in.
Every model gets the same 8 real frames ending at ctx_end = t_open - 1 (drawer shut, gripper on the handle) plus its
memory, then imagines ctx_end+1 .. first_open (drawer fully out) with the real recorded actions; 4 noise draws each.
Grid: top row = real; one row per model, one column per noise draw. Before the context the model cells show the real
frame dimmed (not given to the model); the 8 context frames are shown at full brightness (given). The last frame
(first_open) is held for 2 s with the slot reader's read of each draw (E empty, R red cube, ? unreadable), green when all
4 slots are right, red otherwise. Also writes <ep>_still.png = that last frame.
"""
import argparse
import json
import sys
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import zarr
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import MODEL_COLOURS  # noqa: E402

MODELS = [("P_txt", "dcv3red_sd3fm_ptxt_s0", "P_txt"),
          ("P_txt + 50k steps", "dcv3red_sd3fm_ptxt_cont50k_s0", "P_txt_cont"),
          ("P_txt+ft", "dcv3red_sd3fm_ptxt_fu_ft50k_s0", "P_txt+ft"),
          ("P_txt+ft, per-frame", "dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0", "P_txt+ft_frame")]
SCALE, PAD, LABEL_W, HEAD = 3, 6, 190, 34
CELL = 64 * SCALE
SLOT = {0: "E", 1: "R", 5: "?"}
GOOD, BAD, WHITE, GREY, BG = (60, 200, 90), (241, 49, 75), (240, 240, 240), (150, 150, 150), (18, 18, 18)
FONT_DIR = Path("/usr/share/fonts/opentype/urw-base35")


def font(size, bold=False):
    try:
        return ImageFont.truetype(str(FONT_DIR / ("P052-Bold.otf" if bold else "P052-Roman.otf")), size)
    except OSError:
        return ImageFont.load_default()


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def slots(code):
    return "".join(SLOT.get(int(c), c) for c in code)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", default="data/drawercube_v3red_train.zarr")
    p.add_argument("--frames", default="figures/drawercube_recall/frames")
    p.add_argument("--out", default="figures/drawercube_recall/videos")
    p.add_argument("--skip", type=int, default=3)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--hold", type=int, default=40, help="frames to hold the first_open frame with the reads")
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(ROOT / a.store, mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    stems = [f"recall_v3red_{run}_eps" for _, run, _ in MODELS]
    csv = [pd.read_csv(ROOT / "figures/drawercube_recall" / f"{s}.csv", dtype={"truth": str}).set_index("ep")
           for s in stems]
    f_big, f_small, f_bold = font(20), font(16), font(18, bold=True)
    eps = sorted(int(f.stem) for f in (ROOT / a.frames / stems[0]).glob("*.npz"))
    for e in eps:
        dumps = [np.load(ROOT / a.frames / s / f"{e}.npz") for s in stems]
        ctx, fo, K = int(dumps[0]["ctx_end"]), int(dumps[0]["first_open"]), int(dumps[0]["K"])
        assert all(int(d["ctx_end"]) == ctx for d in dumps)
        S = dumps[0]["imagined"].shape[0]
        real = g["rgb"][int(starts[e]):int(starts[e]) + fo + 1]
        truth = csv[0].loc[e, "truth"].zfill(4)
        reads = [c.loc[e, "imagined"].split() for c in csv]
        W, H = LABEL_W + S * (CELL + PAD), HEAD + (1 + len(MODELS)) * (CELL + PAD)

        def frame(t, final=False):
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)
            phase = ("real past (not given to the models), 3x" if t <= ctx - K else
                     "context: 8 real frames given to every model" if t <= ctx else
                     "imagined with the real actions, 1x" if not final else "first_open: slot reader's read")
            d.text((8, 6), f"held-out episode {e}   true drawer {slots(truth)}   frame {t}   {phase}", font=f_big, fill=WHITE)
            y = HEAD
            img.paste(Image.fromarray(real[min(t, fo)]).resize((CELL, CELL), Image.NEAREST), (LABEL_W, y))
            d.text((8, y + 8), "real", font=f_bold, fill=WHITE)
            if final:
                d.text((8, y + 34), f"truth {slots(truth)}", font=f_small, fill=WHITE)
            for m, ((name, _, key), dump) in enumerate(zip(MODELS, dumps)):
                y = HEAD + (m + 1) * (CELL + PAD)
                d.text((8, y + 8), name, font=f_bold, fill=hexrgb(MODEL_COLOURS[key]))
                if final:
                    n_ok = sum(r == truth for r in reads[m])
                    d.text((8, y + 34), f"{n_ok}/{S} draws right", font=f_small, fill=GOOD if n_ok == S else GREY)
                for s in range(S):
                    x = LABEL_W + s * (CELL + PAD)
                    if t <= ctx:
                        fr = real[t] if t > ctx - K else (real[t] * 0.35).astype(np.uint8)
                    else:
                        fr = dump["imagined"][s, t - ctx - 1]
                    img.paste(Image.fromarray(fr).resize((CELL, CELL), Image.NEAREST), (x, y))
                    if final:
                        ok = reads[m][s] == truth
                        d.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=GOOD if ok else BAD, width=3)
                        d.rectangle([x + 3, y + CELL - 26, x + 80, y + CELL - 4], fill=BG)
                        d.text((x + 7, y + CELL - 26), slots(reads[m][s]), font=f_small, fill=GOOD if ok else BAD)
            if not final:
                d.text((LABEL_W + S * (CELL + PAD) - 300, HEAD + 8),
                       "draws 1-4 (different noise) below", font=f_small, fill=GREY)
            return np.asarray(img)

        ts = list(range(0, ctx - K + 1, a.skip)) + list(range(ctx - K + 1, fo + 1))
        with imageio.get_writer(out / f"{e}.mp4", fps=a.fps, codec="libx264", quality=8, macro_block_size=2) as w:
            for t in ts:
                w.append_data(frame(t))
            last = frame(fo, final=True)
            for _ in range(a.hold):
                w.append_data(last)
        Image.fromarray(last).save(out / f"{e}_still.png")
        print(f"{e}: truth {slots(truth)}, ctx_end {ctx}, first_open {fo}, " +
              ", ".join(f"{n} {sum(r == truth for r in rd)}/{S}" for (n, _, _), rd in zip(MODELS, reads)), flush=True)


if __name__ == "__main__":
    main()
