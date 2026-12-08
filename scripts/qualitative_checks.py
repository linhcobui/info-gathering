"""Qualitative checks: what every memory model imagines on 4 held-out episodes per env, 4 noise draws each.

    bash scripts/qualitative_checks.sh                 # dumps the imagined frames (recall evals with --save-video)
    pixi run python scripts/qualitative_checks.py      # -> figures/qualitative_checks/<env>/<episode>.mp4 + _still.png

Grid: top row = real; one row per model, one column per noise draw. Before the 8-frame context window the model cells
show the real frame dimmed (the past: P_ctx never sees it, the memory models only through their memory, P_ctx=h_t
in full); the context frames at full brightness; then each model's imagination with the real actions. The scored
frame is held at the end with the scorer's read per draw (green = right, red = wrong).
  cube-drawer      episodes 4501 4502 4504 4507; imagine to first_open; slot reader (E empty, R red cube, ? unreadable)
  unknown-com-bar  episodes 4501 4503 4508 4509, their first scored probe (one with an earlier probe); context ends one
                   frame before the lift, imagine to the end of the hold; tilt reader on the last 10 hold frames
  shell-game       eval v2 episodes 3 12 39 103 (1, 2, 3, 4 swaps); context = up to the last swap; then each cup's lift
                   branch in turn (left, centre, right); p = share of the 16 rollouts showing the ball, draws 1-4 shown
"""
import argparse
import sys
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import zarr
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import MODEL_COLOURS as MC  # noqa: E402

Q = ROOT / "figures/qualitative_checks"
MODELS = [  # label, colour key, cube-drawer run, (shell-game run, eval-dir suffix), CoM-bar run
    ("P_ctx", "P_ctx", "dcv3red_sd3fm_h8f16_s0", ("sg04s_sd3fm_h8f16_s0", "_ema_060k"), "ogv4_sd3fm_h8f16_s0"),
    ("P_ctx=h_t", "P_inf", "dcv3red_sd3fm_full_c32_s0", ("sg3_sd3fm_full_s0", ""), "ogv4_sd3fm_full_c32_s0"),
    ("P_txt", "P_txt", "dcv3red_sd3fm_ptxt_s0", ("sg04s_sd3fm_ptxt_s0", ""), "ogv4_sd3fm_ptxt_s0"),
    ("P_key-frames", "P_key-frames", "dcv3red_sd3fm_pkeyframes_s0", None, "ogv4_sd3fm_pkeyframes_s0"),
    ("P_txt+ft", "P_txt+ft", "dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0", ("sg04s_sd3fm_ptxt_fu_frame_ft50k_s0", ""),
     "ogv4_sd3fm_ptxt_fu_frame_ft50k_s0"),
    ("P_txt + 50k", "P_txt_cont", "dcv3red_sd3fm_ptxt_cont50k_s0", ("sg04s_sd3fm_ptxt_cont50k_s0", ""),
     "ogv4_sd3fm_ptxt_cont50k_s0"),
]
S = 4                                          # draws shown
SCALE, PAD, LABEL_W, HEAD = 3, 6, 200, 34
CELL = 64 * SCALE
GOOD, BAD, WHITE, GREY, BG = (60, 200, 90), (241, 49, 75), (240, 240, 240), (150, 150, 150), (18, 18, 18)
FONT_DIR = Path("/usr/share/fonts/opentype/urw-base35")
CTX = 8


def font(size, bold=False):
    try:
        return ImageFont.truetype(str(FONT_DIR / ("P052-Bold.otf" if bold else "P052-Roman.otf")), size)
    except OSError:
        return ImageFont.load_default()


F_BIG, F_SMALL, F_BOLD = font(20), font(16), font(18, bold=True)


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def cell(fr):
    return Image.fromarray(np.ascontiguousarray(fr)).resize((CELL, CELL), Image.NEAREST)


class Grid:
    """Draws one video frame: header, real row, one row per model with S draw cells."""

    def __init__(self, models):
        self.models = models
        self.W = LABEL_W + S * (CELL + PAD)
        self.H = HEAD + (1 + len(models)) * (CELL + PAD)

    def draw(self, header, real, cells, notes=None, real_note=None, marks=None):
        """real: frame; cells[m][s]: frame; notes[m]: text under the name; marks[m][s]: (ok, text) or None."""
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)
        d.text((8, 6), header, font=F_BIG, fill=WHITE)
        img.paste(cell(real), (LABEL_W, HEAD))
        d.text((8, HEAD + 8), "real", font=F_BOLD, fill=WHITE)
        if real_note:
            d.text((8, HEAD + 34), real_note, font=F_SMALL, fill=WHITE)
        for m, (name, key) in enumerate(self.models):
            y = HEAD + (m + 1) * (CELL + PAD)
            d.multiline_text((8, y + 8), name, font=F_BOLD, fill=hexrgb(MC[key]), spacing=4)   # "\n" wraps a long name
            if notes:
                d.multiline_text((8, y + 34 + 26 * name.count("\n")), notes[m], font=F_SMALL, fill=GREY, spacing=4)
            for s in range(S):
                x = LABEL_W + s * (CELL + PAD)
                img.paste(cell(cells[m][s]), (x, y))
                if marks and marks[m][s] is not None:
                    ok, txt = marks[m][s]
                    d.rectangle([x, y, x + CELL - 1, y + CELL - 1], outline=GOOD if ok else BAD, width=3)
                    d.rectangle([x + 3, y + CELL - 26, x + 9 + 10 * len(txt), y + CELL - 4], fill=BG)
                    d.text((x + 7, y + CELL - 26), txt, font=F_SMALL, fill=GOOD if ok else BAD)
        return np.asarray(img)


def write(path, frames, hold_frame, hold=40, fps=20):
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=2) as w:
        for f in frames:
            w.append_data(f)
        for _ in range(hold):
            w.append_data(hold_frame)
    Image.fromarray(hold_frame).save(path.with_name(path.stem + "_still.png"))
    print(path, flush=True)


def dim(fr):
    return (fr * 0.35).astype(np.uint8)


# ---------------------------------------------------------------- cube-drawer

def cube_drawer(skip):
    SLOT = {"0": "E", "1": "R", "5": "?"}
    slots = lambda c: "".join(SLOT.get(ch, ch) for ch in c)
    D = Q / "cube-drawer"
    g = zarr.open_group(ROOT / "data/drawercube_v3red_train.zarr", mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    ms = [(lab, key, run) for lab, key, run, _, _ in MODELS
          if (D / f"recall_v3red_{run}_eps.csv").exists()]
    csv = {run: pd.read_csv(D / f"recall_v3red_{run}_eps.csv", dtype={"truth": str, "imagined": str}).set_index("ep")
           for _, _, run in ms}
    grid = Grid([(lab, key) for lab, key, _ in ms])
    for e in csv[ms[0][2]].index:
        dumps = [np.load(D / "frames" / f"recall_v3red_{run}_eps" / f"{e}.npz") for _, _, run in ms]
        ctx, fo = int(dumps[0]["ctx_end"]), int(dumps[0]["first_open"])
        real = g["rgb"][int(starts[e]):int(starts[e]) + fo + 1]
        truth = str(csv[ms[0][2]].loc[e, "truth"]).zfill(4)
        reads = [str(csv[run].loc[e, "imagined"]).split() for _, _, run in ms]
        reads = [[r.zfill(4) for r in rd] for rd in reads]

        def frame(t):
            ph = ("real past, 3x" if t <= ctx - CTX else "context: 8 real frames" if t <= ctx else "imagined, 1x")
            cells = [[(real[t] if t > ctx - CTX else dim(real[t])) if t <= ctx else dmp["imagined"][s, t - ctx - 1]
                      for s in range(S)] for dmp in dumps]
            return grid.draw(f"cube-drawer, held-out episode {e}   true drawer {slots(truth)}   frame {t}   {ph}",
                             real[t], cells)
        ts = list(range(0, ctx - CTX + 1, skip)) + list(range(ctx - CTX + 1, fo + 1))
        final_cells = [[dmp["imagined"][s, fo - ctx - 1] for s in range(S)] for dmp in dumps]
        marks = [[(rd[s] == truth, slots(rd[s])) for s in range(S)] for rd in reads]
        notes = [f"{sum(r == truth for r in rd[:S])}/{S} draws right" for rd in reads]
        last = grid.draw(f"cube-drawer, held-out episode {e}   first_open: slot reader's read   truth {slots(truth)}",
                         real[fo], final_cells, notes, f"truth {slots(truth)}", marks)
        write(D / f"{e}.mp4", [frame(t) for t in ts], last)


# ---------------------------------------------------------------- CoM bar

def com_bar(skip):
    D = Q / "unknown-com-bar"
    g = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    ms = [(lab, key, run) for lab, key, _, _, run in MODELS if (D / f"recall_{run}_eps.csv").exists()]
    csv = {run: pd.read_csv(D / f"recall_{run}_eps.csv") for _, _, run in ms}
    grid = Grid([(lab, key) for lab, key, _ in ms])
    first = csv[ms[0][2]].drop_duplicates("ep")                     # each episode's first scored probe
    for _, row in first.iterrows():
        e, sg = int(row.ep), int(row.segment_idx)
        dumps = [np.load(D / "frames" / f"recall_{run}_eps" / f"{e}_{sg}.npz") for _, _, run in ms]
        ctx, he = int(dumps[0]["ctx_end"]), int(dumps[0]["hold_end"])
        real = g["rgb"][int(starts[e]):int(starts[e]) + he + 1]
        truth = float(row.truth_deg)
        reads = []
        for _, _, run in ms:
            r = csv[run]
            reads.append([float(v) for v in r[(r.ep == e) & (r.segment_idx == sg)].imagined.iloc[0].split()])

        def frame(t):
            ph = ("real past, 3x" if t <= ctx - CTX else "context: 8 real frames" if t <= ctx else "imagined lift + hold")
            cells = [[(real[t] if t > ctx - CTX else dim(real[t])) if t <= ctx else dmp["imagined"][s, t - ctx - 1]
                      for s in range(S)] for dmp in dumps]
            return grid.draw(f"CoM bar, held-out episode {e}, probe {sg}   frame {t}   {ph}", real[t], cells)
        ts = list(range(0, ctx - CTX + 1, skip)) + list(range(ctx - CTX + 1, he + 1))
        final_cells = [[dmp["imagined"][s, he - ctx - 1] for s in range(S)] for dmp in dumps]
        ok = lambda v: abs((v - truth + 90) % 180 - 90) <= 5
        marks = [[(ok(rd[s]), f"{rd[s]:+.0f} deg") for s in range(S)] for rd in reads]
        notes = [f"{sum(ok(v) for v in rd[:S])}/{S} within 5 deg" for rd in reads]
        last = grid.draw(f"CoM bar, episode {e}, probe {sg}: end of the hold, tilt reader   truth {truth:+.0f} deg",
                         real[he], final_cells, notes, f"truth {truth:+.0f} deg", marks)
        write(D / f"{e}_probe{sg}.mp4", [frame(t) for t in ts], last)


# ---------------------------------------------------------------- shell game

def shell_game(skip):
    D = Q / "shell-game"
    D.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
    rgb64 = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_64px.zarr", mode="r")["rgb"]
    starts = np.r_[0, g["episode_ends"][:-1]]
    ms = []
    for lab, key, _, sgr, _ in MODELS:
        if sgr is None:
            continue
        gd = ROOT / "logdir/sd3fm" / sgr[0] / "eval_shellgame" / f"v2_n0-4_k16{sgr[1]}_gallery"
        if (gd / "frames.npz").exists():
            ms.append((lab, key, gd))
    grid = Grid([(lab, key) for lab, key, _ in ms])
    dumps = [np.load(gd / "frames.npz") for _, _, gd in ms]
    pq = [pd.read_csv(gd / "per_question.csv") for _, _, gd in ms]
    NAMES = ["left", "centre", "right"]
    for i, e in enumerate(dumps[0]["episodes"]):
        e = int(e)
        L = int(g["context_len"][e])
        real = rgb64[int(starts[e]):int(starts[e]) + L]
        br = g["branches/rgb"][e]                                     # (3, 12, 224, 224, 3)
        br64 = np.stack([[np.asarray(Image.fromarray(f).resize((64, 64), Image.BOX)) for f in b] for b in br])
        here = g["branches/ball_here"][e]
        n = int(g["n_swaps"][e])
        frames = []
        for t in range(L):
            ph = "context (real): reveal + swaps" if t > L - 1 - CTX else "real past"
            cells = [[real[t] if t > L - 1 - CTX else dim(real[t])] * S for _ in ms]
            frames.append(grid.draw(f"shell game, eval v2 episode {e} ({n} swaps)   frame {t}   {ph}", real[t], cells))
        finals = []
        for b in range(3):
            for j in range(12):
                cells = [[dmp["frames"][i, b, s, j] for s in range(S)] for dmp in dumps]
                frames.append(grid.draw(f"episode {e}: imagine lifting the {NAMES[b]} cup (ball there: "
                                        f"{'yes' if here[b] else 'no'})   branch frame {j}", br64[b, j], cells))
            js = 6                                                    # cup up, ball visible if there
            marks, notes = [], []
            for m, q in enumerate(pq):
                r = q[(q.ep == e) & (q.slot == b)].iloc[0]
                marks.append([None] * S)
                notes.append(f"p(ball) {r.p_hat:.2f}\nanswer: {'ball' if r.answer else 'no ball'}")
            finals.append(([[dmp["frames"][i, b, s, js] for s in range(S)] for dmp in dumps], br64[b, js], notes, b))
        # still: the three lifted-cup frames side by side is too wide; hold the branch with the ball
        b_ball = int(np.argmax(here))
        cells, rf, notes, _ = finals[b_ball]
        q_ok = [all((q[(q.ep == e)].answer == q[(q.ep == e)].ball_here)) for q in pq]
        notes = [f"{nt}\nall 3 cups {'right' if ok else 'wrong'}" for nt, ok in zip(notes, q_ok)]
        last = grid.draw(f"episode {e}: {NAMES[b_ball]} cup (holds the ball) lifted, draws 1-4", rf, cells, notes,
                         "ball here")
        write(D / f"ep{e}_{n}swaps.mp4", frames, last, fps=10)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", nargs="+", default=["cube-drawer", "unknown-com-bar", "shell-game"])
    ap.add_argument("--skip", type=int, default=3)
    a = ap.parse_args()
    for env in a.env:
        {"cube-drawer": cube_drawer, "unknown-com-bar": com_bar, "shell-game": shell_game}[env](a.skip)


if __name__ == "__main__":
    main()
