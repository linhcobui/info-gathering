"""Render-verification videos and contact sheets for the 5-cup shell-game stores (docs/SHELLGAME5_DATA.md).

Reads the STORED frames (224 px) and labels, so what you see is what the models get. For each training store
(train_k3/6/9/12) and the eval store, a few episodes:
  <name>.mp4   the episode at 224 px (eval: the context, then the five real branches side by side), with the phase,
               the action bits and the ball's slot written under every frame
  <name>.png   contact sheet: key frames at 224 px and below each the 64 px frame the Dreamer loader reads (PIL BOX
               resize, nearest-upscaled back to 224), captioned with t, phase, action, ball slot
Also scans EVERY frame of every store for cup-red pixels on the image border (a cup leaving the frame) and reports.

    pixi run python scripts/render_shellgame5_checks.py [--out figures/shellgame5]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import zarr  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from info_gathering.dataset_shellgame import resize_box  # noqa: E402

TRAIN = {k: ROOT / f"data/shellgame5_train_k{k}.zarr" for k in (3, 6, 9, 12)}
EVAL = ROOT / "data/shellgame5_eval.zarr"
INV = None
FONT_PATH = "/usr/share/fonts/opentype/urw-base35/P052-Roman.otf"


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def bits(a):
    return "".join(str(int(v)) for v in a)


def caption(t, phase, action, ball_slot, extra=""):
    return [f"t={t}  {INV[int(phase)]}", f"a={bits(action)}  ball slot {int(ball_slot)}{extra}"]


def label_frame(img224, lines, width=None, fnt=None):
    """img (224, 224, 3) -> image with text lines underneath."""
    fnt = fnt or font(13)
    w = width or img224.shape[1]
    out = Image.new("RGB", (w, img224.shape[0] + 16 * len(lines) + 4), "white")
    out.paste(Image.fromarray(img224), (0, 0))
    d = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        d.text((3, img224.shape[0] + 2 + 16 * i), line, fill="black", font=fnt)
    return np.asarray(out)


def write_mp4(path, frames, fps=10):
    import imageio.v2 as imageio

    h = max(f.shape[0] for f in frames)
    w = max(f.shape[1] for f in frames)
    h, w = h + (-h) % 16, w + (-w) % 16
    padded = []
    for f in frames:
        canvas = np.full((h, w, 3), 255, np.uint8)
        canvas[:f.shape[0], :f.shape[1]] = f
        padded.append(canvas)
    imageio.mimwrite(path, padded, fps=fps, quality=8, macro_block_size=16)


def sheet(tiles, header, cols=6):
    """tiles: [(img224, img64, lines)] -> contact sheet; each tile = 224 px above the 64 px (nearest x3.5)."""
    fnt, hf = font(13), font(16)
    tw, th = 224, 224 * 2 + 6 + 16 * 3 + 4
    rows = -(-len(tiles) // cols)
    H = 40 + rows * (th + 10)
    img = Image.new("RGB", (cols * (tw + 8) + 8, H), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(header):
        d.text((8, 4 + 17 * i), line, fill="black", font=hf)
    top = 8 + 17 * len(header)
    for i, (big, small, lines) in enumerate(tiles):
        x, y = 8 + (i % cols) * (tw + 8), top + (i // cols) * (th + 10)
        img.paste(Image.fromarray(big), (x, y))
        img.paste(Image.fromarray(small).resize((224, 224), Image.NEAREST), (x, y + 230))
        d.text((x + 2, y + 232), "64 px (loader), nearest x3.5", fill="white", font=fnt)
        for j, line in enumerate(lines):
            d.text((x + 2, y + 458 + 16 * j), line, fill="black", font=fnt)
    return img


def key_frames_train(phase, swaps, lifts_onsets):
    """Settle, start shown, after start lower, mid of the first / a 0<->4 / the last swap, each end lift's last shown
    frame, the tail."""
    t = [0, 9, 13]
    sw0 = 14
    n = len(swaps)
    picks = {0}
    far = [i for i, (a, b) in enumerate(swaps) if b - a == 4]
    if far:
        picks.add(far[0])
    picks.add(n - 1)
    for i in sorted(picks):
        t += [sw0 + 6 * i + 2, sw0 + 6 * i + 3]
    t += [o + 7 for o in lifts_onsets]
    t += [len(phase) - 1]
    return sorted(set(t))


def pick_train(z, k):
    """3 episodes: lift all, the ball's cup, an empty cup; prefer ones with a 0<->4 swap; vary the end-lift count."""
    E = len(z["episode_ends"])
    sa, bs = z["start_action"][:], z["ball_start"][:]
    pairs, ends = z["swap_pairs"][:], z["end_lifts"][:]
    kinds = np.where(sa.sum(1) == 5, 0, np.where(sa[np.arange(E), bs] == 1, 1, 2))
    has04 = ((pairs[:, :, 0] == 0) & (pairs[:, :, 1] == 4)).any(1)
    nend = (ends >= 0).sum(1)
    out = []
    for kind, want_l in ((0, 3), (1, 2), (2, 1 if k != 3 else 3)):
        cand = np.flatnonzero((kinds == kind) & (nend == want_l) & has04)
        if not len(cand):
            cand = np.flatnonzero((kinds == kind) & (nend == want_l))
        out.append(int(cand[0]))
    return out, kinds


def train_episode(z, e, name, out_dir, kind_name):
    ends = z["episode_ends"][:]
    s0, s1 = (int(ends[e - 1]) if e else 0), int(ends[e])
    rgb = z["rgb"][s0:s1]
    small = resize_box(rgb, 64)
    phase, action, ball = z["phase"][s0:s1], z["action"][s0:s1], z["ball_slot"][s0:s1]
    n = int(z["n_swaps"][e])
    swaps = [tuple(int(v) for v in p) for p in z["swap_pairs"][e][:n]]
    li = np.flatnonzero(z["lifts"]["episode"][:] == e)
    onsets = z["lifts"]["onset_frame"][li].tolist()
    lslots = z["lifts"]["slot"][li].tolist()
    here = z["lifts"]["ball_here"][li].tolist()
    head = (f"{name} episode {e}: ball starts in slot {int(z['ball_start'][e])}, start {bits(z['start_action'][e])} "
            f"({kind_name}), {n} swaps: " + " ".join(f"{a}{b}" for a, b in swaps))
    head2 = ("end lifts: " + ", ".join(f"slot {s} ({'BALL' if h else 'empty'})" for s, h in zip(lslots, here))
             + f"; {s1 - s0} frames")
    def shown(t):
        return next((f"lift {s}: {'BALL' if h else 'empty'}" for o, s, h in zip(onsets, lslots, here)
                     if o + 4 <= t < o + 8), "")

    write_mp4(out_dir / f"{name}_ep{e:04d}.mp4",
              [label_frame(rgb[t], caption(t, phase[t], action[t], ball[t]) + [shown(t)]) for t in range(s1 - s0)])
    ts = key_frames_train(phase, swaps, onsets)
    tiles = [(rgb[t], small[t], caption(t, phase[t], action[t], ball[t])
              + ([f"swap {swaps[(t - 14) // 6][0]}<->{swaps[(t - 14) // 6][1]}"] if INV[int(phase[t])] == "swap" else
                 [shown(t)])) for t in ts]
    sheet(tiles, [head, head2]).save(out_dir / f"{name}_ep{e:04d}.png")
    return out_dir / f"{name}_ep{e:04d}.mp4", out_dir / f"{name}_ep{e:04d}.png"


def eval_episode(z, e, out_dir):
    ends = z["episode_ends"][:]
    s0, s1 = (int(ends[e - 1]) if e else 0), int(ends[e])
    rgb = z["rgb"][s0:s1]
    small = resize_box(rgb, 64)
    phase, action, ball = z["phase"][s0:s1], z["action"][s0:s1], z["ball_slot"][s0:s1]
    br = z["branches"]["rgb"][e]                                    # (5, 12, 224, 224, 3)
    br_small = resize_box(br, 64)
    ba, bp, bb = z["branches"]["action"][e], z["branches"]["phase"][e], z["branches"]["ball_slot"][e]
    here = z["branches"]["ball_here"][e]
    n = int(z["n_swaps"][e])
    swaps = [tuple(int(v) for v in p) for p in z["swap_pairs"][e][:n]]
    final = int(z["final_slot"][e])
    head = (f"eval episode {e}: ball starts in slot {int(z['ball_start'][e])}, start {bits(z['start_action'][e])}, "
            f"{n} swaps, final slot {final}; context {s1 - s0} frames, then 5 branches (lift slot 0..4)")
    head2 = "swaps: " + " ".join(f"{a}{b}" for a, b in swaps) if n else "no swaps"
    frames = []
    for t in range(s1 - s0):
        frames.append(label_frame(rgb[t], caption(t, phase[t], action[t], ball[t]) + ["context"]))
    for j in range(br.shape[1]):
        row = []
        for s in range(5):
            tag = f"branch {s}: {'BALL' if here[s] else 'empty'}" if 4 <= j < 8 else f"branch {s}"
            row.append(label_frame(br[s, j], caption(s1 - s0 + j, bp[s, j], ba[s, j], bb[s, j]) + [tag]))
        frames.append(np.concatenate(row, axis=1))
    name = f"eval_ep{e:04d}_n{n:02d}"
    write_mp4(out_dir / f"{name}.mp4", frames)
    ts = sorted({0, 9, 13} | ({14 + 2, 14 + 3, 14 + 6 * (n - 1) + 3, s1 - s0 - 1} if n else {s1 - s0 - 1}))
    tiles = [(rgb[t], small[t], caption(t, phase[t], action[t], ball[t]) + ["context"]) for t in ts]
    tiles += [(br[s, 7], br_small[s, 7], caption(s1 - s0 + 7, bp[s, 7], ba[s, 7], bb[s, 7])
               + [f"branch {s} (frame 7): {'BALL' if here[s] else 'empty'}"]) for s in range(5)]
    sheet(tiles, [head, head2[:150]]).save(out_dir / f"{name}.png")
    return out_dir / f"{name}.mp4", out_dir / f"{name}.png"


def border_scan(args):
    """Cup-red pixels (R > 120, G < 70, B < 70) in the outermost 1-pixel ring, per frame, for frames [a, b)."""
    path, key, a, b = args
    arr = zarr.open_group(str(path), mode="r")[key]
    x = arr[a:b].astype(np.int16)
    x = x.reshape(-1, *x.shape[-3:])
    red = (x[..., 0] > 120) & (x[..., 1] < 70) & (x[..., 2] < 70)
    ring = red[:, 0, :].sum(1) + red[:, -1, :].sum(1) + red[:, :, 0].sum(1) + red[:, :, -1].sum(1)
    return int((ring > 0).sum()), int(len(ring))


def main():
    global INV
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures/shellgame5"))
    ap.add_argument("--no-scan", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for k, path in TRAIN.items():
        z = zarr.open_group(str(path), mode="r")
        INV = {v: kk for kk, v in z.attrs["phases"].items()}
        picks, kinds = pick_train(z, k)
        names = {0: "lift all", 1: "single lift, ball's cup", 2: "single lift, EMPTY cup"}
        for e in picks:
            written += train_episode(z, e, f"train_k{k}", out, names[int(kinds[e])])
    z = zarr.open_group(str(EVAL), mode="r")
    INV = {v: kk for kk, v in z.attrs["phases"].items()}
    n = z["n_swaps"][:]
    has04 = ((z["swap_pairs"][:][:, :, 0] == 0) & (z["swap_pairs"][:][:, :, 1] == 4)).any(1)
    for want in (0, 4, 30):
        cand = np.flatnonzero((n == want) & (has04 | (want == 0)))
        written += eval_episode(z, int(cand[0]), out)
    for p in written:
        print(p)
    if not args.no_scan:
        report = {}
        with ProcessPoolExecutor(16) as pool:
            for name, path, key, step in [*[(f"train_k{k}", p, "rgb", 4096) for k, p in TRAIN.items()],
                                          ("eval context", EVAL, "rgb", 4096), ("eval branches", EVAL, "branches/rgb", 32)]:
                N = zarr.open_group(str(path), mode="r")[key].shape[0]
                res = list(pool.map(border_scan, [(path, key, a, min(a + step, N)) for a in range(0, N, step)]))
                report[name] = {"frames_with_red_on_border": sum(r[0] for r in res), "frames": sum(r[1] for r in res)}
                print(name, report[name], flush=True)
        (out / "border_scan.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
