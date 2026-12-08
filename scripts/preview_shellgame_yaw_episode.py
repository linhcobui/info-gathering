"""Render ONE shell-game episode (with between-swap slack) at several camera yaws: one mp4 per yaw plus a labelled
grid mp4 and a contact-sheet PNG of key frames, all at 224 px, to compare the camera-yaw extremes.

    MUJOCO_GL=egl pixi run python scripts/preview_shellgame_yaw_episode.py --yaws -15 -10 0 10 15 --out figures/shellgame_yaw
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from info_gathering.rendering import build_model, render_episode, set_camera_yaw  # noqa: E402
from info_gathering.shellgame import PHASES, build_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs/shellgame/train04s.yaml"))
ap.add_argument("--yaws", type=float, nargs="+", default=[-15, -10, 0, 10, 15])
ap.add_argument("--out", default=str(ROOT / "figures/shellgame_yaw"))
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
model, data, handles = build_model(cfg, str(ROOT / "submodules" / "object_sim"))
renderer = mujoco.Renderer(model, height=cfg["resolution"], width=cfg["resolution"])

# ball starts under the left cup, lift all, 4 swaps with 0 / 4 / 10 frames of slack between them, end lift slot 0 (empty) then 1 (ball)
swaps, gaps, ends = [(0, 1), (1, 2), (0, 2), (0, 1)], (0, 4, 10), (0, 1)
ep = build_episode(cfg, 0, (1, 1, 1), swaps, ends, gaps=gaps)
phase_name = {v: k for k, v in PHASES.items()}
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13) \
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists() else ImageFont.load_default()


def label(frame, text):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


clips = {}
for yaw in args.yaws:
    set_camera_yaw(model, cfg, yaw)
    rgb = render_episode(model, data, handles, ep, cfg, renderer=renderer)
    clips[yaw] = rgb
    side = "left" if yaw < 0 else "right" if yaw > 0 else "centre"
    imageio.mimwrite(out / f"episode_yaw_{yaw:+03.0f}deg_{side}.mp4", rgb, fps=cfg["fps"], codec="libx264",
                     quality=None, ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])
renderer.close()

# grid video: one column per yaw, label = yaw + phase
T = len(ep["phase"])
grid = []
for t in range(T):
    tiles = [label(clips[y][t], f"{y:+.0f} deg  {phase_name[int(ep['phase'][t])]}") for y in args.yaws]
    grid.append(np.concatenate([np.pad(x, ((0, 0), (2, 2), (0, 0)), constant_values=255) for x in tiles], axis=1))
grid = np.stack(grid)
grid = grid[:, : grid.shape[1] // 2 * 2, : grid.shape[2] // 2 * 2]
tag = "_".join(f"{y:+.0f}" for y in args.yaws)
imageio.mimwrite(out / f"episode_yaw_grid_{tag}.mp4", grid, fps=cfg["fps"], codec="libx264", quality=None,
                 ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])
imageio.mimwrite(out / f"episode_yaw_grid_{tag}_slow.mp4", grid, fps=8, codec="libx264", quality=None,
                 ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])

# contact sheet: rows = yaws, columns = key frames
ph = ep["phase"]
keys = [int(np.flatnonzero(ph == PHASES["start_lift"])[-1])]
sw = np.flatnonzero(ph == PHASES["swap"])
keys += [int(sw[2]), int(sw[6 + 2])]
keys += [int(np.flatnonzero(ph == PHASES["slack"])[-1])]
keys += [int(np.flatnonzero(ph == PHASES["end_lift"])[7]), int(np.flatnonzero(ph == PHASES["end_lift"])[-1])]
rows = []
for y in args.yaws:
    tiles = [label(clips[y][t], f"{y:+.0f}  t={t} {phase_name[int(ph[t])]}") for t in keys]
    rows.append(np.concatenate([np.pad(x, ((2, 2), (2, 2), (0, 0)), constant_values=255) for x in tiles], axis=1))
Image.fromarray(np.concatenate(rows, axis=0)).save(out / f"episode_yaw_sheet_{tag}.png")
print(f"T={T} frames; swaps {swaps}, gaps {gaps}, end lifts {ends}; ball ends in slot {ep['ball_slot'][-1]}")
print("key frames", keys)
