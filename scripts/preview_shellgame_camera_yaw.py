"""Preview the camera-yaw extremes of the variable-slack shell-game store: the same episode rendered at the most-left,
centre and most-right yaw, at a ball-shown start-lift frame and a mid-swap frame, 224 px and the 64 px BOX view.

    MUJOCO_GL=egl pixi run python scripts/preview_shellgame_camera_yaw.py --yaw 15 --out figures/shellgame_yaw
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from info_gathering.rendering import build_model, render_episode, set_camera_yaw  # noqa: E402
from info_gathering.shellgame import PHASES, build_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs/shellgame/train04s.yaml"))
ap.add_argument("--yaw", type=float, default=15.0, help="extreme yaw in degrees; renders -yaw, 0, +yaw")
ap.add_argument("--out", default=str(ROOT / "figures/shellgame_yaw"))
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
model, data, handles = build_model(cfg, str(ROOT / "submodules" / "object_sim"))
renderer = mujoco.Renderer(model, height=cfg["resolution"], width=cfg["resolution"])
# ball under the left cup, lift all at the start, swaps (0,1) then (1,2) with 5 frames of slack between them
ep = build_episode(cfg, 0, (1, 1, 1), [(0, 1), (1, 2)], (2,), gaps=(5,))
ph = ep["phase"]
t_shown = int(np.flatnonzero(ph == PHASES["start_lift"])[-1])          # last shown frame of the start lift
t_swap = int(np.flatnonzero(ph == PHASES["swap"])[2])                  # middle of the first swap
names = {-args.yaw: "left", 0.0: "centre", args.yaw: "right"}
rows = []
for yaw, name in names.items():
    set_camera_yaw(model, cfg, yaw)
    rgb = render_episode(model, data, handles, ep, cfg, renderer=renderer)
    tiles = []
    for t, tag in ((t_shown, "start_lift"), (t_swap, "mid_swap")):
        im = Image.fromarray(rgb[t])
        im.save(out / f"yaw_{name}_{yaw:+.0f}deg_{tag}_224px.png")
        small = im.resize((64, 64), Image.BOX)
        small.save(out / f"yaw_{name}_{yaw:+.0f}deg_{tag}_64px.png")
        tiles += [np.asarray(im), np.asarray(small.resize((224, 224), Image.NEAREST))]
    rows.append(np.concatenate([np.pad(x, ((4, 4), (4, 4), (0, 0)), constant_values=255) for x in tiles], axis=1))
renderer.close()
Image.fromarray(np.concatenate(rows, axis=0)).save(out / f"yaw_extremes_pm{args.yaw:.0f}deg.png")
print("rows: left / centre / right; columns: start lift 224 px, 64 px, mid-swap 224 px, 64 px")
