"""Render shell-game training episodes as 512 px mp4s (20 fps, CRF 18) for the VLM (event-memory G1 pipeline), the
same scene, camera and episode list as the store, only the resolution changes (store: 224 px).

    MUJOCO_GL=egl pixi run python scripts/shellgame_render_mp4.py --config configs/shellgame/train04s.yaml \
        --out data/shellgame_train04s_512px --episodes 0-499 [--episodes-file outputs/.../episodes.json]

mp4 frame t = store frame t (same build_episode, same renderer settings).
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio  # noqa: E402
import yaml  # noqa: E402

import generate_shellgame as gs  # noqa: E402
from info_gathering.shellgame import build_episode  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", default=None, help="A-B inclusive")
    p.add_argument("--episodes-file", default=None, help="json with lists of episode ids (all lists are rendered)")
    p.add_argument("--resolution", type=int, default=512)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg.setdefault("n_episodes", None)
    episodes = gs.episode_list(cfg)
    want = set()
    if a.episodes:
        lo, hi = map(int, a.episodes.split("-"))
        want |= set(range(lo, hi + 1))
    if a.episodes_file:
        for v in json.loads(Path(a.episodes_file).read_text()).values():
            if isinstance(v, list):
                want |= {int(x) for x in v}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = sorted(e for e in want if not (out / f"ep{e:05d}.mp4").exists())
    cfg["resolution"] = a.resolution
    model, data, handles, renderer = gs.renderer_for(cfg)
    from info_gathering.rendering import render_episode
    try:
        for i, e in enumerate(todo):
            ep = build_episode(cfg, *episodes[e])
            rgb = render_episode(model, data, handles, ep, cfg, renderer=renderer)
            imageio.mimwrite(out / f"ep{e:05d}.mp4", rgb, fps=cfg["fps"], codec="libx264", quality=None,
                             output_params=["-crf", "18", "-pix_fmt", "yuv420p"], macro_block_size=1)
            if i % 50 == 0:
                print(f"{i + 1}/{len(todo)} ep {e}: {len(rgb)} frames", flush=True)
    finally:
        renderer.close()
    print(f"done: {len(todo)} episodes -> {out}")


if __name__ == "__main__":
    main()
