"""Explainer figure for the Memory Maze offline 'walls' probe: what the target is, what the agent sees, and why a
constant guess already scores ~81 %.

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 pixi run python scripts/memmaze_walls_explainer.py --n-mazes 300

Outputs figures/memmaze/walls_probe_explainer.png and prints the per-tile statistics.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figure_style import apply, HIGHLIGHT, RIVAL, INK, MUTED, FAINT  # noqa: E402

TARGET_RGB = np.array([[170, 38, 30], [99, 170, 88], [39, 140, 217]]) / 220     # red, green, blue (9x9 uses the first 3)


def layout(seed):
    from memory_maze import tasks
    env = tasks.memory_maze_9x9(seed=seed, global_observables=True, image_only_obs=False)
    return env.reset().observation["maze_layout"].astype(np.uint8)                # [y, x], 1 = free


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-mazes", type=int, default=300); p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    from generate_memmaze import run_episode

    with Pool(a.workers) as pool:
        lays = np.stack(pool.map(layout, range(10_000, 10_000 + a.n_mazes)))
    wall = 1 - lays                                                                   # target bit: 1 = wall
    p_wall = wall.mean(0)
    maj = (p_wall > 0.5).astype(np.uint8)                                             # per-tile majority guess
    acc_allfree = 100 * (1 - wall.mean())
    acc_maj = 100 * (wall == maj).mean()
    print(f"{a.n_mazes} mazes: wall fraction {100 * wall.mean():.1f} %; 'all free' accuracy {acc_allfree:.1f} %; "
          f"per-tile majority accuracy {acc_maj:.1f} %  (paper's Constant row: 80.8 %)")

    _, ep, free, _ = run_episode((9, a.seed, 1000, 0.15))
    pos, tp = ep["agent_pos"], ep["targets_pos"][0]
    S = free.shape[0]
    # tiles the agent has stood on by step t (a lower bound on what it could know)
    cells = np.stack([pos[:, 1].astype(int).clip(0, S - 1), pos[:, 0].astype(int).clip(0, S - 1)], 1)
    visited_by = {t: len({tuple(c) for c in cells[:t + 1]}) / free.sum() for t in (250, 500, 1000)}
    print("free tiles stood on by step 250/500/1000:", {k: round(100 * v) for k, v in visited_by.items()})

    apply(9)
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.35, wspace=0.25)

    ax = fig.add_subplot(gs[0, 0])                                                    # (a) top view + path
    ax.imshow(1 - free, cmap="Greys", origin="lower", extent=(0, S, 0, S), vmin=0, vmax=1.6)
    ax.plot(pos[:, 0], pos[:, 1], color=HIGHLIGHT, lw=0.8)
    for k in range(len(tp)):
        ax.scatter(*tp[k], s=60, color=TARGET_RGB[k], zorder=3, edgecolor="white")
    ax.scatter(*pos[0], s=30, marker="s", color=INK, zorder=3)
    ax.set_title("(a) hidden truth: maze, objects,\nagent path over 1000 steps", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[0, 1])                                                    # (b) the walls target
    ax.imshow(wall_of := 1 - free, cmap="Greys", origin="lower", vmin=0, vmax=1.6)
    for y in range(S):
        for x in range(S):
            ax.text(x, y, str(wall_of[y, x]), ha="center", va="center", fontsize=7,
                    color="white" if wall_of[y, x] else MUTED)
    ax.set_title(f"(b) walls target = {S}x{S} grid of bits\n(1 = wall), {S * S} numbers per episode", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[0, 2])                                                    # (c) P(wall) per tile
    im = ax.imshow(p_wall, cmap="Greys", origin="lower", vmin=0, vmax=1)
    for y in range(S):
        for x in range(S):
            ax.text(x, y, f"{p_wall[y, x]:.2f}"[1:] if p_wall[y, x] < 1 else "1", ha="center", va="center",
                    fontsize=5.5, color="white" if p_wall[y, x] > 0.5 else MUTED)
    for y, x in zip(*np.where(maj)):
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fill=False, ec=RIVAL, lw=1.2))
    ax.set_title(f"(c) P(wall) per tile over {a.n_mazes} mazes\nred box = majority says wall", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[0, 3])                                                    # (d) scoring
    ax.axis("off")
    ax.text(0, 1.0, "(d) how it is scored", fontsize=9, va="top", weight="bold")
    ax.text(0, 0.86,
            "1. Train the world model on the training\n   episodes (no labels). Freeze it.\n"
            "2. At every step t, take its memory state\n   r_t, append agent (x, y) + heading.\n"
            "3. Train an MLP probe (4x1024) to output\n   the 81 bits of (b), loss = BCE.\n"
            "   No gradient reaches the world model.\n"
            "4. On held-out episodes (new mazes),\n   threshold the 81 outputs at 0.5 and\n"
            "   count matching tiles; average over\n   steps 500-1000 of every episode.\n\n"
            f"Per-tile majority guess (no memory):\n   {acc_maj:.1f} % here; paper 80.8 %\n"
            "RSSM (TBTT): 94.0 %   oracle: 99.7 %\n"
            f"So of the {round(wall.sum(axis=(1, 2)).mean())} wall tiles per maze, RSSM\n"
            f"misses ~{round(0.06 * S * S)} tiles, the guess ~{round((1 - acc_maj / 100) * S * S)}.",
            fontsize=8, va="top", family="monospace" if False else None, linespacing=1.35)

    for i, t in enumerate((0, 250, 500, 1000)):                                       # (e) what the model sees
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(ep["rgb"][t], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"(e) model input, step {t}" if i == 0 else f"step {t}", fontsize=9)
    fig.text(0.5, 0.02, "The model only ever sees 64x64 first-person frames like (e) plus its actions; "
             "the border colour is the current target. The probe asks: can (b) be read out of its memory?",
             ha="center", fontsize=8.5, color=MUTED)
    os.makedirs("figures/memmaze", exist_ok=True)
    out = "figures/memmaze/walls_probe_explainer.png"
    fig.savefig(out, bbox_inches="tight", dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
