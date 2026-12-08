"""Memory Maze (Pasukonis et al. 2022) offline store in our zarr format, with the paper's data policy re-implemented.

    pixi run python scripts/generate_memmaze.py --size 9 --episodes 5000 --out data/memmaze9_train.zarr --workers 28

Policy (paper, Sec. 3.2: "an MPC planner that performs breadth-first-search to navigate to randomly chosen points in
the maze under action noise"; their script is not released): pick a random free cell, BFS a path to it, steer to the
next cell centre (turn when the heading error is large, forward / forward-turn otherwise), new random goal on arrival;
with probability --noise per step the action is replaced by a uniform random one.

Layout (frame t = observation BEFORE action t, as in every store here; T = --steps actions -> T + 1 frames):
    rgb          (N, 64, 64, 3) uint8   first-person image (the only model input besides action)
    action       (N, 6) float32         one-hot action taken at frame t (the last frame of an episode: zeros)
    reward       (N,) float32           reward received for action t
    agent_pos    (N, 2), agent_dir (N, 2), targets_pos (N, K, 2), targets_vec (N, K, 2), target_pos (N, 2),
    target_vec   (N, 2), target_color (N, 3)    privileged, evaluation / probing only
    episode_ends (E,) int64; episode/maze_layout (E, S, S) uint8 (1 = free; maze_layout[y, x], bottom-left at [0, 0]);
    episode/seed (E,) int64
Probe targets follow the paper's offline benchmark: maze_layout (Walls) and targets_vec (Objects).
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

os.environ.setdefault("MUJOCO_GL", "egl")
ACTIONS = dict(noop=0, forward=1, left=2, right=3, forward_left=4, forward_right=5)
PRIV = ["agent_pos", "agent_dir", "targets_pos", "targets_vec", "target_pos", "target_vec", "target_color"]


def bfs(free, start, goal):
    h, w = free.shape
    prev = {start: None}; q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        x, y = c
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and (nx, ny) not in prev:
                prev[(nx, ny)] = c; q.append((nx, ny))
    if goal not in prev:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


class Policy:
    def __init__(self, free, rng, noise, turn_thr=0.6, fwd_thr=0.15, noise_noop=True):
        self.free, self.rng, self.noise = free, rng, noise
        self.turn_thr, self.fwd_thr, self.noise_noop = turn_thr, fwd_thr, noise_noop
        self.cells = [(x, y) for y in range(free.shape[0]) for x in range(free.shape[1]) if free[y, x]]
        self.path = []

    def act(self, pos, d):
        if self.rng.random() < self.noise:
            return int(self.rng.integers(0 if self.noise_noop else 1, 6))
        cell = (int(pos[0]), int(pos[1]))
        if not self.free[cell[1], cell[0]]:                       # numerical edge: snap to nearest free cell
            cell = min(self.cells, key=lambda c: (c[0] + .5 - pos[0]) ** 2 + (c[1] + .5 - pos[1]) ** 2)
        if not self.path or cell == self.path[-1]:
            for _ in range(20):
                goal = self.cells[self.rng.integers(len(self.cells))]
                p = bfs(self.free, cell, goal)
                if p and len(p) > 2:
                    self.path = p; break
        while len(self.path) > 1 and self.path[0] != cell and cell in self.path:
            self.path.pop(0)
        if self.path and self.path[0] == cell and len(self.path) > 1:
            self.path.pop(0)
        if cell not in self.path and self.path and abs(self.path[0][0] - cell[0]) + abs(self.path[0][1] - cell[1]) > 1:
            self.path = bfs(self.free, cell, self.path[-1]) or []        # knocked off the path by noise: replan
            if self.path:
                self.path.pop(0)
        if not self.path:
            return ACTIONS["left"]
        wx, wy = self.path[0][0] + 0.5, self.path[0][1] + 0.5
        err = (np.arctan2(wy - pos[1], wx - pos[0]) - np.arctan2(d[1], d[0]) + np.pi) % (2 * np.pi) - np.pi
        if abs(err) > self.turn_thr:
            return ACTIONS["left"] if err > 0 else ACTIONS["right"]
        if abs(err) > self.fwd_thr:
            return ACTIONS["forward_left"] if err > 0 else ACTIONS["forward_right"]
        return ACTIONS["forward"]


def run_episode(args):
    """One episode; retried (fresh env, same seed -> same episode) on sporadic EGL 'framebuffer not complete' errors."""
    for attempt in range(5):
        try:
            return _run_episode(args)
        except Exception as e:                                                   # noqa: BLE001
            print(json.dumps(dict(retry_seed=args[1], attempt=attempt, error=str(e)[:100])), flush=True)
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"episode seed {args[1]} failed 5 times")


def _run_episode(args):
    size, seed, steps, noise = args[:4]
    pol_kw = args[4] if len(args) > 4 else {}
    from memory_maze import tasks
    env = getattr(tasks, f"memory_maze_{size}x{size}")(seed=seed, global_observables=True, image_only_obs=False)
    ts = env.reset(); o = ts.observation
    free = o["maze_layout"].astype(bool)
    pol = Policy(free, np.random.default_rng(seed + 7919), noise, **pol_kw)
    out = {k: [] for k in ["rgb", "action", "reward"] + PRIV}
    for t in range(steps + 1):
        for k in PRIV:
            out[k].append(np.asarray(o[k], np.float32))
        out["rgb"].append(o["image"])
        if t == steps:
            out["action"].append(np.zeros(6, np.float32)); out["reward"].append(0.0)
            break
        a = pol.act(o["agent_pos"], o["agent_dir"])
        ts = env.step(a); o = ts.observation
        oh = np.zeros(6, np.float32); oh[a] = 1; out["action"].append(oh); out["reward"].append(float(ts.reward or 0.0))
        if ts.last() and t < steps - 1:
            raise RuntimeError(f"episode ended early at {t}")
    ep = {k: np.stack(v).astype(np.uint8 if k == "rgb" else np.float32) for k, v in out.items()}
    pos = ep["agent_pos"]
    on_free = float(np.mean(free[pos[:, 1].astype(int).clip(0, size - 1), pos[:, 0].astype(int).clip(0, size - 1)]))
    return seed, ep, free.astype(np.uint8), on_free


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=9, choices=[9, 11, 13, 15])
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--steps", type=int, default=1000, help="actions per episode (paper datasets: 1000 for 9x9 and 15x15)")
    p.add_argument("--noise", type=float, default=0.15, help="per-step probability of a uniform random action")
    p.add_argument("--seed", type=int, default=0, help="episode e uses env seed seed * 10^6 + e")
    p.add_argument("--turn-thr", type=float, default=0.6, help="turn in place when |heading error| > this (rad)")
    p.add_argument("--fwd-thr", type=float, default=0.15, help="forward+turn when |heading error| > this, else forward")
    p.add_argument("--noise-no-noop", action="store_true", help="random actions never pick noop")
    p.add_argument("--rgb-chunk", type=int, default=0, help="frames per rgb chunk (0 = one episode); 64 for TBPTT loaders")
    p.add_argument("--first-episode", type=int, default=0, help="write episodes first..first+N-1 of the seed list (sharding)")
    p.add_argument("--resume", action="store_true", help="continue an existing store from attrs n_episodes_done")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    S, T, N = a.size, a.steps, a.episodes * (a.steps + 1)
    # zstd-5: 3.5 MB per 1,001-frame episode, 0.13 s to write; zstd-9 was 2.9 MB but 3.9 s, which made the single
    # writer the bottleneck (0.25 episodes/s) and let finished episodes pile up in RAM until the OOM killer struck
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    start = 0
    pol_kw = dict(turn_thr=a.turn_thr, fwd_thr=a.fwd_thr, noise_noop=not a.noise_no_noop)
    if a.resume and os.path.exists(a.out):
        root = zarr.open_group(a.out, mode="a"); epg = root["episode"]
        start = int(root.attrs.get("n_episodes_done", 0))
        assert root["rgb"].shape[0] == N, "resume: different --episodes"
        assert root.attrs.get("policy") == pol_kw and root.attrs.get("noise") == a.noise, "resume: different policy"
        root.attrs["complete"] = False
        print(json.dumps(dict(resume_from=start)), flush=True)
    else:
        root = zarr.open_group(a.out, mode="w")
        root.create_dataset("rgb", shape=(N, 64, 64, 3), chunks=(a.rgb_chunk or T + 1, 64, 64, 3), dtype="u1", compressor=comp)
        root.create_dataset("action", shape=(N, 6), chunks=(65536, 6), dtype="f4")
        root.create_dataset("reward", shape=(N,), chunks=(65536,), dtype="f4")
        K = {9: 3, 11: 4, 13: 5, 15: 6}[S]
        shapes = dict(agent_pos=(2,), agent_dir=(2,), targets_pos=(K, 2), targets_vec=(K, 2), target_pos=(2,), target_vec=(2,), target_color=(3,))
        for k, sh in shapes.items():
            root.create_dataset(k, shape=(N,) + sh, chunks=(65536,) + sh, dtype="f4")
        ends = (np.arange(1, a.episodes + 1) * (T + 1)).astype(np.int64)
        root.create_dataset("episode_ends", data=ends)
        epg = root.create_group("episode")
        epg.create_dataset("maze_layout", shape=(a.episodes, S, S), dtype="u1")
        epg.create_dataset("seed", shape=(a.episodes,), dtype="i8")
        epg.create_dataset("on_free_frac", shape=(a.episodes,), dtype="f4")
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            commit = None
        root.attrs.update(source="memory_maze 1.0.3", maze_size=S, n_targets=K, steps=T, noise=a.noise, master_seed=a.seed,
                          policy=pol_kw, first_episode=a.first_episode,
                          frame_action_alignment="frame t is the observation before action[t]; action[t] produces frame t+1",
                          actions=list(ACTIONS), privileged_keys=PRIV + ["reward", "episode/maze_layout"],
                          control_freq_hz=4.0, git_commit=commit, complete=False, n_episodes_done=0)
    seeds = [a.seed * 10 ** 6 + a.first_episode + e for e in range(start, a.episodes)]
    t0 = time.time(); done = start; bad = []
    # workers leak ~20 MB per episode (2 GB each after ~90 episodes): recycle them every 10 episodes
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        def bounded(window=2 * a.workers):                                 # at most `window` episodes in flight / in RAM
            pending = deque()
            for s in seeds:
                pending.append(pool.apply_async(run_episode, ((S, s, T, a.noise, pol_kw),)))
                if len(pending) >= window:
                    yield pending.popleft().get()
            while pending:
                yield pending.popleft().get()

        for seed, ep, lay, onf in bounded():
            e = seed - a.seed * 10 ** 6 - a.first_episode; s0 = e * (T + 1); sl = slice(s0, s0 + T + 1)
            for k, v in ep.items():
                root[k][sl] = v
            epg["maze_layout"][e] = lay; epg["seed"][e] = seed; epg["on_free_frac"][e] = onf
            if onf < 0.99:
                bad.append((e, onf))
            done += 1
            if done % 50 == 0 or done == a.episodes:
                root.attrs["n_episodes_done"] = done
                print(json.dumps(dict(done=done, of=a.episodes, s=round(time.time() - t0), eps_per_s=round((done - start) / (time.time() - t0), 2),
                                      low_on_free=len(bad))), flush=True)
    root.attrs.update(complete=True, n_episodes_done=done, low_on_free_episodes=bad[:50])


if __name__ == "__main__":
    sys.exit(main())
