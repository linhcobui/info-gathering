"""Run a trained DreamerV3 world model (r2dreamer) over whole Memory Maze episodes (posterior, real frames, zero
state at step 0) and cache its per-frame memory state for the offline probe (scripts/memmaze_probe.py).

    pixi run python scripts/memmaze_dreamer_reps.py --checkpoint <run>/wm_step150000.pt \
        --store data/memmaze9_off_train.zarr --episodes 1000 --out data/cache/mm9_dreamer_s150k_train.zarr
    pixi run python scripts/memmaze_dreamer_reps.py --checkpoint ... --store data/memmaze9_off_eval.zarr \
        --out data/cache/mm9_dreamer_s150k_eval.zarr
    pixi run python scripts/memmaze_probe.py --store data/cache/mm9_dreamer_s150k_train.zarr \
        --eval-store data/cache/mm9_dreamer_s150k_eval.zarr --rep key:deter

The output zarr is a self-contained probe store: deter (N, 2048) float16 = h_t, the recurrent state after seeing frame t
(the paper probes the model's 2048-d state), stoch (N, S*K) float16, plus agent_pos, agent_dir, targets_vec,
episode_ends, episode/maze_layout copied from the source store for the chosen episodes. --episodes N takes the first
N episodes (the probe's training set; 0 = all).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_shellgame import load_model  # noqa: E402

COPY = ["agent_pos", "agent_dir", "targets_vec"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--store", required=True)
    p.add_argument("--out", required=True); p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--batch-eps", type=int, default=8)   # 32 x 1001 frames overflow int32 indexing in the CNN
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    g = zarr.open_group(a.store, "r")
    ends = g["episode_ends"][:]; starts = np.r_[0, ends[:-1]]
    E = len(ends) if a.episodes <= 0 else min(a.episodes, len(ends))
    lengths = (ends - starts)[:E]; T = int(lengths.max()); N = int(lengths.sum())
    model, _, _ = load_model(str(a.checkpoint), a.device, action_dim=int(g["action"].shape[1]))
    out = zarr.open_group(a.out, mode="w")
    out.create_dataset("episode_ends", data=np.cumsum(lengths).astype(np.int64))
    out.create_group("episode").create_dataset("maze_layout", data=g["episode/maze_layout"][:E])
    for k in COPY:
        out.create_dataset(k, data=g[k][:N].astype(np.float32))
    out.attrs.update(checkpoint=str(a.checkpoint), source_store=str(a.store), episodes=int(E), complete=False)
    o0 = 0
    for b0 in range(0, E, a.batch_eps):
        eps = range(b0, min(b0 + a.batch_eps, E)); B = len(eps)
        img = np.zeros((B, T, 64, 64, 3), np.uint8); prev = np.zeros((B, T, g["action"].shape[1]), np.float32)
        first = np.zeros((B, T), bool); first[:, 0] = True
        for i, e in enumerate(eps):
            s, n = int(starts[e]), int(lengths[e])
            img[i, :n] = g["rgb"][s:s + n]
            prev[i, 1:n] = g["action"][s:s + n - 1]                       # action[t-1] leads into frame t
        with torch.no_grad():
            post = model.observe({"image": torch.from_numpy(img).to(a.device),
                                  "prev_action": torch.from_numpy(prev).to(a.device),
                                  "is_first": torch.from_numpy(first).to(a.device)})
        deter = post["deter"].float().cpu().numpy().astype(np.float16)
        stoch = post["stoch"].float().reshape(B, T, -1).cpu().numpy().astype(np.float16)
        if "deter" not in out:
            out.create_dataset("deter", shape=(N, deter.shape[-1]), chunks=(65536, deter.shape[-1]), dtype="f2")
            out.create_dataset("stoch", shape=(N, stoch.shape[-1]), chunks=(65536, stoch.shape[-1]), dtype="f2")
        for i, e in enumerate(eps):
            n = int(lengths[e])
            out["deter"][o0:o0 + n] = deter[i, :n]; out["stoch"][o0:o0 + n] = stoch[i, :n]
            o0 += n
        print(f"{min(b0 + B, E)}/{E} episodes", flush=True)
    out.attrs["complete"] = True


if __name__ == "__main__":
    main()
