"""Memory Maze offline probing benchmark (Pasukonis et al. 2022, Sec. 3.3 + Table E.3) on our stores.

    pixi run python scripts/memmaze_probe.py --store data/memmaze9_train.zarr --eval-store data/memmaze9_eval.zarr \
        --rep frame --cache data/cache/memmaze9_train_sd3_64px.zarr --eval-cache data/cache/memmaze9_eval_sd3_64px.zarr

Protocol (as in the paper):
- A frozen per-frame representation r_t (no gradient into it) is concatenated with the agent's position (2) and heading
  unit vector (2) and fed to an MLP probe: 4 hidden layers x 1024 units, LayerNorm (eps 1e-3) + ELU after each; Adam
  lr 3e-4, eps 1e-5.
- Walls: target = the episode's maze_layout (S x S, binary), BCE; score = per-tile accuracy (%).
  Objects: target = targets_vec (K x 2, agent-centric, grid units), MSE; score = squared distance summed over x, y,
  averaged over the K objects (this convention gives the paper's Constant baseline ~24 on 9x9).
- Score = mean over the SECOND HALF of each evaluation episode (steps 500-1000), so perfect memory can reach 100 % / 0.
Representations (--rep):
  const   r_t = nothing (the probe sees only position + heading) -> close to the paper's Constant row
  frame   r_t = SD3-VAE latent of frame t, flattened (16 x 8 x 8 = 1024): no memory, = the paper's "VAE (no memory)"
  zarr:<path>:<key>   any cached per-frame representation aligned with the store's frames (e.g. a WM's carried b)
  key:<key>   a representation stored inside each store (train and eval read their own), e.g. key:deter for the
              self-contained stores written by scripts/memmaze_dreamer_reps.py
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import zarr


def load(store, rep, cache):
    r = zarr.open_group(store, "r")
    ends = r["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    ep_of = np.repeat(np.arange(len(ends)), ends - starts)
    t_of = np.arange(ends[-1]) - starts[ep_of]
    pos, d = r["agent_pos"][:], r["agent_dir"][:]
    lay = r["episode/maze_layout"][:].astype(np.float32)
    tv = r["targets_vec"][:]
    if rep == "const":
        x = np.zeros((len(pos), 0), np.float32)
    elif rep == "frame":
        x = zarr.open_group(cache, "r")["latents"][:].reshape(len(pos), -1).astype(np.float32)
    elif rep.startswith("key:"):                                     # a key inside each store itself (train / eval)
        x = r[rep[4:]][:].reshape(len(pos), -1).astype(np.float32)
    elif rep.startswith("zarr:"):
        _, path, key = rep.split(":", 2)
        x = zarr.open_group(path, "r")[key][:].reshape(len(pos), -1).astype(np.float32)
    else:
        raise ValueError(rep)
    return dict(x=x, pd=np.concatenate([pos, d], 1).astype(np.float32), ep=ep_of, t=t_of, lay=lay, tv=tv.astype(np.float32),
                T=int(ends[0] - 1))


class Probe(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        layers = []
        for i in range(4):
            layers += [nn.Linear(din if i == 0 else 1024, 1024), nn.LayerNorm(1024, eps=1e-3), nn.ELU()]
        self.net = nn.Sequential(*layers, nn.Linear(1024, dout))

    def forward(self, x):
        return self.net(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True); p.add_argument("--cache")
    p.add_argument("--eval-store", required=True); p.add_argument("--eval-cache")
    p.add_argument("--rep", default="frame")
    p.add_argument("--target", default="both", choices=["walls", "objects", "both"])
    p.add_argument("--steps", type=int, default=20000); p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--device", default="cuda:0"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="json with the scores")
    a = p.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tr, ev = load(a.store, a.rep, a.cache), load(a.eval_store, a.rep, a.eval_cache)
    # standardise r_t with training statistics (the probe is scale sensitive; position/heading left raw)
    if tr["x"].shape[1]:
        mu, sd = tr["x"].mean(0), tr["x"].std(0) + 1e-6
        tr["x"], ev["x"] = (tr["x"] - mu) / sd, (ev["x"] - mu) / sd
    res = {}
    for target in (["walls", "objects"] if a.target == "both" else [a.target]):
        S, K = tr["lay"].shape[1], tr["tv"].shape[1]
        dout = S * S if target == "walls" else K * 2
        net = Probe(tr["x"].shape[1] + 4, dout).to(a.device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

        def batch(D, idx):
            xin = torch.from_numpy(np.concatenate([D["x"][idx], D["pd"][idx]], 1)).to(a.device)
            y = D["lay"][D["ep"][idx]].reshape(len(idx), -1) if target == "walls" else D["tv"][idx].reshape(len(idx), -1)
            return xin, torch.from_numpy(y).to(a.device)

        for step in range(a.steps):
            xin, y = batch(tr, rng.integers(0, len(tr["x"]), a.batch))
            out = net(xin)
            loss = nn.functional.binary_cross_entropy_with_logits(out, y) if target == "walls" else ((out - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 2000 == 0:
                print(json.dumps(dict(target=target, step=step, loss=round(loss.item(), 4))), flush=True)
        net.eval(); scores = []
        idx_all = np.where(ev["t"] >= ev["T"] // 2)[0]                       # second half of every eval episode
        with torch.no_grad():
            for s in range(0, len(idx_all), 8192):
                xin, y = batch(ev, idx_all[s:s + 8192]); out = net(xin)
                if target == "walls":
                    scores.append(((out > 0).float() == y).float().mean(1).cpu().numpy() * 100)
                else:
                    scores.append(((out - y) ** 2).reshape(len(y), K, 2).sum(2).mean(1).cpu().numpy())
        res[target] = float(np.concatenate(scores).mean())
        print(json.dumps(dict(target=target, rep=a.rep, score=round(res[target], 3),
                              unit="tile accuracy %" if target == "walls" else "MSE (sum over x,y; mean over objects)")), flush=True)
    if a.out:
        json.dump(dict(rep=a.rep, store=a.store, eval_store=a.eval_store, steps=a.steps, **res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
