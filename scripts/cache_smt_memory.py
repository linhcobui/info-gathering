"""P_SMT: write the frozen SMT teacher's memory z_t for every frame of an SD3 latent cache, into that cache's zarr.

    pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/sg04s_smt_s0 \
        --cache data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr

z_t = teacher over frames 0..t of t's episode only (never later frames), one 512-d token, stored as
smt_z/<run name> (N, d) float16, row-aligned with `latents`. A prefix longer than the training window is encoded whole
(rotary is relative; counted in the attrs as `frames_beyond_train_window`). The attrs record the run, checkpoint, step
and git commit. After writing, --check random frames are recomputed one prefix at a time and compared.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--cache", nargs="+", required=True)
    p.add_argument("--key", default=None, help="array name (default smt_z/<run name>)")
    p.add_argument("--episodes-per-batch", type=int, default=64)
    p.add_argument("--ends-per-call", type=int, default=4, help="window ends per teacher call (x episodes per batch)")
    p.add_argument("--check", type=int, default=64)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    dev = torch.device(a.device)
    run = ROOT / a.run
    model, ck = smt_from_checkpoint(run / a.checkpoint)
    model = model.to(dev)
    key = a.key or f"smt_z/{run.name}"
    d = model.cfg["d_model"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    for cache in a.cache:
        g = zarr.open_group(str(ROOT / cache), mode="a")
        ends = g["episode_ends"][:].astype(np.int64)
        starts = np.r_[0, ends[:-1]]
        lengths = ends - starts
        N = int(ends[-1])
        if key in g and not a.overwrite:
            sys.exit(f"{cache}/{key} exists (pass --overwrite)")
        lat_all = torch.from_numpy(g["latents"][:])
        act_all = torch.from_numpy(g["action"][:].astype(np.float32))
        Z = np.zeros((N, d), np.float16)
        order = np.argsort(lengths)                        # similar lengths together: less padding per batch
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for i in range(0, len(order), a.episodes_per_batch):
                eps = order[i:i + a.episodes_per_batch]
                T = int(lengths[eps].max())
                W = max(model.window, T)
                idx = starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])
                x = model.norm_latent(lat_all[torch.from_numpy(idx)].to(dev))
                prev = model.incoming(model.norm_action(act_all[torch.from_numpy(idx)].to(dev)))
                ne = a.ends_per_call
                for s in range(0, T, ne):                  # window ends s .. s+ne-1, all episodes of the batch
                    e = torch.arange(s, min(T, s + ne), device=dev)[None].expand(len(eps), -1)
                    z = model.teacher_z(x, prev, e, window=W).float().cpu().numpy()   # (b, n, d)
                    for r, ep in enumerate(eps):
                        n = max(0, min(int(lengths[ep]), s + ne) - s)
                        Z[starts[ep] + s:starts[ep] + s + n] = z[r, :n]
                print(f"{cache}: {min(i + a.episodes_per_batch, len(order))}/{len(order)} episodes", flush=True)
        arr = g.create_dataset(key, data=Z, chunks=(65536, d), overwrite=True)
        arr.attrs.update(dict(run=str(a.run), checkpoint=a.checkpoint, step=int(ck["step"]), git_commit=commit,
                              d=d, train_window=model.window, train_cache=ck["config"]["data"]["cache"],
                              frames_beyond_train_window=int(np.maximum(lengths - model.window, 0).sum()),
                              definition="z_t = SMT teacher over frames 0..t of the episode (one token, rms-normed)"))
        # check: random frames recomputed from their own prefix only, at the training window when it fits
        rs = np.random.default_rng(0)
        worst = 0.0
        for f in rs.choice(N, min(a.check, N), replace=False):
            ep = int(np.searchsorted(ends, f, side="right"))
            t = int(f - starts[ep])
            sl = slice(starts[ep], starts[ep] + t + 1)
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                x = model.norm_latent(lat_all[sl].to(dev))[None]
                prev = model.incoming(model.norm_action(act_all[sl].to(dev))[None])
                z = model.teacher_z(x, prev, torch.tensor([[t]], device=dev), window=max(model.window, t + 1))[0, 0]
            worst = max(worst, float((z.float().cpu() - torch.from_numpy(Z[f]).float()).abs().max()))
        arr.attrs["check_max_abs_diff"] = worst
        print(f"{cache}/{key}: {N:,} x {d}; check on {min(a.check, N)} frames, max |diff| {worst:.4f}", flush=True)


if __name__ == "__main__":
    main()
