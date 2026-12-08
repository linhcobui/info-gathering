"""DMT targets from an annealed Gaussian memory (2026-12-02): b*_t = the top-k principal components of the belief centre
mu_t of a rate-annealing checkpoint in noise-normalised units (mu_u / rms_t sigma_u, i.e. signal-to-noise space, where
the information lives), z-scored, written into the train cache as smt_z/<name> (N, k) float16 for
scripts/ball_post_updater_sg.py --target-key. Label-free (no state label is read). The per-dimension channel
information 0.5 log(1 + Var_t(mu_u) / mean_t sigma_u^2) is reported for reference.

    pixi run python scripts/rate_bstar_from_ckpt.py --ckpt logdir/smt_sd3/ra_m1_gkl_s0/stage_13.pt --name ra_gkl13_bstar8
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, zarr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rate_probe_common import TRAIN_CACHE, load_ckpt, logvar_every_frame, memory_every_frame  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--name", required=True); p.add_argument("--k", type=int, default=8)
p.add_argument("--device", default="cuda:0")
p.add_argument("--cache", default=TRAIN_CACHE, help="cache the checkpoint's teacher runs over and the target is written "
               "into (default: the shell-game train cache; OGBar: data/cache/ogbar_v5_k5_sd3_64px.zarr)")
p.add_argument("--raw", action="store_true", help="write the deterministic belief centre mu itself (N, 512): no sigma, "
               "no principal components, no z-scoring (user, 2026-12-04)")
a = p.parse_args()
dev = torch.device(a.device)
m, ck, meta = load_ckpt(ROOT / a.ckpt, dev)
c = zarr.open_group(str(ROOT / a.cache), mode="r")
ends = c["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
lat = torch.from_numpy(c["latents"][:]).to(dev); act = torch.from_numpy(c["action"][:].astype(np.float32)).to(dev)
MU = memory_every_frame(m, lat, act, starts, lengths, dev).float()
LV = logvar_every_frame(m, lat, act, starts, lengths, dev).float() if m.gauss else torch.zeros_like(MU)   # det: unit noise
info = 0.5 * torch.log1p(MU.var(0) / LV.exp().mean(0))
S = (MU - MU.mean(0)) / LV.exp().mean(0).sqrt()                     # signal-to-noise units per dimension
sub = S[torch.randperm(len(S), device=dev)[:100000]]
U, sv, V = torch.linalg.svd(sub, full_matrices=False)
ev = sv ** 2 / (sv ** 2).sum()
dims = torch.arange(a.k)
B = S @ V[:a.k].T
B = (B - B.mean(0)) / B.std(0).clamp(min=1e-8)
print("channel info total (nats, per-dim sum)", round(float(info.sum()), 3), "| SNR-space variance explained by the top",
      a.k, "PCs:", round(float(ev[:a.k].sum()), 3), [round(float(x), 3) for x in ev[:a.k]], flush=True)
if a.raw:
    B = MU
w = zarr.open_group(str(ROOT / a.cache), mode="a")
arr = w.create_dataset(f"smt_z/{a.name}", data=B.cpu().numpy().astype(np.float16), chunks=(65536, B.shape[1]), overwrite=True)
arr.attrs.update(dict(ckpt=a.ckpt, k=int(B.shape[1]), raw=a.raw, explained=ev[:a.k].tolist(), info_total=float(info.sum()),
                      definition=__doc__))
print(f"wrote smt_z/{a.name} {tuple(B.shape)}", flush=True)
