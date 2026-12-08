"""Tests from the reward-entropy label, started at the dip in g (user, 2026-11-19; docs/TRIPLETLOSS_TESTS.md §2.3c).

1. Find: each run of frames with label = H[p_ctx(r)] - H[p_z(r)] > --fire bits (scripts/reward_entropy_label_sg.py).
2. Start: the dip in g just before the run = the last frame before the run's first flag where g's per-frame score
   (max over its 16 predictions) is < --dip; searched within --search frames. The test starts AT that frame; the
   memory z is read at the frame before it (t_q = dip - 1).
3. End: 16 frames after the run's last flagged frame.
g's per-frame score is recomputed here for all 800 label episodes from the saved g checkpoint (g trained on 640 of
them; it is only a test finder). Writes outputs/reward_entropy_sg/tests.json (pool) and g_traces.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import zarr
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
H, K = 16, 8
p = argparse.ArgumentParser()
p.add_argument("--fire", type=float, default=0.1, help="entropy-label threshold, bits")
p.add_argument("--dip", type=float, default=0.1, help="g score below this = dip")
p.add_argument("--search", type=int, default=8, help="look this many frames back for the dip")
p.add_argument("--g", default="outputs/error_classifier_sg/g_delta_p75_max_fire0.5_cal.pt")
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="outputs/reward_entropy_sg")
a = p.parse_args()
dev = torch.device(a.device)
out = ROOT / a.out

c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = c["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
act = c["action"][:].astype(np.float32); phase = st["phase"][:]
lab = np.load(out / "label.npz")
eps = np.unique(lab["ep"])


class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                                   nn.SiLU(), nn.Flatten(), nn.Linear(64 * 16, 256))
        self.head = nn.Sequential(nn.Linear(8 * 256 + 23 * 3, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
                                  nn.Linear(512, H))

    def forward(self, x, a_):
        f = self.frame(x.flatten(0, 1)).reshape(x.shape[0], -1)
        return self.head(torch.cat([f, a_.flatten(1)], 1))


g = G().to(dev); g.load_state_dict(torch.load(ROOT / a.g, map_location=dev)); g.eval()
d = np.load(ROOT / "outputs/error_classifier_sg/ctx_errors.npz")
g_tr, lab_tr = {}, {}
with torch.no_grad():
    for e in eps:
        L = int(ends[e] - st0[e])
        s = d["start"][d["ep"] == e]                                       # chunk starts (first target frame)
        gs = st0[e] + s
        X = torch.from_numpy(np.stack([c["latents"][q - K:q].astype(np.float32) for q in gs])).to(dev)
        A = torch.from_numpy(act[gs[:, None] + np.arange(-K, H - 1)[None]]).to(dev)
        P = torch.sigmoid(g(X, A)).cpu().numpy()
        v = np.full(L, -np.inf)
        np.maximum.at(v, (s[:, None] + np.arange(H)[None]).ravel().clip(max=L - 1), P.ravel())
        v[~np.isfinite(v)] = np.nan
        v[L - 2:] = np.nan                                                 # end-of-episode artefact (as in training)
        g_tr[int(e)] = v
        m = lab["ep"] == e
        w = np.full(L, np.nan); w[lab["f"][m]] = lab["label"][m]
        lab_tr[int(e)] = w

on = np.zeros(len(phase), bool)
on[np.flatnonzero(np.diff(np.r_[0, (phase == 4).astype(np.int8)]) == 1)] = True     # privileged, reporting only
tests, no_dip, dip_minus_o = [], 0, []
for e in eps:
    e = int(e); w = lab_tr[e]; gv = g_tr[e]; L = len(w)
    f = np.flatnonzero(np.nan_to_num(w, nan=0) > a.fire)
    if not len(f):
        continue
    br = np.flatnonzero(np.diff(f) > 1)
    for r0, r1 in zip(f[np.r_[0, br + 1]], f[np.r_[br, len(f) - 1]]):
        back = np.arange(r0 - 1, max(r0 - 1 - a.search, -1), -1)          # r0-1, r0-2, ...
        dips = [k for k in back if np.isfinite(gv[k]) and gv[k] < a.dip]
        if not dips:
            no_dip += 1
            continue
        dip = int(dips[0])
        o = [k for k in range(r0 - 1, max(r0 - 13, -1), -1) if on[st0[e] + k]]
        if o:
            dip_minus_o.append(dip - o[0])
        tests.append(dict(ep=e, start=dip, flag_start=int(r0), flag_end=int(r1), end=min(int(r1) + H, L - 1),
                          t_q=dip - 1, g_at_dip=float(gv[dip]), label=float(np.nanmax(w[r0:r1 + 1]))))
res = dict(fire_bits=a.fire, dip_below=a.dip, runs=len(tests) + no_dip, tests=len(tests), runs_without_dip=no_dip,
           dip_minus_lift_action_frame=dict(zip(*[x.tolist() for x in np.unique(dip_minus_o, return_counts=True)])),
           flag_start_minus_dip=dict(zip(*[x.tolist() for x in np.unique([t["flag_start"] - t["start"] for t in tests],
                                                                          return_counts=True)])))
json.dump(tests, open(out / "tests.json", "w"), indent=1)
json.dump({str(k): {"g": [None if not np.isfinite(x) else float(x) for x in v]} for k, v in g_tr.items()},
          open(out / "g_traces.json", "w"))
json.dump(res, open(out / "tests_metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
