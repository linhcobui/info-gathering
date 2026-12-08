"""Reward-entropy label (docs/TRIPLETLOSS_TESTS.md §2.3b), shell game 0-4, on the 800 label episodes.

label(f) = H[p_ctx(r_f)] - H[p_z(r_f)]  (bits)
  p_ctx: window-only reward classifier (scripts/train_window_reward_sg.py, outputs/reward_entropy_sg/p_ctx.npz),
         inputs x_{f-8..f-1}, a_{f-8..f-1}.
  p_z:   P_z->future+reward's reward head one step ahead: tokens [z_{f-1} ; (x_{f-1}, a_{f-1})] -> logit of r_f, with
         z_{f-1} = the SMT teacher over frames 0..f-1. Same last frame and action as p_ctx; the only difference is the
         8-frame window vs the memory z.
Writes outputs/reward_entropy_sg/label.npz, traces.json ({ep: {"g": per-frame label, null where undefined}}, the format
scripts/sample_triplet_tests_sg.py reads) and label_metrics.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--smt", default="logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0/final.pt")
p.add_argument("--fire", type=float, default=0.5, help="bits; for the run statistics only")
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="outputs/reward_entropy_sg")
a = p.parse_args()
dev = torch.device(a.device)
out = ROOT / a.out

c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = c["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
phase = st["phase"][:]; reward = c["reward"][:].astype(np.float32)
pc = np.load(out / "p_ctx.npz")
eps = pc["episodes"]
model, _ = smt_from_checkpoint(ROOT / a.smt)
model = model.to(dev)

H = lambda q: -(q * np.log2(np.clip(q, 1e-9, 1)) + (1 - q) * np.log2(np.clip(1 - q, 1e-9, 1)))
pz_all = {}
with torch.no_grad():
    for e in eps:
        s0, L = st0[e], ends[e] - st0[e]
        lat = torch.from_numpy(c["latents"][s0:s0 + L]).to(dev)
        ac = torch.from_numpy(c["action"][s0:s0 + L].astype(np.float32)).to(dev)
        z = model.memory_all_frames(lat, ac)                                  # (L, d): z_t over frames 0..t
        x = model.norm_latent(lat); an = model.norm_action(ac)
        t = torch.arange(7, L - 1, device=dev)                                # anchors t = f-1 for f = 8 .. L-1
        tok = model.dec_step_in(torch.cat([x[t], an[t]], -1))
        o = model.decoder(torch.stack([z[t], tok], 1))[:, 1:]
        pz_all[int(e)] = torch.sigmoid(model.to_reward(o).squeeze(-1)[:, 0]).float().cpu().numpy()

ep, f, p_ctx = pc["ep"], pc["f"], pc["p"]
p_z = np.array([pz_all[int(e)][ff - 8] for e, ff in zip(ep, f)], np.float32)
lab = H(p_ctx) - H(p_z)
g = st0[ep] + f
y = reward[g]; ph = phase[g]
on = np.zeros(len(phase), bool)
on[np.flatnonzero(np.diff(np.r_[0, (phase == 4).astype(np.int8)]) == 1)] = True
reveal = on[g - 1]                                                           # f = o+1, the cup still down in the input
from sklearn.metrics import roc_auc_score  # noqa: E402
names = {0: "settle", 1: "start lift", 2: "start lower", 3: "swap", 4: "end lift", 5: "end lower", 6: "tail"}
res = dict(n_frames=int(len(lab)), reveal_n=int(reveal.sum()),
           p_z_reveal_acc=float(((p_z[reveal] > 0.5) == y[reveal]).mean()),
           p_ctx_reveal_acc=float(((p_ctx[reveal] > 0.5) == y[reveal]).mean()),
           reveal_majority=float(max(y[reveal].mean(), 1 - y[reveal].mean())),
           p_z_all_acc=float(((p_z > 0.5) == y).mean()),
           auroc_reveal_vs_rest=float(roc_auc_score(reveal, lab)),
           by_phase={}, reveal_label=dict(mean=float(lab[reveal].mean()), H_ctx=float(H(p_ctx[reveal]).mean()),
                                          H_z=float(H(p_z[reveal]).mean())))
for k, nm in names.items():
    m = (ph == k) & ~reveal
    if m.any():
        res["by_phase"][nm] = dict(n=int(m.sum()), label_mean=float(lab[m].mean()),
                                   share_above_fire=float((lab[m] > a.fire).mean()))
res["by_phase"]["REVEAL (o+1)"] = dict(n=int(reveal.sum()), label_mean=float(lab[reveal].mean()),
                                        share_above_fire=float((lab[reveal] > a.fire).mean()))
fl = lab > a.fire
res["fire_bits"] = a.fire
res["flagged_frames"] = int(fl.sum())
res["flag_precision_reveal"] = float(reveal[fl].mean())
res["flag_precision_reveal_or_next2"] = float((on[g - 1] | on[g - 2] | on[g - 3])[fl].mean())
res["reveal_recall"] = float(fl[reveal].mean())
traces = {}
for e in eps:
    m = ep == e
    L = int(ends[e] - st0[e])
    v = [None] * L
    for ff, val in zip(f[m], lab[m]):
        v[int(ff)] = float(val)
    traces[str(int(e))] = {"g": v}
np.savez(out / "label.npz", ep=ep, f=f, p_ctx=p_ctx, p_z=p_z, label=lab.astype(np.float32))
json.dump(traces, open(out / "traces.json", "w"))
json.dump(res, open(out / "label_metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
