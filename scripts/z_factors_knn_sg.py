"""What organises the SMT memory z at static frames (docs/TRIPLETLOSS_TESTS.md 10.1): 10-NN accuracy (neighbours from other
episodes, cosine, full z) for the current ball cup, the start ball cup, swaps done, lifts done, phase, time bin, and a
linear ball readout on held-out episodes. Same 150 episodes / static frames as scripts/tsne_triplet_static_sg.py."""
import json, numpy as np, torch, zarr, sys
sys.path.insert(0, "src")
from world_model.models.smt_sd3.model import smt_from_checkpoint
eps = json.load(open("figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
st = zarr.open_group("data/shellgame_train04s.zarr", mode="r"); ca = zarr.open_group("data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
rows = []
for ep in eps:
    sl = slice(int(s0[ep]), int(ends[ep])); rgb = st["rgb"][sl].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]; ph = st["phase"][sl]; act = st["action"][sl]; bs = st["ball_slot"][sl]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    ts = np.flatnonzero((d < 0.05) & (np.arange(len(ph)) > moved))
    # swaps completed by t: count frames t' < t that end a 6-frame swap block (phase 3 frames / 6)
    swaps_done = np.cumsum(ph == 3) // 6
    lift_start = np.r_[False, (act[1:] != act[:-1]).any(1)] & act.any(1) & (ph == 4)
    lifts_done = np.cumsum(lift_start)
    for t in ts:
        rows.append(dict(ep=ep, t=int(t), ball=int(bs[t]), ball_start=int(st["ball_start"][ep]), swaps=int(swaps_done[t]),
                         lifts=int(lifts_done[t]), phase=int(ph[t]), tbin=int(t // 8), nsw=int(st["n_swaps"][ep])))
E = np.array([r["ep"] for r in rows])
res = {}
for run in ["sg04s_smt_reward_unif0p1_s0", "sg04s_smt_rewardtrip_unif0p1_s0"]:
    m = smt_from_checkpoint(f"logdir/smt_sd3/{run}/final.pt")[0].cuda()
    Z = []
    for ep in eps:
        sl = slice(int(s0[ep]), int(ends[ep]))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = m.memory_all_frames(torch.from_numpy(ca["latents"][sl]).cuda(), torch.from_numpy(st["action"][sl].astype(np.float32)).cuda())
        z = torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy()
        Z.append(z[[r["t"] for r in rows if r["ep"] == ep]])
    Z = np.concatenate(Z); m.cpu()
    sim = Z @ Z.T; sim[E[:, None] == E[None, :]] = -np.inf
    nn_ = np.argpartition(-sim, 10, axis=1)[:, :10]
    out = {}
    for key in ["ball", "ball_start", "swaps", "lifts", "phase", "tbin", "nsw"]:
        y = np.array([r[key] for r in rows]); k = y.max() + 1
        pred = np.array([np.bincount(y[r], minlength=k).argmax() for r in nn_])
        chance = np.bincount(y).max() / len(y)
        out[key] = (round(float((pred == y).mean()), 3), round(float(chance), 3))
    # linear readout of ball (held-out episodes) vs MLP-free
    from sklearn.linear_model import LogisticRegression
    yb = np.array([r["ball"] for r in rows]); tr = np.isin(E, eps[:100])
    lin = LogisticRegression(max_iter=3000, C=1.0).fit(Z[tr], yb[tr]).score(Z[~tr], yb[~tr])
    out["ball_linear_heldout_eps"] = round(float(lin), 3)
    res[run] = out
    print(run, out, flush=True)
