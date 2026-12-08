"""Forward reward classifier on frozen SMT memory (user 2026-11-19): an MLP f(z_t, o_t, a_t) -> r_{t+1}.

  z_t   frozen teacher memory after frame t (smt_z/<run> cached in the latent cache; teacher over frames 0..t)
  o_t   SD3 latent of frame t (standardised with the SMT's own statistics, 1,024 numbers)
  a_t   action taken at frame t (3 bits)
  r_t+1 per-frame ball reward of the next frame (cache `reward`: 1 iff the ball is visible under a lifted cup)

Trained with plain BCE on every frame t of training episodes 0..--split-1 of the sg04s store; held out: episodes
--split..7199 (seen by the SMT, not by this MLP) and eval v2 (new episodes, 0-8 swaps, seen / unseen orders).
Reported on held-out training episodes: accuracy on all frames, and on lift-onset frames (a_t is a lift and a_{t-1}
is not; the cup is still down at t, so r_{t+1} can only come from z), split by whether the episode's opening lift
showed the ball (start_shown; hidden starts make the first end lift partly a coin toss). On eval v2: z_L from the
teacher over the context + branch frame 0 (= the last context frame), o_L = that frame, a_L = lift cup s; exact find
(all 3 cups right), argmax cup, per-question accuracy by swap count. --onset-only trains on lift-onset frames only.

    pixi run python scripts/reward_mlp_probe.py --run logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402


def onsets(act, starts, ends):
    lift = act.any(1)
    prev = np.r_[False, lift[:-1]]
    prev[starts] = False
    on = lift & ~prev
    last = np.zeros(len(act), bool)
    last[ends - 1] = True
    return on, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", type=int, default=6200)
    p.add_argument("--onset-only", action="store_true")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-from-cache", action="store_true", help="eval v2 memory = smt_z/<run> of the eval cache at the "
                   "last context frame (for carried codes, e.g. scripts/ball_post_updater_sg.py cache), not the "
                   "teacher of final.pt (2026-12-04)")
    a = p.parse_args()
    dev = torch.device(a.device)
    run = ROOT / a.run
    m, _ = smt_from_checkpoint(run / "final.pt", map_location=a.device)
    m = m.to(dev)
    key = f"smt_z/{run.name}"

    z = zarr.open(str(ROOT / "data/shellgame_train04s.zarr"), "r")
    c = zarr.open(str(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"), "r")
    ends = c["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    act = c["action"][:]
    on, last = onsets(act, starts, ends)
    rew = c["reward"][:]
    ep_of = np.repeat(np.arange(len(ends)), ends - starts)
    shown = z["start_shown"][:][ep_of]
    tgt = np.r_[rew[1:], 0]                                                  # r_{t+1}
    ok = ~last                                                               # t+1 must be in the same episode
    with torch.no_grad():
        Z = torch.from_numpy(c[key][:]).to(dev).half()
        O = m.norm_latent(torch.from_numpy(c["latents"][:]).to(dev)).half()
        A = torch.from_numpy(act.astype(np.float32)).to(dev).half()
    Y = torch.from_numpy(tgt.astype(np.float32)).to(dev)
    tr = np.flatnonzero(ok & (ep_of < a.split) & (on if a.onset_only else True))
    te = np.flatnonzero(ok & (ep_of >= a.split))

    def feats(i):
        return torch.cat([Z[i], O[i], A[i]], 1).float()

    mu = feats(torch.from_numpy(tr[::20]).to(dev)).mean(0)
    sd = feats(torch.from_numpy(tr[::20]).to(dev)).std(0) + 1e-4
    H = a.hidden
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1] + O.shape[1] + A.shape[1], H), torch.nn.SiLU(),
                              torch.nn.Linear(H, H), torch.nn.SiLU(), torch.nn.Linear(H, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    trt = torch.from_numpy(tr).to(dev)
    g = torch.Generator(dev).manual_seed(0)
    for s in range(a.steps):
        i = trt[torch.randint(0, len(trt), (a.batch,), device=dev, generator=g)]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net((feats(i) - mu) / sd).squeeze(-1), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 1000 == 0:
            print(f"step {s} loss {loss.item():.4f}", flush=True)
    net.eval()

    @torch.no_grad()
    def predict(idx):
        out = []
        for k in range(0, len(idx), 65536):
            ii = torch.from_numpy(idx[k:k + 65536]).to(dev)
            out.append(torch.sigmoid(net((feats(ii) - mu) / sd).squeeze(-1)).cpu())
        return torch.cat(out).numpy()

    res = {}
    pt = predict(te)
    yt = tgt[te] > 0.5
    res["heldout_all_frames_acc"] = float(((pt > 0.5) == yt).mean())
    res["heldout_all_frames_always0"] = float((~yt).mean())
    end_on = on & (z["phase"][:] == z.attrs["phases"]["end_lift"])
    for name, sel in (("start shown", shown == 1), ("start hidden", shown == 0)):
        idx = np.flatnonzero(ok & (ep_of >= a.split) & end_on & sel)
        pp, yy = predict(idx), tgt[idx] > 0.5
        res[f"heldout_end_lift_onsets_{name}"] = dict(n=int(len(idx)), acc=float(((pp > 0.5) == yy).mean()),
                                                     always0=float((~yy).mean()), p_ball=float(pp[yy].mean()),
                                                     p_empty=float(pp[~yy].mean()))
    print(json.dumps(res, indent=1), flush=True)

    # eval v2: one question per cup, from the teacher z after branch frame 0
    gv = zarr.open(str(ROOT / "data/shellgame_eval_v2.zarr"), "r")
    cv = zarr.open(str(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr"), "r")
    ev_ends = gv["episode_ends"][:]
    ev_starts = np.r_[0, ev_ends[:-1]]
    from plot_axes import sg_seen_sequences
    seen = sg_seen_sequences()
    rows = []
    with torch.no_grad():
        for e in np.flatnonzero(gv["n_swaps"][:] <= 8):
            s0, L = int(ev_starts[e]), int(gv["context_len"][e])
            lat = torch.from_numpy(cv["latents"][s0:s0 + L].astype(np.float32)).to(dev)
            ac = torch.from_numpy(gv["action"][s0:s0 + L].astype(np.float32)).to(dev)
            x = m.norm_latent(torch.cat([lat, lat[-1:]]))[None]                     # frames 0..L
            aa = m.norm_action(torch.cat([ac, torch.zeros_like(ac[:1])]))[None]
            if a.eval_from_cache:
                zL = torch.from_numpy(cv[key][s0 + L - 1].astype(np.float32)).to(dev)
            else:
                zL = m.teacher_z(x, m.incoming(aa), torch.tensor([[L]], device=dev), window=max(m.window, L + 1))[0, 0]
            lifts = torch.from_numpy(gv["branches/action"][e, :, 0].astype(np.float32)).to(dev)
            f = torch.cat([zL[None].expand(3, -1).half().float(), x[0, L][None].expand(3, -1).half().float(), lifts], 1)
            pr = torch.sigmoid(net((f - mu) / sd).squeeze(-1)).cpu().numpy()
            here = gv["branches/ball_here"][e]
            rows.append(dict(ep=int(e), n=int(gv["n_swaps"][e]), seen=bool(seen[int(e)]),
                             exact=bool(((pr > 0.5) == here).all()), argmax=bool(here[pr.argmax()]),
                             qacc=float(((pr > 0.5) == here).mean())))
    d = pd.DataFrame(rows)
    d["group"] = np.where(d.n <= 3, "0-3", np.where(d.n == 4, np.where(d.seen, "4 seen", "4 unseen"), d.n.astype(str)))
    summ = d.groupby("group", sort=False).agg(n=("exact", "size"), exact=("exact", "mean"), argmax=("argmax", "mean"),
                                              question_acc=("qacc", "mean")).reset_index()
    print(summ.to_string(index=False), flush=True)
    out = run / ("reward_mlp_probe_onset" if a.onset_only else "reward_mlp_probe")
    out.mkdir(exist_ok=True)
    (out / "heldout.json").write_text(json.dumps(res, indent=1) + "\n")
    summ.to_csv(out / "eval_v2_summary.csv", index=False)
    d.to_csv(out / "eval_v2_per_episode.csv", index=False)


if __name__ == "__main__":
    main()
