"""Shell-game eval v2 read straight from an SMT reward head (P_z->future+reward, train_smt_sd3.py --coef-reward > 0).
No world model, no pixels: the SMT's own binary prediction of "ball visible on the next frame" when a cup is lifted.

Per episode (context = the real frames 0..L-1, as in eval_shellgame_sd3.py) and per cup s:
  memory   teacher: z = teacher over frames 0..L-1 (what the WM was given)
           posterior: z_0 = teacher(frame 0), z_{t+1} = f_post(z_t, x_{t+1}, a_t) chained over the real context
  query    future head over [z ; (x_{L-1}, a_{L-1}) ; (x_L, lift cup s)], x_L = branch frame 0 = the last context frame
           (cups down; equal to within 1/255); the reward logit read at token (x_L, lift s) is the reward of frame L+1,
           the first frame on which the ball could show. p = sigmoid(logit); "ball" iff p >= 0.5.
Scores: exact find (all 3 cups right), per-question accuracy, and argmax-cup accuracy (cup with the highest p = the
ball's cup; chance 1/3), by swap count, with 4 swaps split seen / unseen (train04s sequences).

    pixi run python scripts/eval_shellgame_reward_head.py --run logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --max-swaps 8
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


@torch.no_grad()
def reward_logits(m, lat, act, branch_act, mode):
    """lat (L, C, h, w) raw context latents, act (L, A) raw actions taken at each context frame, branch_act (3, A) the
    lift action of each cup -> logits (3,) of the reward of frame L+1."""
    dev = m.lat_mean.device
    L = len(lat)
    x = m.norm_latent(lat.to(dev))                                            # (L, D)
    a = m.norm_action(act.to(dev))
    if mode == "teacher":
        z = m.teacher_z(x[None], m.incoming(a[None]), torch.tensor([[L - 1]], device=dev),
                        window=max(m.window, L))[0, 0]
    else:
        z = m.teacher_z(x[None, :1], m.incoming(a[None, :1]), torch.zeros(1, 1, dtype=torch.long, device=dev))[0, 0]
        for t in range(L - 1):
            z = m.posterior(z[None], x[t + 1][None], a[t][None])[0]
    out = []
    for s in range(3):
        xr = torch.cat([x, x[-1:]], 0)[None]                                  # frames 0..L (branch frame 0 = last)
        ar = torch.cat([a, m.norm_action(branch_act[s:s + 1].to(dev))], 0)[None]
        _, _, r = m.decode(z[None], xr, ar, torch.tensor([L - 1], device=dev), torch.tensor([L + 2], device=dev),
                           with_reward=True)
        out.append(r[0, 1])
    return torch.stack(out).float().cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--max-swaps", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run = ROOT / a.run
    m, ck = smt_from_checkpoint(run / a.checkpoint, map_location=a.device)
    m = m.to(a.device)
    if not hasattr(m, "to_reward"):
        sys.exit("this SMT has no reward head")
    g = zarr.open(str(ROOT / "data/shellgame_eval_v2.zarr"), "r")
    c = zarr.open(str(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr"), "r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    from plot_axes import sg_seen_sequences
    seen = sg_seen_sequences()
    rows = []
    eps = np.flatnonzero(g["n_swaps"][:] <= a.max_swaps)
    for i, e in enumerate(eps):
        s0, L = int(starts[e]), int(g["context_len"][e])
        lat = torch.from_numpy(c["latents"][s0:s0 + L].astype(np.float32))
        act = torch.from_numpy(g["action"][s0:s0 + L].astype(np.float32))
        lift = torch.from_numpy(g["branches/action"][e, :, 0].astype(np.float32))      # (3, A)
        slots = g["branches/slot"][e]
        here = g["branches/ball_here"][e]
        for mode in ("teacher", "posterior"):
            lg = reward_logits(m, lat, act, lift, mode)
            for b in range(3):
                rows.append(dict(ep=int(e), n_swaps=int(g["n_swaps"][e]), seen=bool(seen[int(e)]), memory=mode,
                                 slot=int(slots[b]), ball_here=bool(here[b]), logit=float(lg[b])))
        if i % 50 == 0:
            print(f"{i}/{len(eps)}", flush=True)
    q = pd.DataFrame(rows)
    q["answer"] = q.logit > 0
    out = run / f"eval_reward_head_v2_n0-{a.max_swaps}"
    out.mkdir(exist_ok=True)
    q.to_csv(out / "per_question.csv", index=False)
    e = q.groupby(["memory", "ep"]).apply(lambda d: pd.Series(dict(
        exact=bool((d.answer == d.ball_here).all()), qacc=float((d.answer == d.ball_here).mean()),
        argmax=bool(d.ball_here.values[d.logit.values.argmax()]), n=d.n_swaps.iloc[0], seen=d.seen.iloc[0]))).reset_index()
    e["group"] = np.where(e.n <= 3, "0-3", np.where(e.n == 4, np.where(e.seen, "4 seen", "4 unseen"), e.n.astype(str)))
    summ = e.groupby(["memory", "group"]).agg(n=("exact", "size"), exact=("exact", "mean"), argmax=("argmax", "mean"),
                                               question_acc=("qacc", "mean")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.to_string(index=False))
    (out / "meta.json").write_text(json.dumps(dict(run=a.run, checkpoint=a.checkpoint, step=int(ck.get("step", -1)))) + "\n")


if __name__ == "__main__":
    main()
