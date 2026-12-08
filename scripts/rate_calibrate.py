"""Rate annealing: label-free calibration on the reference run R0, fixed BEFORE any annealing run (2026-12-01).

docs/RATE_ANNEALING.md, docs/RATE_ANNEALING_GAUSSIAN.md. Uses only frames, actions and the per-frame reward that R0
was trained on (the reward is a function of the next frame: "ball visible"); no state labels.

Validation set = the trainer's --val-shuffle set: 2,048 anchors evenly spread over monitor episodes 6700:7200
(training episodes), shuffled once (seed 0), scored in micro-batches of 128 (the training batch size).

    D        distortion = future-head latent MSE (per standardised latent number) + reward BCE (R0's coef 1)
    D_rev    reward BCE on reveal frames only (the frame after a lift action starts; the cup is still down, so the
             answer can only come from memory)

1. sigma_0 (Gaussian memory's initial noise): the largest sigma on the grid 2^(-k/2), k = 0..20, such that reading R0's
   own memory through z = r + sigma * eps raises neither D nor D_rev by more than 1 % (mean of 4 noise draws).
   = the noise R0's decoder already tolerates, so a Gaussian run started from R0 begins at R0's losses.
2. Stage-0 rate weights, each = 1 % of D divided by that rate on R0 (so the rate term starts at 1 % of the distortion):
   lam0_det = 0.01 D / I_det(sigma = 0.5);  lam0_mc = 0.01 D(sigma_0) / I_mc(sigma_0);  beta0_kl = 0.01 D(sigma_0) / KL(sigma_0).

    pixi run python scripts/rate_calibrate.py --device cuda:0
Writes logdir/smt_sd3/rate_calib.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.data import EpisodeAnchors, parse_range  # noqa: E402
from world_model.models.smt_sd3.model import SmtSD3, smt_from_checkpoint  # noqa: E402


def val_set(data, monitor="6700:7200", n=2048):
    ep, t = data.anchors(parse_range(monitor, len(data.ends)))
    sel = np.linspace(0, len(ep) - 1, min(n, len(ep))).astype(int)
    ep, t = ep[sel], t[sel]
    perm = np.random.default_rng(0).permutation(len(ep))
    return ep[perm], t[perm]


@torch.no_grad()
def score(model, batches, draws=1, seed=0):
    """Sums over the validation set -> D, D_rev, rates (means over micro-batches / reveal frames)."""
    acc = dict(dec=0.0, rew=0.0, n=0, rev=0.0, nrev=0.0, rate=0.0, mc=0.0, kl=0.0, det=0.0, nb=0)
    for d in range(draws):
        torch.manual_seed(seed + d)
        for b in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, terms, met = model(b, diagnostics=True)
            k = len(b["t"])
            acc["dec"] += float(terms["decoder"]) * k
            acc["rew"] += float(terms["reward"]) * k
            acc["n"] += k
            acc["rev"] += float(met["reward_reveal_bce"]) * float(met["reward_reveal_n"])
            acc["nrev"] += float(met["reward_reveal_n"])
            acc["det"] += float(met["rate_det_s0.50"])
            acc["mc"] += float(met.get("rate_mc", float("nan")))
            acc["kl"] += float(met.get("rate_kl", float("nan")))
            acc["nb"] += 1
    return dict(D=(acc["dec"] + acc["rew"]) / acc["n"], decoder=acc["dec"] / acc["n"], reward=acc["rew"] / acc["n"],
                D_rev=acc["rev"] / max(acc["nrev"], 1e-9), I_det=acc["det"] / acc["nb"], I_mc=acc["mc"] / acc["nb"],
                KL=acc["kl"] / acc["nb"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0")
    p.add_argument("--cache", default="data/cache/shellgame_train04s_sd3_64px.zarr")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument("--frac", type=float, default=0.01)
    p.add_argument("--out", default="logdir/smt_sd3/rate_calib.json")
    p.add_argument("--monitor", default="6700:7200", help="training episodes for the validation anchors")
    p.add_argument("--no-rev", action="store_true", help="tolerance on D only (envs without reveal frames, e.g. OGBar)")
    a = p.parse_args()
    dev = torch.device(a.device)
    data = EpisodeAnchors(ROOT / a.cache, 0)
    ep, t = val_set(data, a.monitor)
    batches = [{k: v.to(dev) for k, v in data.gather(ep[i:i + 128], t[i:i + 128]).items()} for i in range(0, len(ep), 128)]
    m0, ck = smt_from_checkpoint(ROOT / a.run / "final.pt")
    mc = ck["config"]["model"]
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}

    det = SmtSD3(mc["action_dim"], mc["window"], stats=mc["stats"], **{**mc["cfg"], "rate": "det"})
    det.load_state_dict(sd)
    det = det.to(dev).eval()
    ref = score(det, batches)
    print("R0 (sigma = 0):", json.dumps({k: round(v, 6) for k, v in ref.items()}), flush=True)

    g = SmtSD3(mc["action_dim"], mc["window"], stats=mc["stats"], **{**mc["cfg"], "memory": "gauss", "rate": "mc"})
    missing, unexpected = g.load_state_dict(sd, strict=False)
    assert not unexpected
    g = g.to(dev).eval()
    curve, sigma0 = [], None
    for k in range(21):
        s = 2.0 ** (-k / 2)
        with torch.no_grad():
            g.logvar_head[2].bias.fill_(2 * math.log(s))
        r = score(g, batches, draws=4)
        ok = r["D"] <= ref["D"] * (1 + a.tol) and (a.no_rev or r["D_rev"] <= ref["D_rev"] * (1 + a.tol))
        curve.append(dict(sigma=s, ok=ok, **r))
        print(f"sigma {s:.5f}: D {r['D']:.6f} ({r['D'] / ref['D'] - 1:+.2%})  D_rev {r['D_rev']:.4f} "
              f"({r['D_rev'] / ref['D_rev'] - 1:+.2%})  I_mc {r['I_mc']:.1f}  KL {r['KL']:.1f}  ok={ok}", flush=True)
        if ok and sigma0 is None:
            sigma0 = s
    if sigma0 is None:
        raise RuntimeError("no sigma on the grid is tolerated")
    at = next(c for c in curve if c["sigma"] == sigma0)
    out = dict(run=a.run, no_rev=a.no_rev, val=dict(monitor=a.monitor, anchors=len(ep), shuffled_seed=0, micro_batch=128),
               tol=a.tol, frac=a.frac, reference=ref, sigma0=sigma0, logvar_init=2 * math.log(sigma0),
               at_sigma0=at, lam0_det=a.frac * ref["D"] / ref["I_det"], lam0_mc=a.frac * at["D"] / at["I_mc"],
               beta0_kl=a.frac * at["D"] / at["KL"], curve=curve)
    (ROOT / a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
