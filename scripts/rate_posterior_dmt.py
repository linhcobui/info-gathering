"""DMT of a NEW posterior on a frozen annealed teacher (user, 2026-12-03; docs/RATE_ANNEALING_PROTOCOL.md).

The teacher (encoder over the whole prefix) and its memory heads come from a rate-annealing checkpoint and stay frozen.
A posterior with the SmtSD3 architecture (post_in, 8-layer post_trunk, post_logvar_head, post_lv_in), freshly
initialised, learns to CARRY the teacher's Gaussian belief frame by frame:

    belief_0 = the teacher's (mu_0, log sigma_0^2) at frame 0 (it has seen only frame 0)
    belief_t = f_post(belief_{t-1}, x_t, a_{t-1})     for t >= 1, always fed its OWN previous output (no teacher forcing)
    loss     = mean over valid frames t >= 1 and dimensions of KL( N(mu*_t, s*_t^2) || N(mu_t, s_t^2) ),
               the teacher's belief at t as target; gradients through the whole unrolled episode (DMT as for the
               carried b: the updater is trained on the states it visits itself).
With --white-k k, add  mean_j ((mu_t - mu*_t) . w_j)^2  over the top-k principal directions w_j of mu*/sigma* (z-scored):
the annealed memory spreads its ~0.9 nats thinly over all 512 dimensions (<= 0.01 nats each), so the per-dimension KL
alone barely sees the signal (first try: carried read-out 0.04 seen); the whitened term is the scale the 8-d updater
was trained at.
The KL weighs each dimension's error by the inverse noise, so the few low-noise dimensions that hold the information
dominate (the plain MSE of the original posterior ignored them and carried nothing after annealing).
Inputs: frames (SD3 latents) and actions only; no label anywhere. Episodes 0-6,699 train, 6,700-7,199 monitored.

Writes logdir/smt_sd3/<name>/final.pt: the annealed checkpoint's teacher + heads with the new posterior (decoder
weights are untrained placeholders, never used by the probes), loadable by smt_from_checkpoint;
training.jsonl / validation.jsonl.

    pixi run python scripts/rate_posterior_dmt.py --ckpt logdir/smt_sd3/ra_m1_gkl_s0/stage_13.pt --name ra_gkl13_postdmt_s0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from world_model.models.smt_sd3.model import SmtSD3, smt_from_checkpoint  # noqa: E402
from rate_probe_common import TRAIN_CACHE, logvar_every_frame, memory_every_frame  # noqa: E402


def gauss_kl(mu_t, lv_t, mu, lv):
    """KL(N(mu_t, e^lv_t) || N(mu, e^lv)) per element."""
    return 0.5 * ((lv_t.exp() + (mu_t - mu).pow(2)) / lv.exp() - 1.0 + lv - lv_t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64, help="episodes per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--white-k", type=int, default=0,
                   help="add a signal-whitened MSE on the top-k principal directions of the teacher's mu/sigma over "
                        "training frames (z-scored), as for the 8-d updater; 0 = KL only")
    a = p.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    out = ROOT / "logdir/smt_sd3" / a.name
    out.mkdir(parents=True, exist_ok=True)
    m, ck = smt_from_checkpoint(ROOT / a.ckpt)
    if not m.gauss:
        raise SystemExit("needs a Gaussian memory")
    cfg = ck["config"]["model"]
    fresh = SmtSD3(cfg["action_dim"], cfg["window"], stats=cfg["stats"], **cfg["cfg"])     # new posterior, fresh init
    sd = m.state_dict()
    post_keys = [k for k in sd if k.startswith(("post_in.", "post_trunk.", "post_logvar_head.", "post_lv_in."))]
    for k in post_keys:
        sd[k] = fresh.state_dict()[k]
    m.load_state_dict(sd)
    m = m.to(dev)
    m.requires_grad_(False)
    post = [m.post_in, m.post_trunk, m.post_logvar_head, m.post_lv_in]
    params = [q for mod in post for q in mod.parameters()]
    for q in params:
        q.requires_grad_(True)
    print(f"frozen teacher from {a.ckpt}; new posterior: {sum(q.numel() for q in params):,} parameters", flush=True)

    c = zarr.open_group(str(ROOT / TRAIN_CACHE), mode="r")
    ends = c["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
    lat = torch.from_numpy(c["latents"][:]).to(dev); act = torch.from_numpy(c["action"][:].astype(np.float32)).to(dev)
    t0 = time.perf_counter()
    m.eval()
    MU = memory_every_frame(m, lat, act, starts, lengths, dev)              # teacher targets mu*_t (float16)
    LV = logvar_every_frame(m, lat, act, starts, lengths, dev)              # log s*_t^2
    print(f"teacher targets for {len(MU):,} frames in {time.perf_counter() - t0:.0f} s", flush=True)
    train_eps, mon_eps = np.arange(0, 6700), np.arange(6700, 7200)
    W = None
    if a.white_k:
        # label-free: principal directions of the teacher's belief centre in noise units (mu / rms sigma), from a
        # subsample of training-episode frames; W maps an error in mu to z-scored coordinates along them
        tr_fr = np.concatenate([np.arange(starts[e], starts[e] + lengths[e]) for e in train_eps])[::7]
        tf = torch.from_numpy(tr_fr).to(dev)
        sig = LV[tf].float().exp().mean(0).sqrt()
        S = MU[tf].float() / sig
        S = S - S.mean(0)
        ev, V = torch.linalg.eigh(S.T @ S / len(S))
        ev, V = ev.flip(0)[:a.white_k], V.flip(1)[:, :a.white_k]
        W = (V / ev.sqrt()) / sig[:, None]                                   # (d, k): err @ W = z-scored projection
        print("whitening: top eigenvalues (signal variance in noise units) "
              + " ".join(f"{v:.3f}" for v in ev.tolist()), flush=True)

    def batch(eps):
        T = int(lengths[eps].max())
        idx = np.minimum(starts[eps][:, None] + np.arange(T)[None], (starts[eps] + lengths[eps] - 1)[:, None])
        valid = torch.from_numpy(np.arange(T)[None] < lengths[eps][:, None]).to(dev)
        it = torch.from_numpy(idx).to(dev)
        return (m.norm_latent(lat[it]), m.norm_action(act[it]), MU[it].float(), LV[it].float(), valid)

    def unroll(x, aa, mu_t, lv_t):
        mu, lv = mu_t[:, 0], lv_t[:, 0]                                    # the teacher's belief at frame 0
        mus, lvs = [mu], [lv]
        for t in range(1, x.shape[1]):
            r, lv = m.posterior(mu, x[:, t], aa[:, t - 1], logvar=lv)
            mu = m.mem_gain * r.float()
            mus.append(mu); lvs.append(lv.float())
        return torch.stack(mus, 1), torch.stack(lvs, 1)

    @torch.no_grad()
    def validate(step):
        m.eval()
        tot, n, mse, wtot = 0.0, 0.0, 0.0, 0.0
        for i in range(0, len(mon_eps), 100):
            x, aa, mu_t, lv_t, valid = batch(mon_eps[i:i + 100])
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                mu, lv = unroll(x, aa, mu_t, lv_t)
            v = valid[:, 1:].float()
            kl = gauss_kl(mu_t[:, 1:], lv_t[:, 1:], mu[:, 1:], lv[:, 1:]).mean(-1)
            tot += float((kl * v).sum()); n += float(v.sum())
            mse += float((((mu - mu_t) ** 2 / lv_t.exp()).mean(-1)[:, 1:] * v).sum())
            if W is not None:
                wtot += float(((((mu.float() - mu_t) @ W) ** 2).mean(-1)[:, 1:] * v).sum())
        line = dict(step=step, kl=tot / n, mahalanobis=mse / n)
        if W is not None:
            line["white_mse"] = wtot / n
        with (out / "validation.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        m.train()

    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    rs = np.random.default_rng(a.seed)
    validate(0)
    tick = time.perf_counter()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 300)
        for g in opt.param_groups:
            g["lr"] = lr
        x, aa, mu_t, lv_t, valid = batch(rs.choice(train_eps, a.batch, replace=False))
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            mu, lv = unroll(x, aa, mu_t, lv_t)
        v = valid[:, 1:].float()
        kl = gauss_kl(mu_t[:, 1:], lv_t[:, 1:], mu[:, 1:].float(), lv[:, 1:].float()).mean(-1)
        loss = (kl * v).sum() / v.sum()
        if W is not None:
            wm = (((mu[:, 1:].float() - mu_t[:, 1:]) @ W) ** 2).mean(-1)
            loss = loss + (wm * v).sum() / v.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0:
            with (out / "training.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step, loss=float(loss), grad_norm=float(gn), lr=lr,
                                        s_per_step=(time.perf_counter() - tick) / 50)) + "\n")
            tick = time.perf_counter()
        if step % 500 == 0 or step == a.steps:
            validate(step)
    config = dict(ck["config"]); config["posterior_dmt"] = dict(vars(a), note=__doc__)
    torch.save(dict(model=m.state_dict(), step=a.steps, config=config, partial=False,
                    note="teacher + memory heads frozen from --ckpt; posterior trained by DMT; decoder untrained"),
               out / "final.pt")
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str) + "\n")
    print(f"done: {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
