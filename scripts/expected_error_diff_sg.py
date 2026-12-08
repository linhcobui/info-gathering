"""Expected prediction error of P_ctx vs P_z->future along whole shell-game 0-4 TRAINING episodes (docs/TRIPLETLOSS_TESTS.md §2).

Models (same cache, same recipe: 8 context + 16 target frames, RoPE, 60k x 128 windows):
    P_ctx        logdir/sd3fm/sg04s_sd3fm_h8f16_s0 (ema_060k.pt)
    P_z->future  logdir/sd3fm/sg04s_sd3fm_psmt_s0  (+ frozen SMT teacher z of the last context frame, smt_z/<run>)
For every chunk start s (stride 1) each model predicts frames s..s+15 open loop with the real actions, S draws.
Two errors per target frame, each averaged over the S draws:
    latent  2-norm over the 1,024 SD3 latent numbers of (predicted - real)
    ball    mean over the 3 cup slots of |P(ball detector fires in slot) - fires on the decoded real frame|,
            P = fraction of draws; the eval-v2 ball detector (info_gathering.shellgame_score), 0 = right, 1 = wrong
Saved per episode to <out>/<ep>.npz; --plot draws the figure.
"""
import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from info_gathering.shellgame_score import DETECTOR, slot_ball_pixels  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402
from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM  # noqa: E402

STORE = "data/shellgame_train04s.zarr"
RUNS = {"P_ctx": "logdir/sd3fm/sg04s_sd3fm_h8f16_s0/ema_060k.pt",       # 60k EMA (the run went on; scored at 60k)
        "P_future": "logdir/sd3fm/sg04s_sd3fm_psmt_s0/final_ema.pt"}
H = 16
PHASES = {"settle": 0, "start_lift": 1, "start_lower": 2, "swap": 3, "end_lift": 4, "end_lower": 5, "tail": 6}


def load(run, dev):
    ck = torch.load(ROOT / run, map_location=dev, weights_only=False)
    cfg = ck["config"]
    mc = model_config_from_checkpoint(cfg["model"])
    m = MemoryAdaLNWM(mc, memory_dim=cfg["memory"]["dim"]) if cfg.get("memory") else WorldModel(mc)
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    return m.to(dev).eval(), cfg


def ball_seen(frames):
    """frames (..., H, W, 3) uint8 -> (..., 3) bool: ball detector per slot."""
    f = torch.from_numpy(frames).float() / 255
    return torch.stack([slot_ball_pixels(f, k) >= DETECTOR["min_pixels"] for k in range(3)], -1)


@torch.no_grad()
def errors(model, cfg, lat, act, mem, starts, S, gen, dev, vae, real_ball, batch=256, ball=True):
    """-> latent err (n, S, H), ball err (n, H)."""
    K = cfg["flow"]["n_history"]
    jobs = [s for s in starts for _ in range(S)]
    lat_err = torch.zeros(len(jobs), H)
    seen = torch.zeros(len(jobs), H, 3)
    for b in range(0, len(jobs), batch):
        sl = jobs[b:b + batch]
        zs = torch.stack([lat[s - K:s] for s in sl]).to(dev)
        ha = torch.stack([act[s - K:s - 1] for s in sl]).to(dev)
        fa = torch.stack([act[s - 1:s - 1 + H] for s in sl]).to(dev)
        fwd = model
        if mem is not None:                                   # z of the last context frame (window_memory)
            fwd = functools.partial(model, memory=torch.stack([mem[s - 1] for s in sl]).to(dev))
        pred, _ = rollout(fwd, zs[:, :, None], torch.zeros(len(sl), K, 1, device=dev), fa,
                          cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                          schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                          generator=gen, n_history=K, history_actions=ha)
        p = pred[:, :H, 0].float()
        real = torch.stack([lat[s:s + H] for s in sl]).to(dev)
        lat_err[b:b + len(sl)] = (p - real).flatten(2).norm(dim=2).cpu()
        if ball:
            fr = np.concatenate([decode_latents(vae, c) for c in p.flatten(0, 1).split(64)])
            seen[b:b + len(sl)] = ball_seen(fr).reshape(len(sl), H, 3).float()
    n = len(starts)
    if not ball:
        return lat_err.reshape(n, S, H), torch.zeros(n, H)
    prob = seen.reshape(n, S, H, 3).mean(1)
    truth = torch.stack([real_ball[s:s + H] for s in starts]).float()
    return lat_err.reshape(n, S, H), (prob - truth).abs().mean(-1)


def run(a):
    dev = torch.device(a.device)
    models = {k: load(r, dev) for k, r in RUNS.items()}
    cfg0 = models["P_ctx"][1]
    assert cfg0["data"]["action_norm"] == models["P_future"][1]["data"]["action_norm"]
    mean, std = (np.asarray(cfg0["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    cache = zarr.open_group(ROOT / cfg0["data"]["cache"], mode="r")
    zkey = models["P_future"][1]["memory"]["key"]
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    ends = cache["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for ep in a.episodes:
        s0, L = int(st0[ep]), int(ends[ep] - st0[ep])
        lat = torch.from_numpy(cache["latents"][s0:s0 + L].astype(np.float32))
        act = torch.from_numpy((cache["action"][s0:s0 + L].astype(np.float32) - mean) / std)
        mem = torch.from_numpy(cache[zkey][s0:s0 + L].astype(np.float32))
        if (out / f"{ep}.npz").exists():
            continue
        real_ball = (ball_seen(np.concatenate([decode_latents(vae, c.to(dev)) for c in lat.split(64)])) if a.ball
                     else torch.zeros(L, 3, dtype=torch.bool))
        starts = list(range(8, L - H + 1))
        res = {}
        for name, (m, cfg) in models.items():
            gen = torch.Generator(dev).manual_seed(ep)                  # same noise draws for both models
            le, be = errors(m, cfg, lat, act, mem if cfg.get("memory") else None, starts, a.samples, gen, dev, vae,
                            real_ball, ball=a.ball)
            res[f"lat_{name}"], res[f"ball_{name}"] = le.numpy(), be.numpy()
        np.savez(out / f"{ep}.npz", starts=np.array(starts), length=L, real_ball=real_ball.numpy(), **res)
        print(f"ep {ep}: {len(starts)} chunks; latent ctx {res['lat_P_ctx'].mean():.2f} fut "
              f"{res['lat_P_future'].mean():.2f}; ball ctx {res['ball_P_ctx'].mean():.3f} fut "
              f"{res['ball_P_future'].mean():.3f}", flush=True)


def plot(a):
    from matplotlib import pyplot as plt
    from figure_style import FAINT, HIGHLIGHT, MODEL_COLOURS, MUTED, apply
    apply()
    out = ROOT / a.out
    g = zarr.open_group(ROOT / STORE, mode="r")
    ends = g["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    eps = a.episodes
    col = {"P_ctx": MODEL_COLOURS["P_ctx"], "P_future": HIGHLIGHT}
    lab = {"P_ctx": r"$P_{\mathrm{ctx}}$", "P_future": r"$P_{z\rightarrow\mathrm{future}}$"}
    fig, axes = plt.subplots(len(eps), 2, figsize=(8.6, 1.45 * len(eps)), squeeze=False, sharex="row")
    for r, ep in enumerate(eps):
        d = np.load(out / f"{ep}.npz")
        s = d["starts"]
        ph = g["phase"][st0[ep]:ends[ep]]
        n = int(g["n_swaps"][ep])
        for c, (kind, title) in enumerate([("lat", r"expected latent error $\|\hat x - x\|_2$"),
                                           ("ball", "expected ball-detector error")]):
            ax = axes[r, c]
            lift = np.array([(ph[k:k + H] == PHASES["end_lift"]).any() for k in s])   # chunk shows an end lift
            swap = np.array([(ph[k:k + H] == PHASES["swap"]).any() for k in s]) & ~lift
            for mask, colour, name in [(lift, "#cdb3ff", "chunk contains an end lift"),
                                       (swap, FAINT, "chunk contains swaps, no lift")]:
                for i, k in enumerate(s[mask]):
                    ax.axvspan(k - 0.5, k + 0.5, color=colour, alpha=0.45, lw=0,
                               label=name if (i == 0 and r == 0 and c == 0) else None)
            ax.set_xlim(s[0] - 0.5, s[-1] + 0.5)
            for name in ("P_ctx", "P_future"):
                y = d[f"{kind}_{name}"]
                y = y.mean((1, 2)) if kind == "lat" else y.mean(1)
                ax.plot(s, y, color=col[name], lw=1.0, label=lab[name] if (r == 0 and c == 0) else None)
            dif = (d[f"{kind}_P_ctx"].mean((1, 2)) - d[f"{kind}_P_future"].mean((1, 2))) if kind == "lat" else \
                (d[f"{kind}_P_ctx"].mean(1) - d[f"{kind}_P_future"].mean(1))
            ax.fill_between(s, 0, dif, color=MUTED, alpha=0.35, lw=0,
                            label="difference (ctx $-$ future)" if (r == 0 and c == 0) else None)
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"ep {ep}\n{n} swaps", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("first target frame of the 16-frame chunk")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "expected_error_diff_sg.png")
    print(out / "expected_error_diff_sg.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, nargs="+", default=None)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--out", default="figures/expected_error_diff_sg")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--by-frame", action="store_true", help="with --plot: x = predicted frame")
    p.add_argument("--no-ball", dest="ball", action="store_false", help="latent error only (no decoding)")
    p.add_argument("--per-swaps", type=int, default=0,
                   help="N: use the first N training episodes with each of 1..4 swaps; --plot averages them per swap count")
    a = p.parse_args()
    if a.per_swaps:
        n = zarr.open_group(ROOT / STORE, mode="r")["n_swaps"][:]
        a.episodes = [int(e) for k in (1, 2, 3, 4) for e in np.flatnonzero(n == k)[:a.per_swaps]]
    if a.episodes is None:                                   # first training episode with 0, 1, 2, 3, 3, 4, 4, 4 swaps
        n = zarr.open_group(ROOT / STORE, mode="r")["n_swaps"][:]
        want = [0, 1, 2, 3, 3, 4, 4, 4]
        a.episodes = []
        for k in want:
            a.episodes.append(int(next(e for e in np.flatnonzero(n == k) if e not in a.episodes)))
    a.by_frame_plot = a.plot and a.by_frame


def plot_by_frame(a):
    """x = the frame being predicted; value = mean over every chunk that predicts that frame (horizons 1..16)."""
    from matplotlib import pyplot as plt
    from figure_style import FAINT, HIGHLIGHT, MODEL_COLOURS, MUTED, apply
    apply()
    out = ROOT / a.out
    g = zarr.open_group(ROOT / STORE, mode="r")
    ends = g["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    lifts = g["lifts"]
    le, lo, lb = lifts["episode"][:], lifts["onset_frame"][:], lifts["ball_here"][:]
    col = {"P_ctx": MODEL_COLOURS["P_ctx"], "P_future": HIGHLIGHT}
    lab = {"P_ctx": r"$P_{\mathrm{ctx}}$", "P_future": r"$P_{z\rightarrow\mathrm{future}}$"}
    eps = a.episodes
    fig, axes = plt.subplots(len(eps), 2, figsize=(8.6, 1.45 * len(eps)), squeeze=False)
    for r, ep in enumerate(eps):
        d = np.load(out / f"{ep}.npz")
        s, L = d["starts"], int(d["length"])
        ph = g["phase"][st0[ep]:ends[ep]]
        f = (s[:, None] + np.arange(H)[None]).ravel()                       # predicted frame of every (chunk, j)
        n = np.bincount(f, minlength=L).astype(float)
        frames = np.flatnonzero(n > 0)
        for c, kind in enumerate(("lat", "ball")):
            ax = axes[r, c]
            for code, colour, name in [(PHASES["swap"], FAINT, "swap"), (PHASES["end_lift"], "#cdb3ff", "end lift")]:
                for i, k in enumerate(np.flatnonzero(ph == code)):
                    ax.axvspan(k - 0.5, k + 0.5, color=colour, alpha=0.5, lw=0,
                               label=name if (i == 0 and r == 0 and c == 0) else None)
            for o, b in zip(lo[le == ep], lb[le == ep]):
                ax.text(o + 4, 1.0, "ball" if b else "empty", transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=7, color=MUTED)
            ys = {}
            for name in ("P_ctx", "P_future"):
                v = d[f"{kind}_{name}"]
                v = v.mean(1) if kind == "lat" else v                        # (n, H)
                ys[name] = np.bincount(f, weights=v.ravel(), minlength=L)[frames] / n[frames]
                ax.plot(frames, ys[name], color=col[name], lw=1.0, label=lab[name] if (r == 0 and c == 0) else None)
            ax.fill_between(frames, 0, ys["P_ctx"] - ys["P_future"], color=MUTED, alpha=0.35, lw=0,
                            label="difference (ctx $-$ future)" if (r == 0 and c == 0) else None)
            ax.set_xlim(-0.5, L - 0.5)
            if r == 0:
                ax.set_title([r"expected latent error $\|\hat x - x\|_2$", "expected ball-detector error"][c],
                             fontsize=9, pad=12)
            if c == 0:
                ax.set_ylabel(f"ep {ep}\n{int(g['n_swaps'][ep])} swaps", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("predicted frame (20 Hz)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "expected_error_diff_sg_by_frame.png")
    print(out / "expected_error_diff_sg_by_frame.png")


def plot_per_swaps(a):
    """One panel per swap count: latent error at each predicted frame (mean over every prediction of that frame,
    horizons 1..16, then over the episodes), up to the end of the first end lift's lowering."""
    from matplotlib import pyplot as plt
    from figure_style import HIGHLIGHT, MODEL_COLOURS, apply
    apply()
    out = ROOT / a.out
    g = zarr.open_group(ROOT / STORE, mode="r")
    ns = g["n_swaps"][:]
    ends = g["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    col = {"P_ctx": MODEL_COLOURS["P_ctx"], "P_future": HIGHLIGHT}
    lab = {"P_ctx": r"$P_{\mathrm{ctx}}$", "P_future": r"$P_{z\rightarrow\mathrm{future}}$"}
    fig, axes = plt.subplots(4, 1, figsize=(6.4, 6.6), squeeze=False)
    for r, k in enumerate((1, 2, 3, 4)):
        ax = axes[r, 0]
        eps = [e for e in a.episodes if ns[e] == k]
        T = 14 + 6 * k + 12                                    # through the first end lift (8) and its lowering (4)
        lift = np.arange(14 + 6 * k, 14 + 6 * k + 8)
        ph = g["phase"][st0[eps[0]]:st0[eps[0]] + T]
        assert all((g["phase"][st0[e]:st0[e] + T] == ph).all() for e in eps)    # same timeline in every episode
        ax.axvspan(lift[0] - 0.5, lift[-1] + 0.5, color="#cdb3ff", alpha=0.5, lw=0,
                   label="cup lift" if r == 0 else None)
        for name in ("P_ctx", "P_future"):
            curves = []
            for e in eps:
                d = np.load(out / f"{e}.npz")
                f = (d["starts"][:, None] + np.arange(H)[None]).ravel()
                v = d[f"lat_{name}"].mean(1).ravel()
                keep = f < T
                cnt = np.bincount(f[keep], minlength=T)
                curves.append(np.bincount(f[keep], weights=v[keep], minlength=T) / np.maximum(cnt, 1))
            x = np.arange(8, T)
            ax.plot(x, np.mean(curves, 0)[8:], color=col[name], lw=1.2, label=lab[name] if r == 0 else None)
        ball = [int(g["ball_slot"][st0[e] + lift[0]] == g["end_lifts"][e][0]) for e in eps]
        ax.set_ylabel(f"{k} swap{'s' if k > 1 else ''}", fontsize=8)
        ax.text(lift.mean(), 1.0, f"ball under the cup in {sum(ball)}/{len(eps)}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7)
        ax.set_xlim(7.5, T - 0.5)
    axes[-1, 0].set_xlabel("predicted frame (20 Hz)")
    fig.text(0.005, 0.5, r"expected latent error $\|\hat x - x\|_2$", rotation=90, va="center", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.015, 0, 1, 0.96))
    fig.savefig(out / "expected_error_sg_per_swaps.png")
    print(out / "expected_error_sg_per_swaps.png")


if __name__ == "__main__":
    if a.plot and a.per_swaps:
        plot_per_swaps(a)
    else:
        plot_by_frame(a) if a.by_frame_plot else plot(a) if a.plot else run(a)
