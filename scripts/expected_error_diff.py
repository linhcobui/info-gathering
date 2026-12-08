"""Expected prediction error of P_ctx vs P_ctx=h_t along whole drawercube episodes (docs/TRIPLETLOSS_TESTS.md §2).

For every chunk start s (stride --stride) both models predict the 16 target frames s..s+15 open loop with the real
actions, S noise draws each:
    P_ctx      (dcv3red_sd3fm_h8f16_s0):   context = real frames s-8..s-1
    P_ctx=h_t  (dcv3red_sd3fm_full_c32_s0): context = real frames 0..s-1
Error of one draw at target frame s+j = 2-norm over the 1,024 SD3 latent numbers of (predicted - real).
Expected error E(s, j) = mean over the S draws. Saved per episode to <out>/<ep>.npz; plot with --plot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from world_model.encoders.sd3_vae import import_adaptive_wm  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402
from world_model.models.sd3fm.full_context import CLEAN, NOISY, FullContextWM, ModelConfig  # noqa: E402
from drawercube_recall_eval import generate_full  # noqa: E402

STORE = "data/drawercube_v3red_train.zarr"
CTX_RUN, FULL_RUN = "logdir/sd3fm/dcv3red_sd3fm_h8f16_s0", "logdir/sd3fm/dcv3red_sd3fm_full_c32_s0"
H = 16


def load(run, dev):
    ck = torch.load(ROOT / run / "final_ema.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    if "chunk" in cfg["arguments"]:
        m = FullContextWM(ModelConfig(**cfg["model"]), norm_before_rope=cfg["arguments"]["norm_before_rope"])
    else:
        m = WorldModel(model_config_from_checkpoint(cfg["model"]))
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    return m.to(dev).eval(), cfg


@torch.no_grad()
def ctx_errors(model, cfg, lat, act, starts, S, gen, dev, batch=256):
    """lat (L,C,h,w) float32, act (L,A) standardised (act[t] produces frame t+1) -> err (len(starts), S, H)."""
    K = cfg["flow"]["n_history"]
    jobs = [(i, s) for i, s in enumerate(starts) for _ in range(S)]
    out = torch.zeros(len(starts) * S, H)
    for b in range(0, len(jobs), batch):
        sl = jobs[b:b + batch]
        zs = torch.stack([lat[s - K:s] for _, s in sl]).to(dev)                 # frames s-K..s-1
        ha = torch.stack([act[s - K:s - 1] for _, s in sl]).to(dev)            # produce frames s-K+1..s-1
        fa = torch.stack([act[s - 1:s - 1 + H] for _, s in sl]).to(dev)        # produce frames s..s+H-1
        pred, _ = rollout(model, zs[:, :, None], torch.zeros(len(sl), K, 1, device=dev), fa,
                          cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                          schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                          generator=gen, n_history=K, history_actions=ha)
        real = torch.stack([lat[s:s + H] for _, s in sl]).to(dev)
        out[b:b + len(sl)] = (pred[:, :H, 0].float() - real).flatten(2).norm(dim=2).cpu()
    return out.reshape(len(starts), S, H)


@torch.no_grad()
def full_errors(model, cfg, lat, act, starts, S, gen, dev, per_row=48):
    """Whole real past 0..s-1 for each chunk; several chunks share one packed row (block mask keeps them apart)."""
    inc = torch.cat([torch.zeros(1, act.shape[1]), act[:-1]])                   # incoming action of each frame
    out = torch.zeros(len(starts), S, H)
    groups = [list(range(i, min(i + per_row, len(starts)))) for i in range(0, len(starts), per_row)]
    for g in groups:
        n_clean = starts[g[-1]]
        slots = [(t, CLEAN, -1) for t in range(n_clean)]
        for i in g:
            slots += [(t, NOISY, starts[i]) for t in range(starts[i], starts[i] + H)]
        fr = torch.tensor([t for t, _, _ in slots])
        kind = torch.tensor([k for _, k, _ in slots])
        st = torch.tensor([s for _, _, s in slots])
        cap = -(-len(slots) // 256) * 256
        pad = cap - len(slots)
        mb = dict(latents=torch.cat([lat[fr], torch.zeros(pad, *lat.shape[1:])]),
                  actions=torch.cat([inc[fr], torch.zeros(pad, act.shape[1])]),
                  kind=torch.cat([kind, torch.zeros(pad, dtype=torch.long)]),
                  pos=torch.cat([fr, torch.zeros(pad, dtype=torch.long)]),
                  start=torch.cat([st, torch.full((pad,), -1)]),
                  seg=torch.cat([torch.zeros(len(slots), dtype=torch.long), torch.full((pad,), -1)]))
        mb = {k: v[None].expand(S, *v.shape).contiguous().to(dev) for k, v in mb.items()}  # one row per draw
        x = generate_full(model, mb, cfg["arguments"]["denoising_steps"], model.n_tokens, gen)
        noisy = (kind == NOISY).nonzero().squeeze(1)
        e = (x[:, noisy].float() - mb["latents"][:, noisy]).flatten(2).norm(dim=2).cpu()   # (S, len(g)*H)
        out[g] = e.reshape(S, len(g), H).permute(1, 0, 2)
    return out


def run(a):
    dev = torch.device(a.device)
    torch._dynamo.config.cache_size_limit = 64
    pctx, cctx = load(CTX_RUN, dev)
    pfull, cfull = load(FULL_RUN, dev)
    assert cctx["data"]["action_norm"] == cfull["data"]["action_norm"]
    mean, std = (np.asarray(cctx["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    cache = zarr.open_group(ROOT / cctx["data"]["cache"], mode="r")
    ends = cache["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for ep in a.episodes:
        s0, L = int(st0[ep]), int(ends[ep] - st0[ep])
        lat = torch.from_numpy(cache["latents"][s0:s0 + L].astype(np.float32))
        act = torch.from_numpy((cache["action"][s0:s0 + L].astype(np.float32) - mean) / std)
        starts = list(range(8, L - H + 1, a.stride))
        gen = torch.Generator(dev).manual_seed(ep)
        ec = ctx_errors(pctx, cctx, lat, act, starts, a.samples, gen, dev)
        ef = full_errors(pfull, cfull, lat, act, starts, a.samples, gen, dev)
        copy = (lat[torch.tensor(starts)][:, None] - torch.stack([lat[s:s + H] for s in starts])).flatten(2).norm(dim=2)
        np.savez(out / f"{ep}.npz", starts=np.array(starts), err_ctx=ec.numpy(), err_full=ef.numpy(),
                 copy=copy.numpy(), length=L)
        print(f"ep {ep}: {len(starts)} chunks, E_ctx {ec.mean():.2f}  E_full {ef.mean():.2f}", flush=True)


def plot(a):
    from matplotlib import pyplot as plt
    from figure_style import FAINT, HIGHLIGHT, MODEL_COLOURS, MUTED, apply
    apply()
    out = ROOT / a.out
    L = [json.loads(x) for x in open(ROOT / STORE / "episodes.jsonl")]
    g = zarr.open_group(ROOT / STORE, mode="r")
    ends = g["episode_ends"][:]
    st0 = np.r_[0, ends[:-1]]
    eps = a.episodes
    fig, axes = plt.subplots(len(eps), 1, figsize=(7.2, 1.55 * len(eps)), sharex=True, squeeze=False)
    for ax, ep in zip(axes[:, 0], eps):
        d = np.load(out / f"{ep}.npz")
        s = d["starts"]
        ec, ef = d["err_ctx"].mean((1, 2)), d["err_full"].mean((1, 2))          # mean over draws and 16 targets
        mk, m = L[ep]["marks"], L[ep]["m"][0]
        x = s                                                                    # first target frame of the chunk
        slide = g["drawer_slide"][st0[ep]:ends[ep], 0]
        t_open = mk["hidden_end"] + int(np.argmax(slide[mk["hidden_end"]:] < 0.115))
        t_close = mk["loaded"] + int(np.argmax(slide[mk["loaded"]:] >= 0.115))
        ax.axvspan(t_close, t_open, color=FAINT, alpha=0.35, lw=0, label="drawer shut")
        ax.axvspan(t_open - H + 1, mk["first_open"], color=HIGHLIGHT, alpha=0.18, lw=0,
                   label="chunk sees the reopening")
        ax.plot(x, ec, color=MODEL_COLOURS["P_ctx"], lw=0.9, label=r"$P_{\mathrm{ctx}}$")
        ax.plot(x, ef, color=MODEL_COLOURS["P_inf"], lw=0.9, label=r"$P_{\mathrm{ctx}=h_t}$")
        ax2 = ax.twinx()
        ax2.fill_between(x, 0, ec - ef, color=HIGHLIGHT, alpha=0.55, lw=0, label=r"difference")
        ax2.set_ylim(min(0, (ec - ef).min()) * 1.1, max(1e-3, (ec - ef).max()) * 2.2)
        ax2.spines["right"].set_visible(True)
        ax2.tick_params(colors=HIGHLIGHT, labelsize=7)
        ax.set_ylim(0, max(ec.max(), ef.max()) * 1.05)
        ax.set_ylabel(f"ep {ep}\n{m} in drawer", fontsize=8)
        if ax is axes[0, 0]:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + [r"$P_{\mathrm{ctx}}$ $-$ $P_{\mathrm{ctx}=h_t}$ (right axis)"], ncol=3,
                      loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=8)
    axes[-1, 0].set_xlabel("first target frame of the 16-frame chunk (20 Hz)")
    fig.text(0.005, 0.5, r"expected error $\|\hat x - x\|_2$ (SD3 latent)", rotation=90, va="center",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    fig.savefig(out / "expected_error_diff.png")
    print(out / "expected_error_diff.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--out", default="figures/expected_error_diff")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    plot(a) if a.plot else run(a)
