"""Temporal recall on the CoM bar (OGBar v4): does the world model imagine the right tilt when the bar is lifted again?

    pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/ogv4_sd3fm_h8f16_s0 [--control]

Scored events (docs/ABLATIONS.md §9): every probe in held-out episodes 4500-4999 that reached a full 2 s hold, gave a
tilt reading, and has at least one earlier such probe in its episode (evidence about the hidden CoM exists).
  context  the real frames ending at lift_start - 1 (gripper closed on the bar, still on the floor: the grip point is
           visible, the CoM is not) plus the variant's memory (P_ctx: the 8-frame window; P_inf: the whole real past;
           P_txt / P_key-frames: the event log as of the last context frame)
  imagine  to the end of the hold with the real recorded actions, --samples noise draws
  read     the tilt reader (src/ogbar/tilt.py, scripts/ogbar_tilt_reader.py) on the last 10 hold frames, averaged
           as line angles (modulo 180 degrees); every error is wrapped (ogbar.tilt.angle_diff)
  truth    ogbar.tilt.image_tilt of the privileged bar pose on the same frames (degrees; + = image-right end higher)
  ceiling  the reader on the real frames through the SD3 VAE
xi_min = hold_start - hold_end of the latest earlier probe; xi_max = hold_start - hold_end of the first earlier probe.
--control (positive control): the context instead ends 10 frames into the hold (tilt in view).
Writes <out>/recall_<run>[_control].csv, one row per (event); per-draw reads in `imagined`.
"""
import os as _os
OGV = _os.environ.get("OGBAR_VER", "v4")   # OGBar store version: v4, or v5 = two-tone bar (2026-12-02)
import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drawercube_recall_eval import ZarrFrames, _Flat, generate_full, write  # noqa: E402
from ogbar.tilt import TiltReader, angle_diff, angle_mean, image_tilt, probe_events  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs  # noqa: E402
from world_model.models.sd3fm.full_context import CLEAN, NOISY, FullContextWM, ModelConfig  # noqa: E402
from world_model.models.sd3fm.recurrent_student import RecurrentMemoryWM, frame_memory, frame_student_from_dir  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402

STORE = f"data/ogbar_{OGV}_train.zarr"
N_READ = 10


def scored_events(g, eps, starts, control, probes="later"):
    SN, GN = list(g.attrs["probe_stages"]), list(g.attrs["play_segments"])
    S = g["segment"]
    seg_ep, seg_tilt = S["episode"][:], S["probe_tilt_deg"][:]
    out = []
    for e in eps:
        rows = np.where(seg_ep == e)[0]                     # segment rows of this episode, in segment_idx order
        ok = [p for p in probe_events(g, e, starts, SN, GN)
              if p["hold_end"] - p["hold_start"] + 1 >= 40 and np.isfinite(seg_tilt[rows[p["segment_idx"]]])]
        for k in (range(1, len(ok)) if probes == "later" else range(min(1, len(ok)))):   # first: no earlier probe
            p = ok[k]
            h = p["hold_start"] + 9 if control else p["lift_start"] - 1
            out.append(dict(ep=e, segment_idx=p["segment_idx"], k_probe=k, ctx_end=h, lift_start=p["lift_start"],
                            hold_start=p["hold_start"], hold_end=p["hold_end"],
                            xi_min=p["hold_start"] - ok[k - 1]["hold_end"] if k else np.nan,
                            xi_max=p["hold_start"] - ok[0]["hold_end"] if k else np.nan, n_earlier=k))
    return out


def rollout_full(model, info, starts, cache, action, mean, std, S, chunk, steps, gen, dev, bucket=256, keep=None):
    """Whole-past context 0..ctx_end, imagine to hold_end; -> latents of the last N_READ hold frames,
    (len(info) * S, N_READ, C, h, w)."""
    rows = []
    for d in info:
        s0, h, fo = int(starts[d["ep"]]), d["ctx_end"], d["hold_end"]
        a = (action[s0:s0 + fo].astype(np.float32) - mean) / std
        inc = np.concatenate([np.zeros((1, a.shape[1]), np.float32), a])
        lat = torch.from_numpy(cache["latents"][s0:s0 + h + 1].astype(np.float32))
        for _ in range(S):
            rows.append(dict(lat=lat.clone(), inc=torch.from_numpy(inc), fo=fo))
    C = rows[0]["lat"].shape[1:]
    while True:
        live = [r for r in rows if len(r["lat"]) <= r["fo"]]
        if not live:
            break
        n = [len(r["lat"]) + min(chunk, r["fo"] + 1 - len(r["lat"])) for r in live]
        cap = -(-max(n) // bucket) * bucket
        R = len(live)
        kind = torch.zeros(R, cap, dtype=torch.long)
        pos = torch.zeros(R, cap, dtype=torch.long)
        start = torch.full((R, cap), -1, dtype=torch.long)
        seg = torch.full((R, cap), -1, dtype=torch.long)
        lat = torch.zeros(R, cap, *C)
        act = torch.zeros(R, cap, rows[0]["inc"].shape[1])
        for i, (r, ni) in enumerate(zip(live, n)):
            nc = len(r["lat"])
            kind[i, :nc], kind[i, nc:ni] = CLEAN, NOISY
            pos[i, :nc], pos[i, nc:ni] = torch.arange(nc), torch.arange(nc, ni)
            start[i, nc:ni] = nc
            seg[i, :ni] = 0
            lat[i, :nc] = r["lat"]
            act[i, :ni] = r["inc"][:ni]
        mb = {k: v.to(dev) for k, v in dict(latents=lat, actions=act, kind=kind, pos=pos, start=start, seg=seg).items()}
        x = generate_full(model, mb, steps, model.n_tokens, gen).cpu()
        for i, (r, ni) in enumerate(zip(live, n)):
            r["lat"] = torch.cat([r["lat"], x[i, len(r["lat"]):ni]])
    if keep is not None:                                    # every row's whole latent sequence 0..hold_end (CPU)
        keep.extend(r["lat"] for r in rows)
    return torch.stack([r["lat"][r["fo"] - N_READ + 1:r["fo"] + 1] for r in rows]).to(dev)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="final_ema.pt", help="file in the run dir; latest.pt uses its 'ema'")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch", type=int, default=16, help="events per batch")
    p.add_argument("--first", type=int, default=4500)
    p.add_argument("--last", type=int, default=4999)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reader", default="figures/ogbar_tilt_reader/tilt_reader.pt")
    p.add_argument("--out", default="figures/ogbar_recall")
    p.add_argument("--control", action="store_true", help="context ends 10 frames into the hold (tilt in view)")
    p.add_argument("--episodes", type=int, nargs="+", default=None,
                   help="score only these episodes (csv suffix _eps) instead of --first..--last")
    p.add_argument("--save-video", action="store_true",
                   help="also save the imagined frames ctx_end+1..hold_end (decoded, uint8) per probe to "
                        "<out>/frames/<csv stem>/<ep>_<segment_idx>.npz")
    p.add_argument("--probes", choices=["later", "first"], default="later",
                   help="later: probes with an earlier probe in the episode (recall); first: each episode's first probe "
                        "(no earlier tilt seen; the inference axis' 'before evidence'); csv gets suffix _first")
    a = p.parse_args()
    out, dev = ROOT / a.out, torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(ROOT / STORE, mode="r")
    ck = torch.load(ROOT / a.run / a.checkpoint, map_location=dev, weights_only=False)
    cfg = ck["config"]
    logs = None
    full = "chunk" in cfg["arguments"]                                      # scripts/train_sd3fm_full.py run
    if full:
        model = FullContextWM(ModelConfig(**cfg["model"]),
                              norm_before_rope=cfg["arguments"].get("norm_before_rope", False)).to(dev).eval()
        a.batch = min(a.batch, 4)
        torch._dynamo.config.cache_size_limit = 64
    elif cfg.get("events"):
        ev = cfg["events"]
        logs = EventLogs(ROOT / ev["path"], g["episode_ends"][:], ev["n_max"])
        if ev.get("key_frames"):
            logs.attach_latents(ZarrFrames(zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")["latents"]))
        if ev.get("frame_student"):                                       # P_txt+ft, per-frame (docs/ABLATIONS.md §10)
            sk = frame_student_from_dir(ROOT / ev["frame_student"] / "model.pt")[0]
            model = RecurrentMemoryWM(model_config_from_checkpoint(cfg["model"]), sk,
                                      memory_dim=cfg["arguments"]["memory_dim"]).to(dev).eval()
            f_lat = ZarrFrames(zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")["latents"])
            f_act = torch.from_numpy(zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")["action"][:].astype(np.float32))
        else:
            model = EventLogAdaLNWM(model_config_from_checkpoint(cfg["model"]), ev["n_classes"],
                                    memory_dim=cfg["arguments"]["memory_dim"],
                                    key_frames=bool(ev.get("key_frames"))).to(dev).eval()
    elif cfg.get("memory"):                  # frozen per-frame memory (P_SMT / carried b, docs/CARRIED_B.md) via AdaLN
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        model = MemoryAdaLNWM(model_config_from_checkpoint(cfg["model"]), memory_dim=cfg["memory"]["dim"]).to(dev).eval()
    else:
        model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    Zm = None
    if cfg.get("memory"):                    # the memory row of the last context frame, from the training cache
        _c = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
        Zm = _c[cfg["memory"]["key"]]
        src = cfg["memory"]["source"]
        if Zm.attrs.get("run") != src.get("run") or Zm.attrs.get("step") != src.get("step"):
            sys.exit(f"{cfg['memory']['key']} comes from another memory checkpoint than the WM was trained on")
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    K = 1 if full else cfg["flow"]["n_history"]
    H = cfg["arguments"]["chunk" if full else "horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    cache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    reader = TiltReader.load(ROOT / a.reader, dev)
    starts = np.r_[0, g["episode_ends"][:-1]]
    events = scored_events(g, a.episodes or range(a.first, a.last + 1), starts, a.control, a.probes)
    print(f"{len(events)} scored probes in episodes {a.first}-{a.last}", flush=True)
    name = f"recall_{Path(a.run).name}{'_first' if a.probes == 'first' else ''}{'_control' if a.control else ''}{'_eps' if a.episodes else ''}.csv"
    vdir = out / "frames" / Path(name).stem
    if a.save_video:
        vdir.mkdir(parents=True, exist_ok=True)

    def save_frames(d, z):                                  # z (S, n, C, h, w) latents of frames ctx_end+1..hold_end
        fr = np.concatenate([decode_latents(vae, c.to(dev)) for c in z.float().flatten(0, 1).split(64)])
        np.savez_compressed(vdir / f"{d['ep']}_{d['segment_idx']}.npz", imagined=fr.reshape(*z.shape[:2], *fr.shape[1:]),
                            ctx_end=d["ctx_end"], lift_start=d["lift_start"], hold_start=d["hold_start"],
                            hold_end=d["hold_end"])
    rows, S = [], a.samples
    gen = torch.Generator(dev).manual_seed(0)
    read = lambda lat: reader.read(decode_latents(vae, lat.reshape(-1, *lat.shape[-3:]).float()), dev)
    for b0 in range(0, len(events), a.batch):
        info = events[b0:b0 + a.batch]
        B = len(info) * S
        if full:
            kept = [] if a.save_video else None
            lat = rollout_full(model, info, starts, cache, g["action"], mean, std, S, H,
                               cfg["arguments"]["denoising_steps"], gen, dev, keep=kept)
            for i, d in enumerate(info if a.save_video else []):
                save_frames(d, torch.stack([kept[i * S + j][d["ctx_end"] + 1:d["hold_end"] + 1] for j in range(S)]))
        else:
            T = max(d["hold_end"] - d["ctx_end"] for d in info)
            zs, ha, acts = [], [], []
            for d in info:
                s0, h = int(starts[d["ep"]]), d["ctx_end"]
                act = (g["action"][s0 + h - K + 1:s0 + h + T].astype(np.float32) - mean) / std
                act = np.concatenate([act, np.zeros((K - 1 + T - len(act), act.shape[1]), np.float32)])
                zs.append(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32))
                ha.append(act[:K - 1])
                acts.append(act[K - 1:])
            rep = lambda x: torch.from_numpy(np.stack(x)).to(dev).repeat_interleave(S, 0)
            fwd = model
            if Zm is not None:
                m_ = torch.from_numpy(Zm.get_orthogonal_selection(
                    (np.array([int(starts[d["ep"]]) + d["ctx_end"] for d in info]),)).astype(np.float32))
                fwd = functools.partial(model, memory=m_.to(dev).repeat_interleave(S, 0))
            if logs is not None:
                got = logs.gather([int(starts[d["ep"]]) + d["ctx_end"] - K + 1 for d in info], K)
                for d, m_ in zip(info, got[1]):
                    d["n_events"] = int(m_.sum())
                kw = dict(events=got[0].to(dev).repeat_interleave(S, 0), mask=got[1].to(dev).repeat_interleave(S, 0))
                if len(got) == 3:
                    kw["frames"] = got[2].to(dev).repeat_interleave(S, 0)
                fwd = functools.partial(model, **kw)
                if isinstance(model, RecurrentMemoryWM):                   # per-frame f_u from frame 0 to ctx_end
                    with torch.no_grad():
                        zr = frame_memory(model.student, _Flat(f_lat), f_act,
                                          np.array([int(starts[d["ep"]]) for d in info]),
                                          np.array([int(starts[d["ep"]]) + d["ctx_end"] for d in info]), dev, chunk=16)
                    fwd = functools.partial(model.wm, memory=zr.repeat_interleave(S, 0))
            with torch.no_grad():
                pred, _ = rollout(fwd, rep(zs)[:, :, None], torch.zeros(B, K, 1, device=dev), rep(acts),
                                  cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"],
                                  prediction_horizon=H,
                                  schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                                  generator=gen, n_history=K, history_actions=rep(ha))
            last = torch.tensor([d["hold_end"] - d["ctx_end"] - 1 for d in info for _ in range(S)], device=dev)
            idx = last[:, None] - torch.arange(N_READ - 1, -1, -1, device=dev)[None]
            lat = pred[torch.arange(B, device=dev)[:, None], idx, 0]
            for i, d in enumerate(info if a.save_video else []):
                save_frames(d, pred[i * S:(i + 1) * S, :d["hold_end"] - d["ctx_end"], 0].cpu())
        r_imag = angle_mean(read(lat).reshape(len(info), S, N_READ))
        real_idx = np.array([int(starts[d["ep"]]) + t for d in info
                             for t in range(d["hold_end"] - N_READ + 1, d["hold_end"] + 1)])
        r_real = read(torch.from_numpy(cache["latents"].get_orthogonal_selection((real_idx,)).astype(np.float32))
                      .to(dev)).reshape(len(info), N_READ)
        r_real = angle_mean(r_real)
        truth = image_tilt(g["bar_pos"].get_orthogonal_selection((real_idx,)),
                           g["bar_quat"].get_orthogonal_selection((real_idx,))).reshape(len(info), N_READ)
        truth = angle_mean(truth)
        for i, d in enumerate(info):
            t, im = float(truth[i]), r_imag[i]
            d.update(truth_deg=t, ceil_deg=float(r_real[i]), imagined=" ".join(f"{v:.1f}" for v in im),
                     abs_err=float(np.abs(angle_diff(im, t)).mean()),
                     ceil_abs_err=float(abs(angle_diff(r_real[i], t))),
                     sign_right=float(np.mean(np.sign(im) == np.sign(t))) if 5 < abs(t) < 85 else np.nan,
                     level_right=float(np.mean((np.abs(im) < 5) == (abs(t) < 5))))
            rows.append(d)
        print(f"{b0 + len(info)}/{len(events)} probes, running |err| {np.mean([r['abs_err'] for r in rows]):.1f} deg",
              flush=True)
        write(rows, out / (name + ".partial"))
    (out / (name + ".partial")).replace(out / name)
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
