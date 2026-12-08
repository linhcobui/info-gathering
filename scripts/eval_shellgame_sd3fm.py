"""Shell-game eval v2 (the standard score, docs/SHELLGAME_DATA.md section 5) for SD3-latent flow world models:
P_ctx (WorldModel, 8-frame window) and P_txt / P_key-frames (EventLogAdaLNWM, event log as of the context end).

    pixi run python scripts/eval_shellgame_sd3fm.py --run logdir/sd3fm/sg04s_sd3fm_h8f16_s0 --max-swaps 4
    pixi run python scripts/eval_shellgame_sd3fm.py --run logdir/sd3fm/sg04s_sd3fm_ptxt_s0 --max-swaps 4 \
        --eval-events outputs/event_memory/g1_sg04s/student/<tag>/events_shellgame_eval_v2_k*_G*.npz

Per eval-v2 episode (data/shellgame_eval_v2.zarr, n_swaps <= --max-swaps): the model gets the last 8 real context
frames (SD3 latents of the 64 px BOX cache; the context ends on the last swap frame) and their actions; a memory model
also gets the event log written by the student up to the last context frame (labelled on the eval store's own SD3
cache). It then imagines each single-cup branch (lift 8 frames, rest 4) K = 16 times with the branch's actions; the
frames are decoded with the SD3 VAE (64 px) and the frozen detector (info_gathering.shellgame_score) says ball / no
ball per rollout; p_hat = fraction of K; answer ball iff p_hat >= 1/2. Rows, F1 on yes and exact find per swap count
and bucket with 95% bootstrap CIs (shellgame_score.summarize_v2); the 4-swap episodes are also split by whether their
swap sequence was in training (--train-config swap_subset).

P_SMT (run config has `memory`, 2026-11-17): MemoryAdaLNWM; memory = the frozen SMT teacher's z at the last context
frame, read from the same key in the eval latent cache (scripts/cache_smt_memory.py; must come from the same SMT run).

Branch actions follow the store convention: action[t] is taken at frame t and produces frame t+1, so the actions fed
for branch frames 0..L-1 are [last context action, branch_action[0..L-2]] (shellgame_score.branch_prev_actions).
Writes <run>/eval_shellgame_v2_n0<max>/: per_question.csv, per_n.csv, buckets.csv, summary.json.
"""
import argparse
import csv
import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from info_gathering.shellgame import allowed_sequences  # noqa: E402
from info_gathering.shellgame_score import (STANDARD_K, ShellgameEvalV2, majority_vote, slot_ball_pixels,  # noqa: E402
                                            summarize_v2)
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="final_ema.pt", help="file in the run dir (latest.pt: its 'ema')")
    p.add_argument("--zarr", default="data/shellgame_eval_v2.zarr")
    p.add_argument("--latents", default="data/cache/shellgame_eval_v2_sd3_64px.zarr")
    p.add_argument("--eval-events", default=None, help="memory models: the student's event lists for the eval store")
    p.add_argument("--train-config", default="configs/shellgame/train04s.yaml")
    p.add_argument("--max-swaps", type=int, default=4)
    p.add_argument("--K", type=int, default=STANDARD_K)
    p.add_argument("--batch-eps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = torch.device(a.device)
    run = ROOT / a.run
    ck = torch.load(run / a.checkpoint, map_location=dev, weights_only=False)
    cfg = ck["config"]
    lat = zarr.open_group(str(ROOT / a.latents), mode="r")
    ends = lat["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    logs, Zm = None, None
    if cfg.get("memory"):
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        mk = cfg["memory"]["key"]
        if mk not in lat:
            sys.exit(f"{a.latents} has no {mk}: run scripts/cache_smt_memory.py on it")
        got_run, want_run = lat[mk].attrs.get("run"), cfg["memory"]["source"].get("run")
        if got_run != want_run or lat[mk].attrs.get("step") != cfg["memory"]["source"].get("step"):
            sys.exit(f"eval memory from {got_run} (step {lat[mk].attrs.get('step')}) != training memory {want_run}")
        Zm = torch.from_numpy(lat[mk][:])
        model = MemoryAdaLNWM(model_config_from_checkpoint(cfg["model"]), memory_dim=cfg["memory"]["dim"])
    elif cfg.get("events"):
        if not a.eval_events:
            sys.exit("this is a memory model: pass --eval-events (student lists for the eval store)")
        ev = cfg["events"]
        logs = EventLogs(ROOT / a.eval_events, ends, ev["n_max"])
        if ev.get("key_frames"):
            logs.attach_latents(torch.from_numpy(lat["latents"][:]))
        model = EventLogAdaLNWM(model_config_from_checkpoint(cfg["model"]), ev["n_classes"],
                                memory_dim=cfg["arguments"]["memory_dim"], key_frames=bool(ev.get("key_frames")))
    else:
        model = WorldModel(model_config_from_checkpoint(cfg["model"]))
    model = model.to(dev).eval()
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    vae = load_vae(lat.attrs["vae"], str(dev), lat.attrs.get("vae_revision"))

    z = zarr.open_group(str(ROOT / a.zarr), mode="r")
    n_swaps = z["n_swaps"][:]
    eps = np.flatnonzero(n_swaps <= a.max_swaps)
    E = ShellgameEvalV2(ROOT / a.zarr, 64, str(ROOT / "data/cache"), episodes=eps)
    assert np.array_equal(np.asarray(E.data.lengths), np.diff(np.r_[0, ends])), "latent cache != eval store"
    tcfg = yaml.safe_load(open(ROOT / a.train_config))
    sub = tcfg.get("swap_subset")
    seen = {tuple(map(tuple, q)) for n in range(int(tcfg["max_swaps"]) + 1) for q in allowed_sequences(n, sub)}
    pairs = z["swap_pairs"][:]
    seq_of = {int(e): tuple(tuple(int(x) for x in pr) for pr in pairs[e][:n_swaps[e]]) for e in eps}

    nb, L = E.branch_action.shape[1], E.branch_action.shape[2]
    act = lat["action"][:].astype(np.float32)
    real_px = dict(zip(E.episodes.tolist(), E.real_pixels()))
    gen = torch.Generator(dev).manual_seed(a.seed)
    rows = []
    for b0 in range(0, len(eps), a.batch_eps):
        batch = eps[b0:b0 + a.batch_eps]
        B = len(batch)
        zs, ha, ba, starts_w = [], [], [], []
        for e in batch:
            c, s0 = int(E.context_len[e]), int(starts[e])
            zs.append(lat["latents"][s0 + c - K:s0 + c].astype(np.float32))
            hist = (act[s0 + c - K:s0 + c] - mean) / std                       # actions at the 8 context frames
            ha.append(hist[:K - 1])
            br = (np.concatenate([np.repeat(act[s0 + c - 1][None, None], nb, 0), E.branch_action[e][:, :-1]], 1)
                  - mean) / std                                                 # (nb, L, A): [last ctx action, branch]
            ba.append(br)
            starts_w.append(s0 + c - K)
        R = B * nb * a.K
        zt = torch.from_numpy(np.stack(zs)).to(dev).repeat_interleave(nb * a.K, 0)[:, :, None]
        hat = torch.from_numpy(np.stack(ha)).to(dev).repeat_interleave(nb * a.K, 0)
        bat = torch.from_numpy(np.stack(ba)).to(dev)                              # (B, nb, L, A)
        bat = bat[:, :, None].expand(B, nb, a.K, L, bat.shape[-1]).reshape(R, L, -1)
        fwd = model
        if logs is not None:
            got = logs.gather(starts_w, K)
            kw = dict(events=got[0].to(dev).repeat_interleave(nb * a.K, 0),
                      mask=got[1].to(dev).repeat_interleave(nb * a.K, 0))
            if len(got) == 3:
                kw["frames"] = got[2].to(dev).repeat_interleave(nb * a.K, 0)
            fwd = functools.partial(model, **kw)
        if Zm is not None:                                                        # z at the last context frame
            m = Zm[torch.as_tensor(np.asarray(starts_w)) + K - 1].to(dev).float()
            fwd = functools.partial(model, memory=m.repeat_interleave(nb * a.K, 0))
        with torch.no_grad():
            pred, _ = rollout(fwd, zt, torch.zeros(R, K, 1, device=dev), bat, cfg["flow"]["prediction_type"],
                              cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                              schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep", generator=gen,
                              n_history=K, history_actions=hat)
            flat = pred[:, :L, 0].reshape(R * L, *pred.shape[-3:]).float()
            rgb = np.concatenate([decode_latents(vae, flat[i:i + 256]) for i in range(0, len(flat), 256)])
        frames = torch.from_numpy(rgb).float().div(255).reshape(B, nb, a.K, L, *rgb.shape[1:])
        px = torch.stack([torch.stack([slot_ball_pixels(frames[:, s, k, E.up:E.up + E.shown], s, E.threshold, E.cols)
                                       .float().mean(-1) for k in range(a.K)], -1) for s in range(nb)], 1).numpy()
        ball = px >= E.min_pixels                                                  # (B, nb, K)
        vote = majority_vote(ball)
        for i, e in enumerate(batch.tolist()):
            for s in range(nb):
                rows.append({"episode": e, "n_swaps": int(n_swaps[e]), "slot": s, "context_len": int(E.context_len[e]),
                             "ball_start": int(E.ball_start[e]), "final_slot": int(E.final_slot[e]),
                             "label": bool(E.ball_here[e, s]), "K": a.K, "n_ball": int(ball[i, s].sum()),
                             "p_hat": float(ball[i, s].mean()), "majority_ball": bool(vote[i, s]),
                             "sample0_ball": bool(ball[i, s, 0]), "mean_pixels": float(px[i, s].mean()),
                             "real_pixels": float(real_px[e][s]), "real_ball": bool(real_px[e][s] >= E.min_pixels),
                             "seq_seen": seq_of[e] in seen,
                             "n_events": None if logs is None else int(got[1][i].sum())})
        print(f"{b0 + B}/{len(eps)} episodes", flush=True)

    out = Path(a.out) if a.out else run / f"eval_shellgame_v2_n0{a.max_swaps}{'' if a.seed == 0 else f'_seed{a.seed}'}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per_n, buckets = summarize_v2(rows)
    for name, recs in (("per_n", per_n), ("buckets", buckets)):
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)
    split = {}
    for tag, keep in (("4swap_seen", lambda r: r["n_swaps"] == 4 and r["seq_seen"]),
                      ("4swap_unseen", lambda r: r["n_swaps"] == 4 and not r["seq_seen"])):
        rr = [r for r in rows if keep(r)]
        if rr:
            _, bk = summarize_v2(rr, sources=("majority",))
            split[tag] = next(b for b in bk if b["bucket"].startswith("0-") or True)
    summary = dict(run=str(a.run), checkpoint=a.checkpoint, K=a.K, seed=a.seed, max_swaps=a.max_swaps,
                   n_episodes=len(eps), eval_events=a.eval_events,
                   per_n={r["n_swaps"]: dict(f1=r["f1"], exact_find=r["exact_find"], n=r["n_episodes"])
                          for r in per_n if r["source"] == "majority"},
                   real_per_n={r["n_swaps"]: dict(f1=r["f1"], exact_find=r["exact_find"])
                               for r in per_n if r["source"] == "real"},
                   four_swap_split={k: dict(f1=v["f1"], exact_find=v["exact_find"], n=v["n_episodes"])
                                    for k, v in split.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
