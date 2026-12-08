"""Shell-game score for the SD3-latent flow world models on the TRAINED lengths (0-3 swaps) of eval v2, against the
correlation horizons xi_min / xi_max.

    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/sg3_sd3fm_h8f16_s0 --device cuda:1
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/sg3_sd3fm_full_s0 --device cuda:1 [--checkpoint step_140000.pt]

Episodes: data/shellgame_eval_v2.zarr with n_swaps <= --max-swaps (default 3: 3 + 9 + 27 + 64 = 103 episodes, 309
questions); context latents from data/cache/shellgame_eval_v2_sd3_64px.zarr (scripts/cache_sd3_latents.py).
Standard eval-v2 scoring (docs/SHELLGAME_DATA.md section 5), as for DreamerV3:
  1. context = the real frames up to the last swap frame (context_len frames). P_ctx (scripts/train_sd3fm.py run) sees
     the last n_history = 8 of them; P_{inf, ctx = h_t} (scripts/train_sd3fm_full.py run) sees all of them.
  2. each of the 3 single-cup branches (branches/action: lift for 8 frames, rest 4) is imagined K = 16 times with the
     real branch actions (16-step Euler, staggered, x-prediction, generator seed --seed), decoded by the SD3 decoder.
  3. detector (info_gathering.shellgame_score): ball-coloured pixels in the lifted cup's column band, mean over branch
     frames 4-7 >= 10 -> ball. p_hat = fraction of the K rollouts; answer "ball" iff p_hat >= 1/2.
Correlation horizons per episode (frames at 20 Hz), recall time t_recall = context_len + 4 (first scored branch frame):
  xi_max = t_recall - t_first: t_first = first context frame where the detector sees the ball under its start cup
           (the reveal; frame 3 in every episode)
  xi_min = t_recall - t_last:  t_last = the later of the last reveal frame showing the ball (frame 12) and the last
           frame of the last swap that moved the ball's cup (swap i fills frames 14 + 6(i-1) .. 13 + 6i)
Writes <run>/eval_shellgame/v2_n0-<max>_k<K>[_<checkpoint stem>]/per_question.csv; plot with
scripts/plot_shellgame_sd3_xi.py.

--store wait04: the eval-wait store (scripts/generate_shellgame_eval_wait.py: the same 167 episodes with still frames
after the last swap, spread evenly over xi_min); output dir wait04_k<K>[...]. P_txt / P_key-frames runs (train_sd3fm.py
--events) need --events. P_SMT runs (config `memory`) read the frozen SMT z of the last context frame from the store's
latent cache (scripts/cache_smt_memory.py must have been run on it with the same SMT checkpoint). Event-log runs
(--events) need --events: the student's event lists for that store (event_memory_student.py label --cache ...); the
model gets the log written up to the last context frame, as in training.
"""
import argparse
import csv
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
from info_gathering.shellgame_score import DETECTOR, slot_ball_pixels  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs  # noqa: E402
from world_model.models.sd3fm.recurrent_student import RecurrentMemoryWM, frame_memory, frame_student_from_dir  # noqa: E402
from world_model.models.sd3fm.full_context import (CLEAN, NOISY, FullContextWM, ModelConfig,  # noqa: E402
                                                    block_mask_for)

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402

STORES = {"v2": "shellgame_eval_v2", "wait04": "shellgame_eval_wait04",      # data/<name>.zarr + its caches
          "infer_a": "shellgame_infer", "infer_b": "shellgame_infer",         # inference axis (docs/SHELLGAME_DATA.md)
          "lifts_seen": "shellgame_lifts_seen", "lifts_unseen": "shellgame_lifts_unseen",   # real end lifts (build_shellgame_lift_stores.py)
          "slack4": "shellgame_eval_slack4",       # 4 swaps with random slack between swaps (generate_shellgame_eval_slack4.py)
          "wait4u": "shellgame_eval_wait4u",
          "wait4s": "shellgame_eval_wait4s",
          "nowait4u": "shellgame_eval_nowait4u",
          "infer_nolift": "shellgame_infer_nolift",
          "infer4u": "shellgame_infer4u"}   # unseen 4-swap pairs x [no lift + 2 empty start lifts] (generate_shellgame_infer4u.py)


class _InferA:
    """Infer store, part A (one empty start lift seen, 3 branches): per-episode keys from the a/ group, frames from the
    root store (A episode i = the first a/context_len frames of root episode a/episode[i])."""
    ROOT_KEYS = ("action", "episode_ends", "rgb", "phase", "ball_slot")

    def __init__(self, g):
        self.g, self.a = g, g["a"]
        self.episode = self.a["episode"][:]

    def __getitem__(self, k):
        return self.g[k] if k in self.ROOT_KEYS else self.a[k]

    def __contains__(self, k):
        return k in self.ROOT_KEYS or k in self.a
UP, SHOWN = 4, 4                                                           # branch lift: frames 4-7 are scored
REVEAL_LAST, SWAP0, SWAP_LEN = 12, 14, 6


@torch.no_grad()
def generate_full(model, mb, steps, gen):
    """Every noisy slot from noise given the clean slots (staggered schedule of train_sd3fm_full.generate)."""
    noisy = mb["kind"] == NOISY
    d = torch.where(noisy, mb["pos"] - mb["start"], torch.zeros_like(mb["pos"])).float()
    x = torch.where(noisy[..., None, None, None],
                    torch.randn(mb["latents"].shape, device=noisy.device, generator=gen), mb["latents"])
    bm = block_mask_for(mb["kind"], mb["pos"], mb["start"], mb["seg"], model.n_tokens)
    for k in range(steps + int(d.max())):
        tau = torch.where(noisy, ((k - d) / steps).clamp(0, 1), torch.ones_like(d))
        nxt = torch.where(noisy, ((k + 1 - d) / steps).clamp(0, 1), torch.ones_like(d))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xhat = model(x, mb["actions"], tau, mb["pos"], bm).float()
        v = (xhat - x) / (1 - tau).clamp_min(1e-6)[..., None, None, None]
        x = torch.where(noisy[..., None, None, None], x + (nxt - tau)[..., None, None, None] * v, x)
    return x


def horizons(g, e, rgb64, starts):
    """xi_min, xi_max, t_first, t_last for episode e (see module docstring)."""
    s0, L, b = int(starts[e]), int(g["context_len"][e]), int(g["ball_start"][e])
    px = slot_ball_pixels(torch.from_numpy(rgb64[s0:s0 + L].astype(np.float32) / 255), b).numpy()
    seen = np.flatnonzero(px >= DETECTOR["min_pixels"])
    t_first, t_reveal = int(seen[0]), int(seen[-1])
    assert t_reveal == REVEAL_LAST, (e, t_reveal)
    slot, t_last = b, t_reveal
    for i, (p, q) in enumerate(g["swap_pairs"][e][:int(g["n_swaps"][e])], start=1):
        if slot in (p, q):
            slot = q if slot == p else p
            t_last = SWAP0 + SWAP_LEN * i - 1
    assert slot == int(g["final_slot"][e]), e
    t_recall = L + UP
    return t_recall - t_last, t_recall - t_first, t_first, t_last


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="final_ema.pt")
    p.add_argument("--max-swaps", type=int, default=3)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-eps", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--store", choices=sorted(STORES), default="v2")
    p.add_argument("--events", default=None, help="P_txt / P_key-frames: student event lists for --store")
    p.add_argument("--episodes", default=None, help="comma list: score only these episodes and save their imagined "
                   "frames (frames.npz) for a gallery; output dir gets the suffix _gallery")
    a = p.parse_args()
    STORE, CACHE, RGB64 = (f"data/{STORES[a.store]}.zarr", f"data/cache/{STORES[a.store]}_sd3_64px.zarr",
                           f"data/cache/{STORES[a.store]}_64px.zarr")
    dev = torch.device(a.device)
    run = ROOT / a.run
    ck = torch.load(run / a.checkpoint, map_location=dev, weights_only=False)
    cfg = ck["config"]
    full = "chunk" in cfg["arguments"]                                      # scripts/train_sd3fm_full.py run
    if full:
        model = FullContextWM(ModelConfig(**cfg["model"]), norm_before_rope=cfg["arguments"].get("norm_before_rope", False))
        torch._dynamo.config.cache_size_limit = 64
    elif cfg.get("events"):
        if not a.events:
            sys.exit("memory model: pass --events (the student's event lists for this store)")
        ev = cfg["events"]
        if ev.get("frame_student"):                                       # P_txt+ft, per-frame (docs/ABLATIONS.md §10)
            model = RecurrentMemoryWM(model_config_from_checkpoint(cfg["model"]),
                                      frame_student_from_dir(ROOT / ev["frame_student"] / "model.pt")[0],
                                      memory_dim=cfg["arguments"]["memory_dim"])
        else:
            model = EventLogAdaLNWM(model_config_from_checkpoint(cfg["model"]), ev["n_classes"],
                                    memory_dim=cfg["arguments"]["memory_dim"], key_frames=bool(ev.get("key_frames")))
    elif cfg.get("smt_finetune"):                                         # SMT fine-tuned with the WM (§11)
        from world_model.models.smt_sd3.finetune import SmtFinetuneWM
        from world_model.models.smt_sd3.model import smt_from_checkpoint
        smt0, _ = smt_from_checkpoint(ROOT / cfg["smt_finetune"]["run"] / "final.pt")
        model = SmtFinetuneWM(model_config_from_checkpoint(cfg["model"]), smt0, mode=cfg["smt_finetune"]["mode"],
                              b_dim=int(cfg["smt_finetune"].get("b_dim") or 0))
    elif cfg.get("memory"):                                               # P_SMT (docs/ABLATIONS.md §11)
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        model = MemoryAdaLNWM(model_config_from_checkpoint(cfg["model"]), memory_dim=cfg["memory"]["dim"])
    else:
        model = WorldModel(model_config_from_checkpoint(cfg["model"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    model = model.to(dev).eval()
    steps = cfg["arguments"]["denoising_steps"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))

    g, c = zarr.open_group(ROOT / STORE, mode="r"), zarr.open_group(ROOT / CACHE, mode="r")
    assert c.attrs.get("complete"), CACHE
    rgb64 = zarr.open_group(ROOT / RGB64, mode="r")["rgb"]
    vae = load_vae(c.attrs["vae"], str(dev), c.attrs.get("vae_revision"))
    starts = np.r_[0, g["episode_ends"][:-1]]
    if a.store == "infer_a":
        g = _InferA(g)
        starts = starts[g.episode]                                         # A episode -> its root episode's start
    logs = None
    if cfg.get("events"):
        assert np.array_equal(c["episode_ends"][:], g["episode_ends"][:]), "latent cache != store"
        # n_max only pads; the eval-v2 file also holds long (up to 30-swap) episodes whose logs exceed the training
        # n_max, so pad to the longest log in the file (episodes scored here are checked against the training n_max)
        longest = int(np.diff(np.load(ROOT / a.events)["ep_ptr"]).max())
        logs = EventLogs(ROOT / a.events, c["episode_ends"][:], max(cfg["events"]["n_max"], longest))
        if cfg["events"].get("key_frames"):
            logs.attach_latents(torch.from_numpy(c["latents"][:]))
    Zm = None
    if cfg.get("memory"):                       # frozen SMT teacher z per frame, from THIS store's latent cache
        mk = cfg["memory"]["key"]
        if mk not in c:
            sys.exit(f"{CACHE} has no {mk}: run scripts/cache_smt_memory.py on it")
        src = cfg["memory"]["source"]
        if c[mk].attrs.get("run") != src.get("run") or c[mk].attrs.get("step") != src.get("step"):
            sys.exit(f"{CACHE}/{mk} comes from another SMT checkpoint than the WM was trained on")
        Zm = torch.from_numpy(c[mk][:])
    eps = np.flatnonzero(g["n_swaps"][:] <= a.max_swaps)
    if a.episodes:
        eps = np.array([int(x) for x in a.episodes.split(",")])
    saved = []
    br_act = g["branches/action"]                                          # (E, 3, 12, 3)
    here = g["branches/ball_here"]                                         # (E, 3)
    K, NB, LB = a.K, br_act.shape[1], br_act.shape[2]
    gen = torch.Generator(dev).manual_seed(a.seed)
    rows = []
    f_lat = f_act = None
    for b0 in range(0, len(eps), a.batch_eps):
        batch = [int(e) for e in eps[b0:b0 + a.batch_eps]]
        ctx, inc = [], []                                                  # per episode
        for e in batch:
            s0, L = int(starts[e]), int(g["context_len"][e])
            z = torch.from_numpy(c["latents"][s0:s0 + L].astype(np.float32))
            act = (g["action"][s0:s0 + L].astype(np.float32) - mean) / std      # act[t] produces frame t + 1
            ba = (br_act[e].astype(np.float32) - mean) / std                       # (3, 12, A)
            # action producing branch frame j: j = 0 the last context action, j >= 1 branch action j - 1
            fut = np.concatenate([np.repeat(act[None, -1:], NB, 0), ba[:, :-1]], 1)  # (3, 12, A)
            ctx.append((z, act))
            inc.append(fut)
        # rollouts ordered episode, branch, draw
        R = len(batch) * NB * K
        if full:
            n = [len(z) + LB for z, _ in ctx]
            cap = -(-max(n) // 16) * 16
            kind = torch.zeros(R, cap, dtype=torch.long)
            pos = torch.zeros(R, cap, dtype=torch.long)
            start = torch.full((R, cap), -1, dtype=torch.long)
            seg = torch.full((R, cap), -1, dtype=torch.long)
            lat = torch.zeros(R, cap, *ctx[0][0].shape[1:])
            acts = torch.zeros(R, cap, len(mean))
            r = 0
            for (z, act), fut in zip(ctx, inc):
                L = len(z)
                incoming = np.concatenate([np.zeros((1, len(mean)), np.float32), act[:-1]])  # frames 0..L-1
                for s in range(NB):
                    for _ in range(K):
                        kind[r, :L], kind[r, L:L + LB] = CLEAN, NOISY
                        pos[r, :L + LB] = torch.arange(L + LB)
                        start[r, L:L + LB] = L
                        seg[r, :L + LB] = 0
                        lat[r, :L] = z
                        acts[r, :L] = torch.from_numpy(incoming)
                        acts[r, L:L + LB] = torch.from_numpy(fut[s])
                        r += 1
            mb = {k: v.to(dev) for k, v in dict(latents=lat, actions=acts, kind=kind, pos=pos, start=start,
                                                 seg=seg).items()}
            x = generate_full(model, mb, steps, gen)
            Ls = torch.tensor([len(z) for z, _ in ctx for _ in range(NB * K)], device=dev)
            idx = Ls[:, None] + torch.arange(LB, device=dev)[None]
            imag = x[torch.arange(R, device=dev)[:, None], idx]                   # (R, 12, C, h, w)
        else:
            H, Kh = cfg["arguments"]["horizon"], cfg["flow"]["n_history"]
            zc = torch.stack([z[-Kh:] for z, _ in ctx]).repeat_interleave(NB * K, 0)            # (R, 8, C, h, w)
            ha = torch.from_numpy(np.stack([act[-Kh:-1] for _, act in ctx])).repeat_interleave(NB * K, 0)
            fa = torch.from_numpy(np.stack(inc)).repeat_interleave(K, 1).reshape(R, LB, -1)      # (R, 12, A)
            fwd, n_ev = model, [None] * len(batch)
            if logs is not None:                     # the log as of the last context frame (window start + 7)
                got = logs.gather([int(starts[e]) + int(g["context_len"][e]) - Kh for e in batch], Kh)
                n_ev = got[1].sum(1).tolist()
                assert max(n_ev) <= cfg["events"]["n_max"], "a scored log is longer than any seen in training"
                kw = dict(events=got[0].to(dev).repeat_interleave(NB * K, 0),
                          mask=got[1].to(dev).repeat_interleave(NB * K, 0))
                if len(got) == 3:
                    kw["frames"] = got[2].to(dev).repeat_interleave(NB * K, 0)
                fwd = functools.partial(model, **kw)
                if isinstance(model, RecurrentMemoryWM):                   # per-frame f_u, frame 0 .. last context frame
                    if f_lat is None:
                        f_lat = torch.from_numpy(c["latents"][:]).reshape(len(c["latents"]), -1)
                        f_act = torch.from_numpy(g["action"][:].astype(np.float32))
                    with torch.no_grad():
                        zr = frame_memory(model.student, f_lat, f_act, np.array([int(starts[e]) for e in batch]),
                                          np.array([int(starts[e]) + int(g["context_len"][e]) - 1 for e in batch]), dev)
                    fwd = functools.partial(model.wm, memory=zr.repeat_interleave(NB * K, 0))
            if cfg.get("smt_finetune"):              # fine-tuned SMT: memory from the context prefix 0 .. L-1
                Lm = max(int(g["context_len"][e]) for e in batch)
                Wm = max(model.smt.window, Lm)
                rows_l = torch.stack([torch.from_numpy(c["latents"][int(starts[e]) + np.minimum(np.arange(Wm), int(g["context_len"][e]) - 1)]) for e in batch])
                rows_a = torch.stack([torch.from_numpy(g["action"][int(starts[e]) + np.minimum(np.arange(Wm), int(g["context_len"][e]) - 1)].astype(np.float32)) for e in batch])
                tl = torch.tensor([int(g["context_len"][e]) - 1 for e in batch], device=dev)
                if Wm > model.smt.window:
                    sys.exit("an eval prefix is longer than the SMT window")
                with torch.no_grad():
                    m, _ = model.memory(rows_l.to(dev), rows_a.to(dev), tl)
                fwd = functools.partial(model.wm, memory=m.float().repeat_interleave(NB * K, 0))
            if Zm is not None:                       # P_SMT: z at the last context frame
                m = Zm[torch.as_tensor([int(starts[e]) + int(g["context_len"][e]) - 1 for e in batch])]
                fwd = functools.partial(model, memory=m.to(dev).float().repeat_interleave(NB * K, 0))
            with torch.no_grad():
                pred, _ = rollout(fwd, zc[:, :, None].to(dev), torch.zeros(R, Kh, 1, device=dev), fa.to(dev),
                                  cfg["flow"]["prediction_type"], steps, prediction_horizon=H,
                                  schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                                  generator=gen, n_history=Kh, history_actions=ha.to(dev))
            imag = pred[:, :, 0].float()
        frames = []
        flat = imag.reshape(-1, *imag.shape[2:])
        for i in range(0, len(flat), 64):
            frames.append(torch.from_numpy(decode_latents(vae, flat[i:i + 64])))
        frames = torch.cat(frames).float().div(255).reshape(len(batch), NB, K, LB, 64, 64, 3)
        if a.episodes:
            saved.append((frames * 255).round().byte().numpy())
        for i, e in enumerate(batch):
            if a.store.startswith("infer"):                                # the ball is never shown: no xi
                xi_min = xi_max = t_first = t_last = None
            else:
                xi_min, xi_max, t_first, t_last = horizons(g, e, rgb64, starts)
                assert "xi_min" not in g or xi_min == int(g["xi_min"][e]), (e, xi_min, int(g["xi_min"][e]))
            for s in range(NB):
                slot = int(g["branches/slot"][e][s])                       # B: the two slots != end_slot
                px = slot_ball_pixels(frames[i, s, :, UP:UP + SHOWN], slot).float().mean(-1).numpy()   # (K,)
                ball = px >= DETECTOR["min_pixels"]
                rows.append(dict(ep=e, n_swaps=int(g["n_swaps"][e]), context_len=int(g["context_len"][e]),
                                 start_action="".join(map(str, g["start_action"][e])), ball_start=int(g["ball_start"][e]),
                                 final_slot=int(g["final_slot"][e]), slot=slot, ball_here=bool(here[e, s]),
                                 elim_slot=int(g["elim_slot"][e]) if "elim_slot" in g else -1,
                                 case=int(g["case"][e]) if "case" in g else -1,
                                 p_hat=float(ball.mean()), answer=bool(2 * ball.sum() >= K), sample0=bool(ball[0]),
                                 mean_px=float(px.mean()), xi_min=xi_min, xi_max=xi_max, t_first=t_first, t_last=t_last,
                                 wait=int(g["wait"][e]) if "wait" in g else 0,
                                 n_events=None if full or logs is None else int(n_ev[i])))
        print(f"{b0 + len(batch)}/{len(eps)} episodes", flush=True)
    out = run / "eval_shellgame" / ((f"v2_n0-{a.max_swaps}" if a.store == "v2" else a.store) + f"_k{K}" + ("" if a.checkpoint == "final_ema.pt"
                                                                     else "_" + Path(a.checkpoint).stem)
                                    + ("_gallery" if a.episodes else ""))
    out.mkdir(parents=True, exist_ok=True)
    if a.episodes:      # (E, branch, draw, frame, 64, 64, 3) uint8
        np.savez_compressed(out / "frames.npz", frames=np.concatenate(saved), episodes=eps)
    with open(out / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    q = rows
    tp = sum(r["answer"] and r["ball_here"] for r in q)
    fp = sum(r["answer"] and not r["ball_here"] for r in q)
    fn = sum(not r["answer"] and r["ball_here"] for r in q)
    ex = np.mean([all(r["answer"] == r["ball_here"] for r in q if r["ep"] == e) for e in eps])
    summary = dict(run=str(a.run), store=STORE, events=a.events, checkpoint=a.checkpoint, step=int(ck.get("step", -1)), K=K, seed=a.seed,
                   episodes=int(len(eps)), questions=len(q), f1=2 * tp / max(1, 2 * tp + fp + fn), exact_find=float(ex))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
