"""Temporal-recall score for a drawercube v3 world model: does the imagined drawer, when reopened, hold the right cubes?

    pixi run python scripts/drawercube_recall_eval.py --tag v3 --device cuda:0
    pixi run python scripts/drawercube_recall_eval.py --tag v3red --device cuda:1

Per held-out episode (4500-4999):
  t_close = first frame at or after `loaded` with drawer_slide >= 0.115 (within 5 mm of the closed stop, 0.120)
  t_open  = first frame at or after `hidden_end` with drawer_slide < 0.115 (the drawer starts to come out)
  xi      = t_open - t_close  (frames at 20 Hz): how long the contents stay hidden = the correlation horizon
The model gets the n_history real frames ending at t_open - 1 (drawer shut, gripper on the handle) and imagines the
frames up to `first_open` (drawer fully out, arm lifted) with the real recorded actions, --samples noise draws.
The slot reader (src/drawercube/slot_reader.py, fitted by scripts/drawercube_slot_reader.py, with UNREADABLE) reads
the 4 slots of the imagined first_open frame; truth = store `content` at first_open. UNREADABLE counts as wrong.

Per episode (averaged over the draws): drawer_acc = fraction of draws with all 4 slots right; slot_acc = fraction of
the 4 x draws slot reads that are right. References on the same episodes:
  ceiling      the reader on the REAL first_open frame through the SD3 VAE (what a perfect-memory model would get)
  always empty predict an empty drawer
  prior draw   guess a drawer drawn from the training episodes' (0-4499) distribution of 4-slot contents at first_open
               (expected accuracy: P_train(true contents); per slot P_train(true slot value))
--control N (positive control): the context instead ends N frames before first_open, with the drawer already out and the
contents in view, so a working model + reader should score near the ceiling.
Writes <out>/recall_<tag>[_control].csv (one row per episode); plot with scripts/plot_drawercube_recall.py.

--run DIR evaluates another run on the same store (output recall_<tag>_<run name>[_control].csv). A P_txt run
(EventLogAdaLNWM, config has "events") gets its event log as of the last context frame: every event written at or before
ctx_end, from the same premade lists it trained with. The log stays frozen while the model imagines (no events are
written from imagined frames).

--student DIR (with a P_txt --run): the recurrent student f_u (scripts/train_recurrent_student.py, docs/ABLATIONS.md
§10) replaces the run's event encoder: f_u is rolled out over the same events (each from its 8-frame input o_tau, read
from the real frames), and the memory after the last event at or before ctx_end goes to the run's WM through AdaLN.
Output recall_<tag>_<run name>_<student dir name>[_control].csv.

A full-context run (FullContextWM, scripts/train_sd3fm_full.py; P_inf) gets the WHOLE real past as context: every
frame of the episode from 0 to ctx_end, clean. It then imagines ctx_end+1 .. first_open in chunks of 16 (staggered
16-step Euler, x-prediction), each chunk seeing every real frame and every frame it imagined before the chunk, exactly
as in training. --batch-eps is capped at 4 for these runs (rows hold up to ~1,900 frames).
"""
import functools
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drawercube.slot_reader import UNREADABLE, SlotReader, features  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402

import_adaptive_wm()
from flow_matching import rollout  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs  # noqa: E402
from world_model.models.sd3fm.recurrent_student import (EventObs, FrameRecurrentStudent, RecurrentMemoryWM,  # noqa: E402
                                                        frame_memory, frame_student_from_dir, student_from_dir)
from world_model.models.sd3fm.full_context import CLEAN, NOISY, FullContextWM, ModelConfig, block_mask_for  # noqa: E402

DATA = {"v3": ("data/drawercube_v3_train.zarr", "logdir/sd3fm/dcv3_sd3fm_h8f16_s0"),
        "v3red": ("data/drawercube_v3red_train.zarr", "logdir/sd3fm/dcv3red_sd3fm_h8f16_s0")}
SHUT = 0.115


class ZarrFrames:
    """latents[idx] for a zarr array with a torch index tensor of any shape (reads only the frames needed)."""

    def __init__(self, arr):
        self.arr = arr

    def __getitem__(self, idx):
        flat = idx.reshape(-1).numpy()
        u, inv = np.unique(flat, return_inverse=True)
        x = torch.from_numpy(self.arr.get_orthogonal_selection((u,)))
        return x[torch.from_numpy(inv)].reshape(*idx.shape, *x.shape[1:])


class _Flat:
    """ZarrFrames with each latent flattened to 1,024 numbers (what frame_memory expects)."""

    def __init__(self, zf):
        self.zf = zf

    def __getitem__(self, idx):
        x = self.zf[idx]
        return x.reshape(*idx.shape, -1)


def timing(slide, marks):
    """t_close, t_open (episode-local frames) from the drawer slide."""
    t_close = marks["loaded"] + int(np.argmax(slide[marks["loaded"]:] >= SHUT))
    assert slide[marks["hidden_end"]] >= SHUT
    t_open = marks["hidden_end"] + int(np.argmax(slide[marks["hidden_end"]:] < SHUT))
    return t_close, t_open


@torch.no_grad()
def generate_full(model, mb, steps, n_tokens, gen):
    """Generate every noisy slot from noise given the clean slots: the staggered schedule of
    scripts/train_sd3fm_full.py::generate (x-prediction, Euler), bf16 autocast."""
    noisy = mb["kind"] == NOISY
    d = torch.where(noisy, mb["pos"] - mb["start"], torch.zeros_like(mb["pos"])).float()
    x = torch.where(noisy[..., None, None, None],
                    torch.randn(mb["latents"].shape, device=noisy.device, generator=gen), mb["latents"])
    bm = block_mask_for(mb["kind"], mb["pos"], mb["start"], mb["seg"], n_tokens)
    for k in range(steps + int(d.max())):
        tau = torch.where(noisy, ((k - d) / steps).clamp(0, 1), torch.ones_like(d))
        nxt = torch.where(noisy, ((k + 1 - d) / steps).clamp(0, 1), torch.ones_like(d))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xhat = model(x, mb["actions"], tau, mb["pos"], bm).float()
        v = (xhat - x) / (1 - tau).clamp_min(1e-6)[..., None, None, None]
        x = torch.where(noisy[..., None, None, None], x + (nxt - tau)[..., None, None, None] * v, x)
    return x


def rollout_full(model, info, starts, cache, action, mean, std, S, chunk, steps, gen, dev, bucket=256, keep=None):
    """Whole-past context 0..ctx_end, imagine ctx_end+1..first_open; -> latent at first_open, (len(info) * S, C, h, w).
    keep: a list that receives every row's whole latent sequence 0..first_open (CPU), rows ordered episode, draw."""
    rows = []                                                       # one row per (episode, draw)
    for d in info:
        s0, h, fo = int(starts[d["ep"]]), d["ctx_end"], d["first_open"]
        a = (action[s0:s0 + fo].astype(np.float32) - mean) / std     # a[t] produces frame t + 1
        inc = np.concatenate([np.zeros((1, a.shape[1]), np.float32), a])   # incoming action of frames 0..fo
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
            act[i, :nc], act[i, nc:ni] = r["inc"][:nc], r["inc"][nc:ni]
        mb = {k: v.to(dev) for k, v in dict(latents=lat, actions=act, kind=kind, pos=pos, start=start, seg=seg).items()}
        x = generate_full(model, mb, steps, model.n_tokens, gen).cpu()
        for i, (r, ni) in enumerate(zip(live, n)):
            r["lat"] = torch.cat([r["lat"], x[i, len(r["lat"]):ni]])
    if keep is not None:
        keep.extend(r["lat"] for r in rows)
    return torch.stack([r["lat"][r["fo"]] for r in rows]).to(dev)


def write(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", choices=list(DATA), default="v3")
    p.add_argument("--run", default=None, help="run dir (default: the tag's P_ctx run)")
    p.add_argument("--checkpoint", default="final_ema.pt", help="file in the run dir; latest.pt uses its 'ema'")
    p.add_argument("--events", default=None, help="P_txt: override the event-list file stored in the config")
    p.add_argument("--student", default=None, help="recurrent student dir (model.pt) replacing a P_txt run's encoder")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch-eps", type=int, default=16)
    p.add_argument("--first", type=int, default=4500)
    p.add_argument("--last", type=int, default=4999)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reader-dir", default="figures/drawercube_slot_reader")
    p.add_argument("--out", default="figures/drawercube_recall")
    p.add_argument("--control", type=int, default=0,
                   help="positive control: context ends N frames before first_open (drawer already out, contents in view) "
                        "instead of at t_open - 1; writes recall_<tag>_control.csv")
    p.add_argument("--episodes", type=int, nargs="+", default=None,
                   help="evaluate only these episodes (csv gets suffix _eps) instead of --first..--last")
    p.add_argument("--save-video", action="store_true",
                   help="also save every imagined frame (decoded, uint8) per episode to <out>/frames/<csv stem>/<ep>.npz")
    a = p.parse_args()
    out, dev = ROOT / a.out, torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    store, run = DATA[a.tag]
    run = a.run or run
    g = zarr.open_group(ROOT / store, mode="r")
    ck = torch.load(ROOT / run / a.checkpoint, map_location=dev, weights_only=False)
    cfg = ck["config"]
    logs = None
    full = "chunk" in cfg["arguments"]                                      # scripts/train_sd3fm_full.py run
    if full:
        model = FullContextWM(ModelConfig(**cfg["model"]),
                              norm_before_rope=cfg["arguments"].get("norm_before_rope", False)).to(dev).eval()
        a.batch_eps = min(a.batch_eps, 4)
        torch._dynamo.config.cache_size_limit = 64
    elif cfg.get("events"):
        ev = cfg["events"]
        logs = EventLogs(ROOT / (a.events or ev["path"]), g["episode_ends"][:], ev["n_max"])
        if ev.get("key_frames"):                                           # P_key-frames: latents at event frames
            logs.attach_latents(ZarrFrames(zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")["latents"]))
        if ev.get("recurrent_student") or ev.get("frame_student"):         # stage-2 fine-tuned run
            sk = (frame_student_from_dir(ROOT / ev["frame_student"] / "model.pt") if ev.get("frame_student")
                  else student_from_dir(ROOT / ev["recurrent_student"] / "model.pt"))[0]
            model = RecurrentMemoryWM(model_config_from_checkpoint(cfg["model"]), sk,
                                      memory_dim=cfg["arguments"]["memory_dim"]).to(dev).eval()
        else:
            model = EventLogAdaLNWM(model_config_from_checkpoint(cfg["model"]), ev["n_classes"],
                                    memory_dim=cfg["arguments"]["memory_dim"],
                                    key_frames=bool(ev.get("key_frames"))).to(dev).eval()
    elif cfg.get("memory"):              # frozen per-frame memory (P_z->future etc., 2026-11-24) via AdaLN
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        model = MemoryAdaLNWM(model_config_from_checkpoint(cfg["model"]), memory_dim=cfg["memory"]["dim"]).to(dev).eval()
    else:
        model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
    Zm = None
    if cfg.get("memory"):                # the memory row of the last context frame, from the training cache
        Zm = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")[cfg["memory"]["key"]]
        src_ = cfg["memory"]["source"]
        if Zm.attrs.get("run") != src_.get("run") or Zm.attrs.get("step") != src_.get("step"):
            sys.exit(f"{cfg['memory']['key']} comes from another memory checkpoint than the WM was trained on")
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
    suffix = "" if a.run is None else "_" + Path(run).name
    student = model.student if isinstance(model, RecurrentMemoryWM) else None
    if a.student:
        assert logs is not None and student is None, "--student needs a P_txt run"
        sdir = ROOT / a.student / "model.pt"
        is_frame = torch.load(sdir, map_location="cpu", weights_only=False)["config"].get("clock") == "frame"
        student = (frame_student_from_dir if is_frame else student_from_dir)(sdir)[0].to(dev).eval()
        suffix += "_" + Path(a.student).name
    if isinstance(student, FrameRecurrentStudent):
        scache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
        f_lat = ZarrFrames(scache["latents"])
        f_act = torch.from_numpy(scache["action"][:].astype(np.float32))
    elif student is not None:
        evd = np.load(ROOT / (a.events or cfg["events"]["path"]))
        scache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
        ev_obs = EventObs(ZarrFrames(scache["latents"]), scache["action"][:], scache["episode_ends"][:],
                          evd["frame"], evd["ep_ptr"], student.act_mean.cpu())
    K = 1 if full else cfg["flow"]["n_history"]
    H = cfg["arguments"]["chunk" if full else "horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    cache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    reader = SlotReader.load(ROOT / a.reader_dir / f"reader_{a.tag}.json")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    L = [json.loads(line) for line in open(ROOT / store / "episodes.jsonl")]
    content = g["content"]

    # training prior over drawer contents at first_open
    prior = Counter(tuple(content[int(starts[e]) + L[e]["marks"]["first_open"], 0] + 1) for e in range(4500))
    n_tr = sum(prior.values())
    slot_prior = [Counter(k[s] for k in prior.elements()) for s in range(4)]

    eps = a.episodes or list(range(a.first, a.last + 1))
    name = f"recall_{a.tag}{suffix}{'_control' if a.control else ''}{'_eps' if a.episodes else ''}.csv"
    vdir = out / "frames" / Path(name).stem
    if a.save_video:
        vdir.mkdir(parents=True, exist_ok=True)
    rows = []
    gen = torch.Generator(dev).manual_seed(0)
    S = a.samples
    for b0 in range(0, len(eps), a.batch_eps):
        batch = eps[b0:b0 + a.batch_eps]
        info, zs, ha, acts = [], [], [], []
        for e in batch:
            s0, mk = int(starts[e]), L[e]["marks"]
            slide = g["drawer_slide"][s0:int(ends[e]), 0]
            t_close, t_open = timing(slide, mk)
            fo = mk["first_open"]
            h = fo - a.control if a.control else t_open - 1
            info.append(dict(ep=e, t_close=t_close, t_open=t_open, xi=t_open - t_close, ctx_end=h, first_open=fo,
                             m=int(L[e]["m"][0]), outside=int(L[e]["outside"]),
                             truth=(content[s0 + fo, 0] + 1).astype(int)))
        T = max(d["first_open"] - d["ctx_end"] for d in info)
        B = len(batch) * S
        if full:
            kept = [] if a.save_video else None
            last = rollout_full(model, info, starts, cache, g["action"], mean, std, S, H,
                                cfg["arguments"]["denoising_steps"], gen, dev, keep=kept)
            if a.save_video:                                               # frames ctx_end+1 .. first_open, per draw
                for i, d in enumerate(info):
                    n = d["first_open"] - d["ctx_end"]
                    z_ = torch.stack([kept[i * S + j][d["ctx_end"] + 1:d["first_open"] + 1] for j in range(S)])
                    fr = np.concatenate([decode_latents(vae, c.to(dev)) for c in z_.float().flatten(0, 1).split(64)])
                    np.savez_compressed(vdir / f"{d['ep']}.npz", imagined=fr.reshape(S, n, *fr.shape[1:]),
                                        ctx_end=d["ctx_end"], first_open=d["first_open"], t_close=d["t_close"],
                                        t_open=d["t_open"], K=1)
        for d in info if not full else []:
            s0, h = int(starts[d["ep"]]), d["ctx_end"]
            act = (g["action"][s0 + h - K + 1:s0 + h + T].astype(np.float32) - mean) / std
            zs.append(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32))
            ha.append(act[:K - 1])
            acts.append(act[K - 1:])
        rep = lambda x: torch.from_numpy(np.stack(x)).to(dev).repeat_interleave(S, 0)
        fwd = model
        if Zm is not None and not full:
            m_ = torch.from_numpy(Zm.get_orthogonal_selection(
                (np.array([int(starts[d["ep"]]) + d["ctx_end"] for d in info]),)).astype(np.float32))
            fwd = functools.partial(model, memory=m_.to(dev).repeat_interleave(S, 0))
        if logs is not None:                                               # log as of the last context frame
            got = logs.gather([int(starts[d["ep"]]) + d["ctx_end"] - K + 1 for d in info], K)
            for d, m_ in zip(info, got[1]):
                d["n_events"] = int(m_.sum())
            kw = dict(events=got[0].to(dev).repeat_interleave(S, 0), mask=got[1].to(dev).repeat_interleave(S, 0))
            if len(got) == 3:
                kw["frames"] = got[2].to(dev).repeat_interleave(S, 0)
            fwd = functools.partial(model, **kw)
            if isinstance(student, FrameRecurrentStudent):                 # per-frame f_u from frame 0 to ctx_end
                with torch.no_grad():
                    zr = frame_memory(student, _Flat(f_lat), f_act, np.array([int(starts[d["ep"]]) for d in info]),
                                      np.array([int(starts[d["ep"]]) + d["ctx_end"] for d in info]), dev, chunk=16)
                fwd = functools.partial(model.wm, memory=zr.repeat_interleave(S, 0))
            elif student is not None:                                      # f_u rolled over the same events
                n_ = got[1].shape[1]
                eps_b = np.array([d["ep"] for d in info])
                erows = torch.from_numpy(ev_obs.ep_ptr[eps_b][:, None] + np.arange(n_)[None]) * got[1]
                lat_, act_ = ev_obs.get(erows.reshape(-1))
                with torch.no_grad():
                    o_ = student.obs(lat_.to(dev), act_.to(dev)).reshape(len(info), n_, -1)
                    zr = student.rollout(o_, got[1].to(dev))[torch.arange(len(info)), got[1].sum(1).to(dev)]
                fwd = functools.partial(model.wm, memory=zr.repeat_interleave(S, 0))
        if full:
            imag = decode_latents(vae, last)
        else:
            with torch.no_grad():
                pred, _ = rollout(fwd, rep(zs)[:, :, None], torch.zeros(B, K, 1, device=dev), rep(acts),
                                  cfg["flow"]["prediction_type"], cfg["arguments"]["denoising_steps"],
                                  prediction_horizon=H,
                                  schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep",
                                  generator=gen, n_history=K, history_actions=rep(ha))
            idx = torch.tensor([d["first_open"] - d["ctx_end"] - 1 for d in info for _ in range(S)], device=dev)
            imag = decode_latents(vae, pred[torch.arange(B, device=dev), idx, 0].float())
            if a.save_video:                                               # frames ctx_end+1 .. first_open, per draw
                for i, d in enumerate(info):
                    n = d["first_open"] - d["ctx_end"]
                    z_ = pred[i * S:(i + 1) * S, :n, 0].float().flatten(0, 1)
                    fr = np.concatenate([decode_latents(vae, c) for c in z_.split(64)])
                    np.savez_compressed(vdir / f"{d['ep']}.npz", imagined=fr.reshape(S, n, *fr.shape[1:]),
                                        ctx_end=d["ctx_end"], first_open=d["first_open"], t_close=d["t_close"],
                                        t_open=d["t_open"], K=K)
        real = decode_latents(vae, torch.from_numpy(np.stack(
            [cache["latents"][int(starts[d["ep"]]) + d["first_open"]] for d in info]).astype(np.float32)).to(dev))
        r_imag = reader.read(features(imag)).reshape(len(batch), S, 4)
        r_real = reader.read(features(real))
        for i, d in enumerate(info):
            t = d.pop("truth")
            ok = r_imag[i] == t
            d.update(truth="".join(map(str, t)), drawer_acc=ok.all(1).mean(), slot_acc=ok.mean(),
                     unreadable=(r_imag[i] == UNREADABLE).mean(),
                     imagined=" ".join("".join(map(str, r)) for r in r_imag[i]), real_read="".join(map(str, r_real[i])),
                     ceil_drawer=float((r_real[i] == t).all()), ceil_slot=(r_real[i] == t).mean(),
                     empty_drawer=float((t == 0).all()), empty_slot=(t == 0).mean(),
                     prior_drawer=prior[tuple(t)] / n_tr, prior_slot=np.mean([slot_prior[s][t[s]] / n_tr for s in range(4)]))
            rows.append(d)
        print(f"{b0 + len(batch)}/{len(eps)} eps, running drawer acc {np.mean([r['drawer_acc'] for r in rows]):.3f}", flush=True)
        write(rows, out / (name + ".partial"))                          # survives a kill; renamed when complete
    (out / (name + ".partial")).replace(out / name)
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
