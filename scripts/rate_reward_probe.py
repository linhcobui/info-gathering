"""Rate annealing, generalisation of the memory (docs/RATE_ANNEALING.md section 5, "generalisation"): the forward
reward classifier of scripts/reward_mlp_probe.py, on ANY checkpoint (final / stage_* / step_*, det or Gaussian),
with the memory computed in RAM (no smt_z cache needed; nothing is ever written into a zarr) and bootstrap CIs.

What is trained on what (no privileged information enters the probe):
  The MLP f(m_t, o_t, a_t) -> r_{t+1} is trained ONLY on the per-frame reward r (cache `reward`: 1 iff the ball is
  visible under a lifted cup), the signal the memory itself was trained on. State labels (ball cup, start_shown,
  phase, eval v2's `ball_here`, swap counts / seen orders) are used ONLY to score and to group the scores.

Definitions (identical to scripts/reward_mlp_probe.py unless marked NEW):
  m_t    the memory after frame t: det z_t, or for memory="gauss" the belief centre mu_t = g * r_t (NEW: gauss).
         Training-store frames: teacher over frames 0..t of t's episode, bf16 autocast, stored float16, as
         scripts/cache_smt_memory.py (NEW: computed in RAM, prefixes batched without padding; same function, only
         bf16 rounding differs). Eval v2 queries: fp32 teacher, cast to float16, exactly as reward_mlp_probe.py.
  o_t    SD3 latent of frame t standardised with the checkpoint's own statistics (1,024 numbers, float16)
  a_t    action taken at frame t (3 raw bits)
  r_t+1  reward of the next frame; frames whose t+1 is outside the episode are dropped
  MLP    [m, o, a] standardised by the mean / std (+1e-4) of every 20th training frame -> 512 SiLU 512 SiLU 1;
         BCE, AdamW lr 1e-3 wd 1e-4, cosine to 0 over 6,000 steps, batch 4,096 frames sampled uniformly with
         replacement from every frame of training-store episodes 0..6199 (--split); torch seed = generator seed =
         --seeds (0 = reward_mlp_probe.py's run).
  held out (heldout.json): every frame of training-store episodes 6200..7199 (seen by the memory's training, not by
         the MLP): accuracy (threshold 0.5) and the always-0 rate; end-lift onsets (a_t is a lift, a_{t-1} is not, in
         the end_lift phase) split by start_shown.
  eval v2 (data/shellgame_eval_v2.zarr + data/cache/shellgame_eval_v2_sd3_64px.zarr), episodes with <= 8 swaps
         (423): m_L = teacher over the L context frames plus branch frame 0 (= a copy of the last context frame, with
         the last context action as its incoming action), o_L = that frame, a_L = the branch's first action (lift cup
         s), one question per cup s = 0, 1, 2; truth = branches/ball_here. exact = all 3 answers right (p > 0.5 iff
         ball), argmax = the cup with the highest p has the ball, question_acc = fraction of the 3 answers right.
         Groups: 0-3 swaps; 4 seen / 4 unseen (swap order in / not in the training store's allowed sequences,
         scripts/plot_axes.py sg_seen_sequences); 5, 6, 7, 8 (all unseen); NEW pooled row "unseen 4-8".
  CI (NEW): 95 % percentile bootstrap over episodes within the group, 2,000 resamples, numpy default_rng([boot_seed,
         group index]); for exact, argmax and question_acc. It covers episode sampling only, not MLP-seed noise
         (use several --seeds for that).

Validation on R0 (2026-12-02): with the memory read from the smt_z cache instead, seed 0 reproduces
reward_mlp_probe/eval_v2_per_episode.csv exactly (0 of 423 episodes differ). With the in-RAM memory (mean |diff|
to the cache 0.001, max 0.02) 51 of 423 episodes flip and the unseen groups move by up to +-0.08: answers on
unseen orders sit near chance, so they are fragile; read the CIs and several --seeds, not single numbers.

Outputs <run_dir>/rate_reward_probe/<ckpt_stem>/: summary.csv (one row per seed x group), per_episode.csv,
heldout.json (per seed), meta.json (checkpoint, stage, lam, step, timings, peak GPU memory, and for final.pt of a run
with an smt_z cache, the difference between our in-RAM memory and that cache).

    CUDA_DEVICE_ORDER=PCI_BUS_ID pixi run python scripts/rate_reward_probe.py \
        --ckpt logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0/final.pt logdir/smt_sd3/ra_m1_det_s0/stage_*.pt
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation
import torch  # noqa: E402
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rate_probe_common import (EVAL_CACHE, EVAL_STORE, TRAIN_CACHE, TRAIN_STORE, cap_gpu, carried_every_frame,  # noqa: E402
                               carry, load_ckpt, logvar_every_frame, memory_every_frame, to_memory)

GROUP_ORDER = ["0-3", "4 seen", "4 unseen", "5", "6", "7", "8", "unseen 4-8"]


def onsets(act, starts, ends):
    lift = act.any(1)
    prev = np.r_[False, lift[:-1]]
    prev[starts] = False
    on = lift & ~prev
    last = np.zeros(len(act), bool)
    last[ends - 1] = True
    return on, last


def bootstrap_ci(x, n_boot, seed):
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


class Data:
    """Everything that does not depend on the checkpoint, loaded once (read-only)."""

    def __init__(self, dev):
        z = zarr.open_group(str(ROOT / TRAIN_STORE), mode="r")
        c = zarr.open_group(str(ROOT / TRAIN_CACHE), mode="r")
        self.c = c
        self.ends = c["episode_ends"][:].astype(np.int64)
        self.starts = np.r_[0, self.ends[:-1]]
        self.lengths = self.ends - self.starts
        act = c["action"][:]
        self.on, self.last = onsets(act, self.starts, self.ends)
        rew = c["reward"][:]
        self.ep_of = np.repeat(np.arange(len(self.ends)), self.lengths)
        self.shown = z["start_shown"][:][self.ep_of]
        self.tgt = np.r_[rew[1:], 0]                                           # r_{t+1}
        self.end_on = self.on & (z["phase"][:] == z.attrs["phases"]["end_lift"])
        self.lat = torch.from_numpy(c["latents"][:]).to(dev)                   # raw float16 (N, 16, 8, 8)
        self.act_f = torch.from_numpy(act.astype(np.float32)).to(dev)
        self.A = self.act_f.half()
        self.Y = torch.from_numpy(self.tgt.astype(np.float32)).to(dev)
        gv = zarr.open_group(str(ROOT / EVAL_STORE), mode="r")
        cv = zarr.open_group(str(ROOT / EVAL_CACHE), mode="r")
        ev_ends = gv["episode_ends"][:]
        ev_starts = np.r_[0, ev_ends[:-1]]
        from plot_axes import sg_seen_sequences
        seen = sg_seen_sequences()
        self.ev = []
        for e in np.flatnonzero(gv["n_swaps"][:] <= 8):
            s0, L = int(ev_starts[e]), int(gv["context_len"][e])
            self.ev.append(dict(ep=int(e), n=int(gv["n_swaps"][e]), seen=bool(seen[int(e)]), L=L,
                                lat=cv["latents"][s0:s0 + L].astype(np.float32),
                                act=gv["action"][s0:s0 + L].astype(np.float32),
                                lifts=gv["branches/action"][e, :, 0].astype(np.float32),
                                here=gv["branches/ball_here"][e]))


def run_ckpt(path, D, a, dev):
    t_all = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    m, ck, meta = load_ckpt(path, dev)
    out = Path(path).parent / ("rate_reward_probe" if a.read == "mu" else f"rate_reward_probe_{a.read}") / Path(path).stem
    noisy = a.read in ("noisy", "carried_noisy")
    if noisy and not m.gauss:
        raise RuntimeError(f"{path}: --read {a.read} needs a Gaussian memory")
    if a.read.startswith("carried") and getattr(m, "partial", False):
        raise RuntimeError(f"{path}: --read {a.read} needs the posterior (a full checkpoint)")
    timing = {}

    # memory of every training-store frame (in RAM, float16)
    t0 = time.perf_counter()
    LV = None
    if a.read.startswith("carried"):
        Z, LV = carried_every_frame(m, D.lat, D.act_f, D.starts, D.lengths, dev)
    else:
        Z = memory_every_frame(m, D.lat, D.act_f, D.starts, D.lengths, dev, a.max_tokens)
        if noisy:
            LV = logvar_every_frame(m, D.lat, D.act_f, D.starts, D.lengths, dev, a.max_tokens)
    torch.cuda.synchronize(dev)
    timing["memory_all_frames_s"] = time.perf_counter() - t0
    bad = int((~torch.isfinite(Z)).any(1).sum())
    if bad:
        raise RuntimeError(f"{path}: {bad} frames with a non-finite memory")
    meta["memory_abs_max"] = float(Z.float().abs().max())
    key = f"smt_z/{meta['run']}"
    if meta["ckpt"] == "final" and key in D.c and a.read == "mu":            # sanity: our in-RAM memory against the run's smt_z cache
        ref = D.c[key]
        mx, sm = 0.0, 0.0
        for k in range(0, len(Z), 65536):
            dd = (Z[k:k + 65536].float() - torch.from_numpy(ref[k:k + 65536]).to(dev).float()).abs()
            mx, sm = max(mx, float(dd.max())), sm + float(dd.sum())
        meta["vs_cache"] = dict(key=key, max_abs_diff=mx, mean_abs_diff=sm / Z.numel())
        print(f"  vs {key}: max |diff| {mx:.4f}, mean {sm / Z.numel():.6f}", flush=True)

    def feats(i, gen=None):
        zi = Z[i].float()
        if noisy:                       # what the decoder reads: one fresh sample of the Gaussian memory
            zi = zi + torch.exp(0.5 * LV[i].float()) * torch.randn(zi.shape, device=dev, generator=gen)
        return torch.cat([zi.half(), m.norm_latent(D.lat[i]).half(), D.A[i]], 1).float()

    ok = ~D.last
    tr = np.flatnonzero(ok & (D.ep_of < a.split))
    te = np.flatnonzero(ok & (D.ep_of >= a.split))
    with torch.no_grad():
        f20 = feats(torch.from_numpy(tr[::20]).to(dev))
        mu, sd = f20.mean(0), f20.std(0) + 1e-4
        del f20
    trt = torch.from_numpy(tr).to(dev)

    # eval v2 memories (checkpoint-dependent, seed-independent): fp32 teacher as in reward_mlp_probe.py
    t0 = time.perf_counter()
    evf = []
    with torch.no_grad():
        for q in D.ev:
            L = q["L"]
            lat = torch.from_numpy(q["lat"]).to(dev)
            ac = torch.from_numpy(q["act"]).to(dev)
            x = m.norm_latent(torch.cat([lat, lat[-1:]]))[None]                     # frames 0..L
            aa = m.norm_action(torch.cat([ac, torch.zeros_like(ac[:1])]))[None]
            lvL = None
            if a.read.startswith("carried"):
                mu_c, lv_c = carry(m, x[:, 0], x[:, 1:], aa[:, :-1])
                zL, lvL = mu_c[0, L], (lv_c[0, L] if lv_c is not None else None)
            else:
                r = m.teacher_z(x, m.incoming(aa), torch.tensor([[L]], device=dev), window=max(m.window, L + 1))[0, 0]
                zL = to_memory(m, r)
                lvL = m.logvar(r) if noisy else None
            lifts = torch.from_numpy(q["lifts"]).to(dev)
            evf.append((zL.half().float(), lvL, x[0, L][None].expand(3, -1).half().float(), lifts))
    timing["eval_v2_memory_s"] = time.perf_counter() - t0

    summ_rows, ep_rows, heldout = [], [], {}
    for seed in a.seeds:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(mu.shape[0], a.hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(a.hidden, a.hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(a.hidden, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        g = torch.Generator(dev).manual_seed(seed)
        for s in range(a.steps):
            i = trt[torch.randint(0, len(trt), (a.batch,), device=dev, generator=g)]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net((feats(i) - mu) / sd).squeeze(-1), D.Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        final_loss = loss.item()

        @torch.no_grad()
        def predict(idx):
            res = []
            K = a.samples if noisy else 1
            gen = torch.Generator(dev).manual_seed(10_000 + seed)
            for k in range(0, len(idx), 65536):
                ii = torch.from_numpy(idx[k:k + 65536]).to(dev)
                res.append(sum(torch.sigmoid(net((feats(ii, gen) - mu) / sd).squeeze(-1)) for _ in range(K)).cpu() / K)
            return torch.cat(res).numpy()

        res = dict(final_train_batch_bce=final_loss)
        pt = predict(te)
        yt = D.tgt[te] > 0.5
        res["heldout_all_frames_acc"] = float(((pt > 0.5) == yt).mean())
        res["heldout_all_frames_always0"] = float((~yt).mean())
        for name, sel in (("start shown", D.shown == 1), ("start hidden", D.shown == 0)):
            idx = np.flatnonzero(ok & (D.ep_of >= a.split) & D.end_on & sel)
            pp, yy = predict(idx), D.tgt[idx] > 0.5
            res[f"heldout_end_lift_onsets_{name}"] = dict(n=int(len(idx)), acc=float(((pp > 0.5) == yy).mean()),
                                                         always0=float((~yy).mean()), p_ball=float(pp[yy].mean()),
                                                         p_empty=float(pp[~yy].mean()))
        heldout[str(seed)] = res

        rows = []
        with torch.no_grad():
            gen = torch.Generator(dev).manual_seed(20_000 + seed)
            for q, (zL, lvL, oL, lifts) in zip(D.ev, evf):
                K = a.samples if noisy else 1
                pr = 0.0
                for _ in range(K):        # average the answer over samples of the memory (one sample for mu / carried)
                    zz = zL + torch.exp(0.5 * lvL.float()) * torch.randn(zL.shape, device=dev, generator=gen) if noisy else zL
                    f = torch.cat([zz.half().float()[None].expand(3, -1), oL, lifts], 1)
                    pr = pr + torch.sigmoid(net((f - mu) / sd).squeeze(-1))
                pr = (pr / K).cpu().numpy()
                here = q["here"]
                rows.append(dict(seed=seed, ep=q["ep"], n=q["n"], seen=q["seen"],
                                 exact=bool(((pr > 0.5) == here).all()), argmax=bool(here[pr.argmax()]),
                                 qacc=float(((pr > 0.5) == here).mean()),
                                 p0=float(pr[0]), p1=float(pr[1]), p2=float(pr[2]), ball_here="".join(map(str, here))))
        d = pd.DataFrame(rows)
        d["group"] = np.where(d.n <= 3, "0-3", np.where(d.n == 4, np.where(d.seen, "4 seen", "4 unseen"),
                                                        d.n.astype(str)))
        ep_rows.append(d)
        for gi, grp in enumerate(GROUP_ORDER):
            sel = d[(d.n >= 4) & ~d.seen] if grp == "unseen 4-8" else d[d.group == grp]
            row = dict(seed=seed, group=grp, n=len(sel))
            for k, col in (("exact", "exact"), ("argmax", "argmax"), ("question_acc", "qacc")):
                v = sel[col].astype(float).values
                row[k] = float(v.mean()) if len(v) else np.nan
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = bootstrap_ci(v, a.boot, [a.boot_seed, gi])
            summ_rows.append(row)
        timing[f"mlp_and_eval_seed{seed}_s"] = time.perf_counter() - t0
        s_df = pd.DataFrame([r for r in summ_rows if r["seed"] == seed])
        print(f"  seed {seed}: " + "  ".join(f"{r.group} {r.exact:.2f} [{r.exact_ci_lo:.2f},{r.exact_ci_hi:.2f}]"
                                            for r in s_df.itertuples()), flush=True)

    out.mkdir(parents=True, exist_ok=True)
    head = ["run", "ckpt", "stage", "lam", "step", "memory"]

    def with_meta(df):
        for k in head:
            df[k] = meta[k]
        return df[head + [c for c in df.columns if c not in head]]
    with_meta(pd.DataFrame(summ_rows)).to_csv(out / "summary.csv", index=False)
    with_meta(pd.concat(ep_rows, ignore_index=True)).to_csv(out / "per_episode.csv", index=False)
    (out / "heldout.json").write_text(json.dumps(heldout, indent=1) + "\n")
    timing["total_s"] = time.perf_counter() - t_all
    meta.update(read=a.read, samples=a.samples if noisy else 1, timing=timing, peak_gpu_gb=torch.cuda.max_memory_allocated(dev) / 1e9, seeds=list(a.seeds),
                split=a.split, steps=a.steps, batch=a.batch, hidden=a.hidden, boot=a.boot, boot_seed=a.boot_seed,
                n_train_frames=int(len(tr)), n_heldout_frames=int(len(te)), n_eval_v2_episodes=len(D.ev),
                train_store=TRAIN_STORE, train_cache=TRAIN_CACHE, eval_store=EVAL_STORE, eval_cache=EVAL_CACHE,
                device=torch.cuda.get_device_name(dev), torch=torch.__version__,
                definitions=__doc__)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"  -> {out}  ({timing['total_s']:.0f} s, peak {meta['peak_gpu_gb']:.2f} GB)", flush=True)
    del Z, trt, m
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True, help="checkpoint files (final.pt, stage_*.pt, step_*.pt)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="MLP seeds (0 = reward_mlp_probe.py's)")
    p.add_argument("--split", type=int, default=6200)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=16384, help="teacher tokens per call (memory, not results)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-gb", type=float, default=4.0, help="hard cap on this process's GPU memory")
    p.add_argument("--overwrite", action="store_true", help="redo checkpoints whose meta.json exists")
    p.add_argument("--read", choices=["mu", "noisy", "carried", "carried_noisy"], default="mu",
                   help="which memory the MLP reads (2026-12-02): mu = teacher's belief centre (old default); noisy = "
                        "one sample mu + sigma*eps per training example, answers averaged over --samples samples (the "
                        "channel the decoder reads and the rate measures); carried = the posterior chained from frame "
                        "0 (belief centre); carried_noisy = samples of the carried belief")
    p.add_argument("--samples", type=int, default=16)
    a = p.parse_args()
    dev = torch.device(a.device)
    cap_gpu(dev, a.gpu_gb)
    todo = []
    for c in a.ckpt:
        c = Path(c)
        if not c.is_absolute():
            c = Path.cwd() / c
        od = "rate_reward_probe" if a.read == "mu" else f"rate_reward_probe_{a.read}"
        if (c.parent / od / c.stem / "meta.json").exists() and not a.overwrite:
            print(f"skip {c.parent.name}/{c.stem} (done)", flush=True)
            continue
        todo.append(c)
    if not todo:
        return
    t0 = time.perf_counter()
    D = Data(dev)
    print(f"data loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    for c in todo:
        print(f"{c.parent.name}/{c.stem}", flush=True)
        try:
            run_ckpt(c, D, a, dev)
        except RuntimeError as e:
            if "may still be being written" in str(e):
                print(f"  skip: {e}", flush=True)
                continue
            raise


if __name__ == "__main__":
    main()
