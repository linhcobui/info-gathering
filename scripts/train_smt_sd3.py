"""P_SMT stage 1 (H4): SMT pretraining of a one-token 512-d memory on an SD3 latent cache (docs/ABLATIONS.md §11).

    pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
        --run-name sg04s_smt_s0 --monitor-episodes 6700:7200 --device cuda:1 --vram-limit-gb 7.5

Model: world_model.models.smt_sd3.SmtSD3 (teacher over the whole prefix -> z_t; causal paired target head predicting
every future latent; posterior f_post(z_t, x_{t+1}, a_t) with a live teacher target; uniformity 1e-3; no prior).
Optimiser as the ALL3 Naive SMT: AdamW 3e-4, betas (0.9, 0.95), weight decay 1e-2 on matrices, clip 1, bf16, batch
128 anchors, 20k steps, 500-step linear warm-up, no EMA. Anchors (episode, t) are uniform over every frame of the
training episodes.

Validation every --validate-every steps on fixed anchors (evenly spread) of the held-out episodes (--holdout-last) or,
without a held-out split, of --monitor-episodes (training episodes; prefix `fit/`): decoder MSE vs the copy baseline
(repeat x_{t+j}), post MSE and R^2, teacher step change, z spread, memory gain (decoder MSE with another anchor's z
minus with its own; > 0 = the target head uses z). All MSEs are per standardised latent number.
Writes logdir/smt_sd3/<run>/: config.json, training.jsonl, validation.jsonl, latest.pt, final.pt.
"""
import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.data import EpisodeAnchors, PhaseAnchors, parse_range  # noqa: E402
from world_model.models.smt_sd3.model import SmtSD3  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--logdir", default="logdir/smt_sd3")
    p.add_argument("--holdout-last", type=int, default=0)
    p.add_argument("--monitor-episodes", default="", help="'a:b' training episodes for fit/ validation when "
                   "there is no held-out split")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--encoder-depth", type=int, default=8)
    p.add_argument("--decoder-depth", type=int, default=4)
    p.add_argument("--posterior-depth", type=int, default=8)
    p.add_argument("--checkpoint-activations", action="store_true")
    p.add_argument("--target", choices=["future", "history", "both"], default="future",
                   help="future: P_z->future (predict every future latent, frames fed causally); history: P_z->history "
                        "(reconstruct every past latent x_0..x_t from z_t alone); both: the two heads on the same z, losses summed")
    p.add_argument("--train-episodes", default="", help="'a:b': train on these episodes only (the held-out split from "
                   "--holdout-last stays the validation set), e.g. 0:400 for many passes per episode")
    p.add_argument("--loss-weight-key", default=None, help="array (N,) in the cache: per-frame weight of the future "
                   "decoder loss (weighted mean over the batch's target frames), e.g. loss_weight_tilt5")
    p.add_argument("--coef-unif", type=float, default=1e-3, help="SMT uniformity weight on z_t (Naive: 1e-3; "
                   "0 collapsed sg04s_smt_s0)")
    p.add_argument("--raw-actions", action="store_true", help="feed actions un-normalised (Oct OGBar-SMT gaussian run, "
                   "normalize_actions=false): action mean 0 / std 1 in the stats")
    p.add_argument("--coef-post", type=float, default=1.0, help="posterior consistency weight (Oct OGBar-SMT: 0.1)")
    p.add_argument("--coef-reward", type=float, default=0.0, help="> 0: reward head on the future head's outputs "
                   "(BCE on the cache's per-frame `reward`, P_z->future+reward)")
    p.add_argument("--reward-key", default="reward", help="cache array the reward head predicts (OGBar tilt cost + "
                   "insertion: reward_tilt, scripts/add_tilt_reward_og.py; use with --reward-loss mse)")
    p.add_argument("--reward-loss", choices=["bce", "focal", "mse"], default="bce", help="mse: real-valued reward; "
                   "focal: BCE weighted by "
                   "(1 - p_right)^gamma, normalised by the weight sum (the lift frames carry the loss)")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--reward-trunk", choices=["shared", "separate"], default="shared", help="separate: the reward "
                   "gets its own causal transformer over the same tokens (two decoders)")
    p.add_argument("--triplets", default=None, help="triplets.json (scripts/build_triplets_sg.py): adds the triplet "
                   "loss on the teacher memory at each test's anchor frame (docs/TRIPLETLOSS_TESTS.md section 6)")
    p.add_argument("--coef-trip", type=float, default=1.0)
    p.add_argument("--trip-margin", type=float, default=1.0, help="m_max; margin = m_max * VLM confidence factor")
    p.add_argument("--trip-batch", type=int, default=32)
    p.add_argument("--trip-holdout", type=float, default=0.1, help="share of anchor tests held out for monitoring")
    p.add_argument("--align-labels", default=None, help="align_labels.json (scripts/build_align_labels_sg.py): list of "
                   "{ep, t, cls}; adds align + uniformity (Wang & Isola) on the unit teacher memory at those frames: "
                   "align = mean |z_i - z_j|^2 over same-class pairs, uniformity = log mean exp(-2 |z_i - z_j|^2) over "
                   "all pairs of the labelled batch (docs/TRIPLETLOSS_TESTS.md section 10.3)")
    p.add_argument("--coef-align", type=float, default=1.0)
    p.add_argument("--coef-align-unif", type=float, default=1.0)
    p.add_argument("--align-batch", type=int, default=96)
    p.add_argument("--align-holdout", type=float, default=0.1, help="share of labelled frames held out for monitoring")
    p.add_argument("--action-key", default="action", help="cache array used as the actions (e.g. a diagnostic copy)")
    p.add_argument("--dec-chunk", type=int, default=1, help="K: each decoder output predicts x_{t+j+1..t+j+K} from "
                   "frames <= x_{t+j} and actions a_{t+j..t+j+K-1} (OGBar 2026-11-24: K = 3 k5 steps ~ the flow WM's 16 "
                   "raw-frame horizon)")
    p.add_argument("--teacher-pool", action="store_true", help="teacher reads the decoder's shared FramePool tokens "
                   "(needs --dec-frame framepool; Oct v3_400_gaussian layout)")
    p.add_argument("--dec-frame", default="full", help="future head's frame inputs: full, or pool<k> = average-pooled "
                   "to k x k per channel (targets stay full)")
    p.add_argument("--dec-d", type=int, default=0, help="future head width (0 = d-model); z_t enters as --dec-mem "
                   "tokens via Linear(d -> M * dec_d) (OGBar 2026-11-24, gaussian-sized decoder)")
    p.add_argument("--dec-mem", type=int, default=1, help="M memory tokens of z_t in the future head (1 + dec-d 0 = old head)")
    p.add_argument("--dec-horizon", type=int, default=0, help="> 0: the future head predicts only the next H frames "
                   "(default 0 = the whole rest of the episode)")
    p.add_argument("--coef-nce", type=float, default=0.0, help="> 0: contrastive sufficiency term on the future head "
                   "(user 2026-11-28; model doc): rows in groups of --nce-group episodes sharing one t, each row's future "
                   "scored with every group member's z, -log softmax of the own z; head detached in this term")
    p.add_argument("--nce-group", type=int, default=16, help="G: episodes per group (candidates per contrast)")
    p.add_argument("--nce-tau", type=float, default=0.01, help="initial temperature (learned) on the per-token error")
    # ---- rate annealing (docs/RATE_ANNEALING.md, docs/RATE_ANNEALING_GAUSSIAN.md; 2026-12-01)
    p.add_argument("--init-from", default=None, help="checkpoint whose weights start this run (fresh optimiser, step 0); "
                   "modules the checkpoint lacks (adapter, Gaussian heads) keep their exact-identity init")
    p.add_argument("--coef-club-t", type=float, default=0.0, help="2026-12-06 (user): > 0 penalises I(mu_t; t), the "
                   "elapsed step, with CLUB (q(t-bin | mu_t) categorical, model.py); weight on the bound")
    p.add_argument("--club-t-bins", type=int, default=40)
    p.add_argument("--club-t-start", type=int, default=500, help="steps of q-only training before the bound is weighted")
    p.add_argument("--phase-cache", default=None, help="2026-12-07 (user): full-frame SD3 cache (every raw frame); "
                   "frameskip --phase-k over ALL phases (episode e at phase p = pseudo-episode k*e + p, frames p, p+k, ..). "
                   "--cache is then unused; --holdout-last / --monitor-episodes / --train-episodes count REAL episodes")
    p.add_argument("--phase-store", default=None, help="raw store for the per-frame reward (`success`) with --phase-cache")
    p.add_argument("--phase-k", type=int, default=5)
    p.add_argument("--memory", choices=["det", "gauss"], default="det")
    p.add_argument("--logvar-init", type=float, default=-8.0, help="gauss: initial log sigma^2 (both variance heads)")
    p.add_argument("--adapter", action="store_true", help="z~ = z + tanh(gamma) A(z) in front of the decoder, gamma = 0")
    p.add_argument("--adapter-sn", action="store_true", help="spectral norm on the adapter's two Linear layers")
    p.add_argument("--rate", choices=["none", "det", "mc", "kl"], default="none")
    p.add_argument("--rate-sigma", type=float, default=0.5, help="det rate: resolution on the unit sphere")
    p.add_argument("--lam-file", default=None, help="lam-mode file: JSON {\"lam\": x[, \"stop\": true]} re-read every "
                   "50 steps (an outside controller, e.g. an agent, sets the temperature); 0 before --stage-start")
    p.add_argument("--lam-mode", choices=["none", "fixed", "stairs", "file"], default="none",
                   help="rate weight: fixed = --lam from step 0; stairs = 0 before --stage-start, then stage k "
                        "(--stage-steps long) at --lam0 * --lam-factor^k (or --lam-values[k]), the last value held")
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--lam0", type=float, default=0.0)
    p.add_argument("--lam-factor", type=float, default=2.0)
    p.add_argument("--lam-values", default="", help="comma list, overrides lam0 * factor^k (e.g. a cooling pass)")
    p.add_argument("--stage-start", type=int, default=6000)
    p.add_argument("--stage-steps", type=int, default=2000)
    p.add_argument("--n-stages", type=int, default=12)
    p.add_argument("--unif-ramp", default="", help="'a:b': uniformity weight goes linearly from --coef-unif to 0 "
                   "over steps [a, b) and stays 0")
    p.add_argument("--dec-freeze", default="", help="'a:b': decoder lr multiplier cosine 1 -> 0 over [a, b), then the "
                   "decoder (frame/action embedding, trunk, latent and reward read-outs) is frozen")
    p.add_argument("--save-stages", choices=["none", "teacher", "full"], default="none",
                   help="keep a checkpoint at the end of every stairs stage (and of the warm phase): full = fp32 model "
                        "(for holds / cooling), teacher = bf16 teacher + memory heads only (for probes)")
    p.add_argument("--val-monitor", action="store_true", help="validate on --monitor-episodes (training episodes) even "
                   "when a held-out split exists (OGBar rule: fit metrics only, no held-out metrics)")
    p.add_argument("--val-shuffle", action="store_true", help="shuffle the validation anchors once (seed 0) so every "
                   "validation micro-batch mixes episodes (needed for batch rates and for z-swap metrics)")
    p.add_argument("--stop-on-collapse", action="store_true", help="from-scratch baselines: stop (final.pt marked "
                   "collapsed) once 3 consecutive validations at step >= 20000 show z_spread < 1e-4 and memory gain "
                   "< 1e-5, i.e. one memory for every history")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--validate-every", type=int, default=1000)
    p.add_argument("--val-anchors", type=int, default=2048)
    p.add_argument("--keep-every", type=int, default=0, help="> 0: also keep step_<n>.pt every n steps (for probes)")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--vram-limit-gb", type=float, default=None)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wandb-project", default="info-gathering-wm")
    p.add_argument("--wandb-group", default="smt_sd3")
    p.add_argument("--resume", action="store_true")
    return p


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def trip_z(model, data, refs, device):
    """Unit-normalised teacher memory z_t for each (episode, t) in refs: the teacher over frames 0..t."""
    ep = np.array([r[0] for r in refs]); t = np.array([r[1] for r in refs])
    b = to_dev(data.gather(ep, t), device)
    x = model.norm_latent(b["latents"])
    prev = model.incoming(model.norm_action(b["action"]))
    z = model.teacher_z(x, prev, b["t"][:, None])[:, 0]
    return torch.nn.functional.normalize(z.float(), dim=-1)


def trip_loss(model, data, T, idx, m_max, device):
    """Triplet hinge on the unit sphere: max(0, |za-zp|^2 - |za-zn|^2 + m_max * c), mean over the sampled triplets
    (sampled with probability proportional to the per-anchor weight)."""
    refs = [(T[i]["a"]["ep"], T[i]["a"]["t"]) for i in idx] + [(T[i]["p"]["ep"], T[i]["p"]["t"]) for i in idx] + \
           [(T[i]["n"]["ep"], T[i]["n"]["t"]) for i in idx]
    z = trip_z(model, data, refs, device)
    k = len(idx)
    za, zp, zn = z[:k], z[k:2 * k], z[2 * k:]
    dap, dan = (za - zp).pow(2).sum(-1), (za - zn).pow(2).sum(-1)
    m = m_max * torch.tensor([T[i]["c"] for i in idx], device=device)
    h = torch.relu(dap - dan + m)
    return h.mean(), dict(trip_loss=float(h.mean()), trip_d_ap=float(dap.mean()), trip_d_an=float(dan.mean()),
                          trip_satisfied=float((dap + m < dan).float().mean()),
                          trip_ordered=float((dap < dan).float().mean()))


def align_loss(model, data, A, idx, device):
    """Align + uniformity on the unit teacher memory of labelled frames A[idx] = (ep, t, cls)."""
    z = trip_z(model, data, [(A[i][0], A[i][1]) for i in idx], device)
    c = torch.tensor([A[i][2] for i in idx], device=device)
    d2 = torch.cdist(z, z).pow(2)
    off = ~torch.eye(len(idx), dtype=torch.bool, device=device)
    same = (c[:, None] == c[None]) & off
    align = d2[same].mean()
    unif = torch.log(torch.exp(-2 * d2[off]).mean())
    return align, unif, dict(align=float(align), align_unif=float(unif), align_d_same=float(d2[same].mean()),
                             align_d_diff=float(d2[(c[:, None] != c[None])].mean()))


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


class Schedule:
    """Per-step weights of the rate-annealing runs (all steps are this run's own, starting at 0)."""

    def __init__(self, args):
        self.a = args
        self.values = [float(v) for v in args.lam_values.split(",")] if args.lam_values else \
            [args.lam0 * args.lam_factor ** k for k in range(args.n_stages)]
        if args.lam_mode == "stairs" and len(self.values) != args.n_stages:
            raise ValueError("--lam-values must list --n-stages values")
        self.ur = [int(v) for v in args.unif_ramp.split(":")] if args.unif_ramp else None
        self.df = [int(v) for v in args.dec_freeze.split(":")] if args.dec_freeze else None

    def stage(self, s):
        """Stairs stage index at step s: -1 before --stage-start (warm), then 0 .. n-1 (held at n-1 after)."""
        if s < self.a.stage_start:
            return -1
        return min((s - self.a.stage_start) // self.a.stage_steps, self.a.n_stages - 1)

    file_lam, file_stop = 0.0, False

    def read_file(self):
        try:
            c = json.loads(Path(self.a.lam_file).read_text())
            self.file_lam, self.file_stop = max(0.0, float(c.get("lam", self.file_lam))), bool(c.get("stop", False))
        except (OSError, ValueError, json.JSONDecodeError):
            pass                                     # keep the last good value (file being rewritten)

    def lam(self, s):
        if self.a.lam_mode == "file":
            return 0.0 if s < self.a.stage_start else self.file_lam
        if self.a.lam_mode == "fixed":
            return float(self.a.lam)
        if self.a.lam_mode == "stairs":
            k = self.stage(s)
            return 0.0 if k < 0 else self.values[k]
        return 0.0

    def alpha(self, s):
        if self.ur is None:
            return float(self.a.coef_unif)
        a, b = self.ur
        return float(self.a.coef_unif) * (1.0 - min(1.0, max(0.0, (s - a) / max(1, b - a))))

    def dec_mult(self, s):
        if self.df is None:
            return 1.0
        a, b = self.df
        if s >= b:
            return 0.0
        return 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, (s - a) / max(1, b - a)))))

    def dec_frozen(self, s):
        return self.df is not None and s >= self.df[1]

    def ended_stage(self, step):
        """After `step` optimiser steps: index of the stairs stage that just ended (-1 = the warm phase), or None."""
        if self.a.lam_mode != "stairs" or step < self.a.stage_start:
            return None
        q, r = divmod(step - self.a.stage_start, self.a.stage_steps)
        return q - 1 if r == 0 and q <= self.a.n_stages else None


@torch.no_grad()
def validate(model, data, ep, t, args, device, weights=None):
    model.eval()
    sums, n = {}, 0
    mb = args.batch_size // args.grad_accum                  # micro-batch: validation must fit where training does
    for i in range(0, len(ep), mb):
        b = to_dev(data.gather(ep[i:i + mb], t[i:i + mb]), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16" and device.type == "cuda"):
            _, terms, metrics = model(b, diagnostics=True, weights=weights)
        k = len(b["t"])
        for name, v in {**terms, **metrics}.items():
            sums[name] = sums.get(name, 0.0) + float(v) * k
        n += k
    model.train()
    return {k: v / n for k, v in sums.items()}


def main(argv=None):
    args = parser().parse_args(argv)
    if args.batch_size % args.grad_accum:
        raise ValueError("--grad-accum must divide --batch-size")
    device = torch.device(args.device)
    if device.type == "cuda" and args.vram_limit_gb:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_limit_gb * 2**30 / total), device)
    torch.manual_seed(args.seed)
    out = ROOT / args.logdir / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    if args.phase_cache:                       # frameskip over ALL raw frames (every phase), user 2026-12-07
        data = PhaseAnchors(ROOT / args.phase_cache, k=args.phase_k, holdout_last=args.holdout_last,
                            store=ROOT / args.phase_store if args.phase_store else None)
        if args.loss_weight_key:
            raise ValueError("--loss-weight-key is not supported with --phase-cache")
        eps_range = lambda spec: data.expand(parse_range(spec, data.n_real))      # ranges are REAL episodes
    else:
        data = EpisodeAnchors(ROOT / args.cache, args.holdout_last, weight_key=args.loss_weight_key,
                              action_key=args.action_key, reward_key=args.reward_key)
        eps_range = lambda spec: parse_range(spec, len(data.ends))
    if args.train_episodes:                    # train on a subset only (e.g. many passes over few episodes)
        sub = eps_range(args.train_episodes)
        if len(data.val_episodes) and np.isin(sub, data.val_episodes).any():
            raise ValueError("--train-episodes overlaps the held-out episodes")
        data.train_episodes = sub
    stats = data.stats()
    if args.raw_actions:
        stats["act_mean"], stats["act_std"] = [0.0] * data.action_dim, [1.0] * data.action_dim
    if args.coef_reward > 0 and data.reward is None:
        raise ValueError(f"{args.cache} has no `{args.reward_key}` array (scripts/add_shellgame_reward.py)")
    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, encoder_depth=args.encoder_depth,
               decoder_depth=args.decoder_depth, posterior_depth=args.posterior_depth,
               checkpoint_activations=args.checkpoint_activations, coef_unif=args.coef_unif, coef_post=args.coef_post, target=args.target,
               coef_reward=args.coef_reward, reward_loss=args.reward_loss, focal_gamma=args.focal_gamma,
               reward_trunk=args.reward_trunk, dec_frame=args.dec_frame, dec_horizon=args.dec_horizon,
               teacher_pool=args.teacher_pool, dec_chunk=args.dec_chunk,
               dec_d=args.dec_d, dec_mem=args.dec_mem,
               coef_nce=args.coef_nce, nce_group=args.nce_group, nce_tau=args.nce_tau,
               latent_channels=int(data.latents.shape[1]), latent_hw=int(data.latents.shape[2] * data.latents.shape[3]))
    if args.memory != "det" or args.adapter or args.rate != "none":       # keep old runs' configs byte-identical
        cfg.update(memory=args.memory, logvar_init=args.logvar_init, adapter=args.adapter, adapter_sn=args.adapter_sn,
                   rate=args.rate, rate_sigma=args.rate_sigma)
    if args.coef_club_t > 0:
        cfg.update(coef_club_t=args.coef_club_t, club_t_bins=args.club_t_bins)
    sched = Schedule(args)
    model = SmtSD3(data.action_dim, data.window, stats=stats, **cfg).to(device)
    init_info = None
    resuming = args.resume and (out / "latest.pt").exists()
    if args.init_from and not resuming:      # weights only; the optimiser, step and schedules start fresh
        ck0 = torch.load(ROOT / args.init_from, map_location="cpu", weights_only=False)
        if ck0.get("partial"):
            raise ValueError(f"{args.init_from} holds only part of a model")
        st0 = ck0["config"]["model"]["stats"]
        if any(abs(a - b) > 1e-6 for k in st0 for a, b in zip(st0[k], stats[k])):
            raise ValueError("--init-from was trained with different normalisation statistics")
        sd0 = {k.removeprefix("_orig_mod."): v for k, v in ck0["model"].items()}
        missing, unexpected = model.load_state_dict(sd0, strict=False)
        new = ("adapter.", "mem_gain", "logvar_head.", "post_logvar_head.", "post_lv_in.", "club_t.")
        bad = [k for k in missing if not k.startswith(new)]
        if unexpected or bad:
            raise ValueError(f"--init-from mismatch: unexpected {unexpected[:5]}, missing {bad[:5]}")
        init_info = dict(path=args.init_from, step=int(ck0.get("step", -1)), new_modules=sorted({k.split(".")[0] for k in missing}))
        print(f"init from {args.init_from} (step {init_info['step']}); new modules {init_info['new_modules']}", flush=True)
    dec_params = {id(p) for p in model.modules_by_term()["decoder"].parameters()} if "future" in model.kinds else set()
    var_params = model.variance_params()
    groups = []
    for name, sel in (("main", lambda p: id(p) not in dec_params), ("decoder", lambda p: id(p) in dec_params)):
        ps = [p for p in model.parameters() if sel(p)]
        groups += [{"params": [p for p in ps if p.ndim >= 2], "weight_decay": args.weight_decay, "name": name},
                   {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0, "name": name}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    n_params = sum(p.numel() for p in model.parameters())

    tr_ep, tr_t = data.anchors(data.train_episodes)
    if args.coef_nce > 0:
        if (args.batch_size // args.grad_accum) % args.nce_group:
            raise ValueError("--nce-group must divide the micro-batch")
        # grouped sampler: a leader anchor (uniform over anchors, as usual) gives t; the other G-1 rows are distinct other
        # training episodes, uniform over those with an anchor at t (length - 1 > t). Each row's (episode, t) is then
        # distributed exactly as an ordinary uniform anchor; only rows within a group are tied to one t.
        tr_sorted = data.train_episodes[np.argsort(data.lengths[data.train_episodes], kind="stable")]
        tr_len = data.lengths[tr_sorted]

        def grouped(rs, n_groups):
            ep, t = [], []
            for _ in range(n_groups):
                k = rs.integers(0, len(tr_ep))
                e0, t0 = tr_ep[k], tr_t[k]
                pool = tr_sorted[np.searchsorted(tr_len, t0 + 1, side="right"):]           # length - 1 > t0
                pool = pool[pool != e0]
                ep += [e0, *rs.choice(pool, args.nce_group - 1, replace=False)]
                t += [t0] * args.nce_group
            return np.array(ep), np.array(t)
    if len(data.val_episodes) and not args.val_monitor:
        val_eps, prefix = data.val_episodes, "val"
    else:
        val_eps, prefix = eps_range(args.monitor_episodes), "fit"
        if not len(val_eps):
            raise ValueError("no held-out split: pass --monitor-episodes a:b")
    T, T_tr, T_va, w_tr = None, None, None, None
    if args.triplets:
        T = json.load(open(ROOT / args.triplets))
        an = np.array(sorted({t["anchor_test"] for t in T}))
        rs0 = np.random.default_rng(args.seed)
        held = set(rs0.choice(an, int(round(len(an) * args.trip_holdout)), replace=False).tolist())
        T_tr = np.array([i for i, t in enumerate(T) if t["anchor_test"] not in held])
        T_va = np.array([i for i, t in enumerate(T) if t["anchor_test"] in held])
        w_tr = np.array([T[i]["w"] for i in T_tr]); w_tr = w_tr / w_tr.sum()
        print(f"triplets: {len(T)} ({len(T_tr)} train / {len(T_va)} held out, {len(held)} held-out anchors)", flush=True)
    A, A_tr, A_va = None, None, None
    if args.align_labels:
        A = [(int(r["ep"]), int(r["t"]), int(r["cls"])) for r in json.load(open(ROOT / args.align_labels))]
        perm = np.random.default_rng(args.seed).permutation(len(A))
        n_va = int(round(len(A) * args.align_holdout))
        A_va, A_tr = perm[:n_va], perm[n_va:]
        print(f"align labels: {len(A)} ({len(A_tr)} train / {len(A_va)} held out); classes "
              f"{np.bincount([a[2] for a in A]).tolist()}", flush=True)
    v_ep, v_t = data.anchors(val_eps)
    sel = np.linspace(0, len(v_ep) - 1, min(args.val_anchors, len(v_ep))).astype(int)
    v_ep, v_t = v_ep[sel], v_t[sel]
    if args.val_shuffle:
        perm = np.random.default_rng(0).permutation(len(v_ep))
        v_ep, v_t = v_ep[perm], v_t[perm]

    config = dict(arguments=vars(args), data=data.metadata(), parameters=n_params, train_anchors=len(tr_ep),
                  model=dict(action_dim=data.action_dim, window=data.window, stats=stats, cfg=cfg),
                  git_commit=git_commit(), init_from=init_info,
                  schedule=dict(lam_values=sched.values if args.lam_mode == "stairs" else None))
    step = 0
    if args.resume and (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = int(ck["step"])
        print(f"resumed at step {step}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(f"{n_params:,} parameters; window {data.window}; {len(tr_ep):,} train anchors; {len(v_ep)} {prefix} anchors "
          f"from episodes {val_eps[0]}..{val_eps[-1]}", flush=True)

    run = None
    if args.wandb:
        import wandb
        id_file = out / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id + "\n")
        run = wandb.init(project=args.wandb_project, group=args.wandb_group, name=args.run_name, config=config,
                         dir=str(out), id=run_id, resume="allow")

    use_amp = args.precision == "bf16" and device.type == "cuda"
    micro = args.batch_size // args.grad_accum
    last = min(args.steps, args.max_steps or args.steps)
    tick, seen = time.perf_counter(), 0
    model.train()
    dec_list = [p for p in model.parameters() if id(p) in dec_params]
    var_on = None
    collapsed_n, collapsed = 0, False
    if init_info is not None and step == 0:            # the starting point, scored exactly like every later check
        met = validate(model, data, v_ep, v_t, args, device, weights=dict(unif=sched.alpha(0), rate=sched.lam(0)))
        met.update(lam=0.0, alpha=sched.alpha(0), stage=-1)
        line = {f"{prefix}/{k}": v for k, v in met.items()}
        with (out / "validation.jsonl").open("a") as f:
            f.write(json.dumps(dict(step=0, **line)) + "\n")
        print(json.dumps(dict(step=0, **line)), flush=True)
        if run:
            run.log(line, step=0)
    try:
        while step < last:
            rs = np.random.default_rng(args.seed * 1_000_003 + step)
            if args.coef_nce > 0:
                g_ep, g_t = grouped(rs, args.batch_size // args.nce_group)
            else:
                pick = rs.integers(0, len(tr_ep), args.batch_size)
            if args.lam_mode == "file" and step % 50 == 0:
                sched.read_file()
                if sched.file_stop:
                    print(f"step {step}: controller asked to stop", flush=True)
                    collapsed = False
                    break
            lam_s, alpha_s, dm = sched.lam(step), sched.alpha(step), sched.dec_mult(step)
            if sched.dec_frozen(step) and dec_list and dec_list[0].requires_grad:
                for p in dec_list:
                    p.requires_grad_(False)
                print(f"step {step}: decoder frozen", flush=True)
            if var_params and var_on != (lam_s > 0):           # Gaussian noise / gain train only under a rate
                var_on = lam_s > 0
                for p in var_params:
                    p.requires_grad_(var_on)
            lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup_steps))
            for g in opt.param_groups:
                g["lr"] = lr * (dm if g.get("name") == "decoder" else 1.0)
            opt.zero_grad(set_to_none=True)
            tot, logs = 0.0, {}
            for m in range(args.grad_accum):
                if args.coef_nce > 0:
                    b = to_dev(data.gather(g_ep[m * micro:(m + 1) * micro], g_t[m * micro:(m + 1) * micro]), device)
                else:
                    sl = pick[m * micro:(m + 1) * micro]
                    b = to_dev(data.gather(tr_ep[sl], tr_t[sl]), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss, terms, metrics = model(b, nce=args.coef_nce > 0, weights=dict(unif=alpha_s, rate=lam_s, club_t=args.coef_club_t * (step >= args.club_t_start)))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                (loss / args.grad_accum).backward()
                tot += float(loss.detach()) / args.grad_accum
                for k, v in {**terms, **metrics}.items():
                    logs[k] = logs.get(k, 0.0) + float(v) / args.grad_accum
            if T is not None and args.coef_trip > 0:
                ti = rs.choice(T_tr, args.trip_batch, p=w_tr)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    lt, tm = trip_loss(model, data, T, ti, args.trip_margin, device)
                (args.coef_trip * lt).backward()
                tot += args.coef_trip * float(lt.detach())
                logs.update(tm)
            if A is not None:
                ai = rs.choice(A_tr, args.align_batch, replace=False)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    la, lu, am = align_loss(model, data, A, ai, device)
                (args.coef_align * la + args.coef_align_unif * lu).backward()
                tot += args.coef_align * float(la.detach()) + args.coef_align_unif * float(lu.detach())
                logs.update(am)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            opt.step()
            step += 1
            seen += args.batch_size
            if step == 1 or step % 50 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                log = dict(step=step, loss=tot, lr=lr, grad_norm=float(norm), anchors_per_s=seen / (now - tick),
                           lam=lam_s, alpha=alpha_s, dec_lr_mult=dm, stage=sched.stage(step - 1), **logs)
                if device.type == "cuda":
                    log["gpu_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                tick, seen = now, 0
                with (out / "training.jsonl").open("a") as f:
                    f.write(json.dumps(log) + "\n")
                print(json.dumps(log), flush=True)
                if run:
                    run.log({f"train/{k}": v for k, v in log.items() if k != "step"}, step=step)
            if step % args.validate_every == 0 or step == last:
                met = validate(model, data, v_ep, v_t, args, device,
                               weights=dict(unif=sched.alpha(step - 1), rate=sched.lam(step - 1)))
                met.update(lam=sched.lam(step - 1), alpha=sched.alpha(step - 1), stage=sched.stage(step - 1))
                if T is not None and len(T_va):
                    model.eval()
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        parts = [trip_loss(model, data, T, T_va[i:i + 64], args.trip_margin, device)[1]
                                 for i in range(0, len(T_va), 64)]
                    model.train()
                    ws = [min(64, len(T_va) - i) for i in range(0, len(T_va), 64)]
                    for k in parts[0]:
                        met[f"heldout_{k}"] = sum(p_[k] * w for p_, w in zip(parts, ws)) / sum(ws)
                if A is not None and len(A_va):
                    model.eval()
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        ztr = torch.cat([trip_z(model, data, [A[i][:2] for i in A_tr[j:j + 128]], device)
                                         for j in range(0, min(len(A_tr), 1024), 128)])
                        zva = torch.cat([trip_z(model, data, [A[i][:2] for i in A_va[j:j + 128]], device)
                                         for j in range(0, len(A_va), 128)])
                    model.train()
                    ctr = torch.tensor([A[i][2] for i in A_tr[:len(ztr)]], device=device)
                    cva = torch.tensor([A[i][2] for i in A_va], device=device)
                    cent = torch.stack([ztr[ctr == k].mean(0) for k in range(3)])
                    met["heldout_align_centroid_acc"] = float(((zva @ cent.T).argmax(1) == cva).float().mean())
                    d2 = torch.cdist(zva, zva).pow(2); off = ~torch.eye(len(zva), dtype=torch.bool, device=device)
                    met["heldout_align_d_same"] = float(d2[(cva[:, None] == cva[None]) & off].mean())
                    met["heldout_align_d_diff"] = float(d2[cva[:, None] != cva[None]].mean())
                line = {f"{prefix}/{k}": v for k, v in met.items()}
                with (out / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=step, **line)) + "\n")
                print(json.dumps(dict(step=step, **line)), flush=True)
                if run:
                    run.log(line, step=step)
                payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step, config=config)
                torch.save(payload, out / "latest.pt.tmp")
                (out / "latest.pt.tmp").replace(out / "latest.pt")
                if args.keep_every and step % args.keep_every == 0:
                    torch.save(dict(model=model.state_dict(), step=step, config=config), out / f"step_{step}.pt")
                tick, seen = time.perf_counter(), 0
                if args.stop_on_collapse and step >= 20000:
                    gone = met.get("z_spread", 1.0) < 1e-4 and met.get("memory_gain", 1.0) < 1e-5
                    collapsed_n = collapsed_n + 1 if gone else 0
                    if collapsed_n >= 3:
                        collapsed = True
                        print(f"step {step}: collapsed (3 validations with one memory for every history); stopping",
                              flush=True)
                        break
            k_end = sched.ended_stage(step)
            if k_end is not None and args.save_stages != "none":
                sd = model.state_dict()
                partial = args.save_stages == "teacher"
                if partial:                     # what the probes need: the teacher and the Gaussian memory heads
                    keep = ("teacher.", "mem_gain", "logvar_head.")
                    sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()
                          if k.startswith(keep)}
                name = "stage_m1.pt" if k_end < 0 else f"stage_{k_end:02d}.pt"
                torch.save(dict(model=sd, step=step, config=config, partial=partial, stage=k_end,
                                lam=sched.lam(step - 1)), out / name)
        if step >= args.steps or collapsed or (args.lam_mode == "file" and sched.file_stop):
            torch.save(dict(model=model.state_dict(), step=step, config=config, collapsed=collapsed), out / "final.pt")
            print(f"done: {out / 'final.pt'}", flush=True)
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
