"""Write logs/rate/jobs.json: every rate-annealing run of docs/RATE_ANNEALING.md + docs/RATE_ANNEALING_GAUSSIAN.md.

All constants come from logdir/smt_sd3/rate_calib.json (scripts/rate_calibrate.py, label-free, fixed before any run):
sigma_0 (initial Gaussian noise), and the stage-0 weights lam0_det, lam0_mc, beta0_kl (= 1 % of R0's distortion).

Shared by every run: sg04s cache (all 7,200 episodes train), batch 128, AdamW lr 3e-4 (500-step warm-up), bf16,
reward head coef 1, validation on 2,048 shuffled anchors of monitor episodes 6700:7200 (training episodes),
50,000 optimiser steps in total (R0's 20,000 + 30,000 for continuations; 50,000 from scratch).

Continuation protocol (M1 family), steps counted from the R0 checkpoint:
    0-5k     uniformity 0.1 -> 0 (linear); decoder lr multiplier 1 -> 0 (cosine), decoder frozen from 5k
    5k-6k    stage -1: uniformity 0, rate weight 0
    6k-30k   16 stages of 1,500 steps, rate weight lam0 * 2^k (k = 0..15)
    adapter z~ = z + tanh(gamma) A(z) in front of the frozen decoder (spectral norm for the deterministic memory)

    pixi run python scripts/rate_jobs.py      # rewrites logs/rate/jobs.json (the queue re-reads it)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL = json.loads((ROOT / "logdir/smt_sd3/rate_calib.json").read_text())
CACHE = "data/cache/shellgame_train04s_sd3_64px.zarr"
PY = ["pixi", "run", "python", "scripts/train_smt_sd3.py"]
COMMON = ["--cache", CACHE, "--monitor-episodes", "6700:7200", "--coef-reward", "1.0", "--batch-size", "128",
          "--lr", "3e-4", "--device", "cuda:0", "--wandb-group", "rate_anneal"]
R0 = {s: f"logdir/smt_sd3/sg04s_smt_reward_unif0p1_s{s}/final.pt" for s in (0, 1, 2)}
LV0 = f"{CAL['logvar_init']:.6f}"
LAM = dict(det=CAL["lam0_det"], mc=CAL["lam0_mc"], kl=CAL["beta0_kl"])
MEM = dict(det=["--rate", "det", "--rate-sigma", "0.5", "--adapter-sn"],
           mc=["--memory", "gauss", "--logvar-init", LV0, "--rate", "mc"],
           kl=["--memory", "gauss", "--logvar-init", LV0, "--rate", "kl"])


def cont(rate, seed, lam0, stage_steps=1500, validate=1500, save="teacher", unif="0.1", init=None):
    return COMMON + MEM[rate] + [
        "--init-from", init or R0[seed], "--seed", str(seed), "--coef-unif", unif, "--unif-ramp", "0:5000",
        "--dec-freeze", "0:5000", "--adapter", "--steps", "30000", "--lam-mode", "stairs", "--stage-start", "6000",
        "--stage-steps", str(stage_steps), "--n-stages", "16", "--lam0", f"{lam0:.6e}", "--val-shuffle",
        "--validate-every", str(validate), "--save-stages", save]


def scratch(rate, lam, seed=0, keep=0):
    mode = ["--lam-mode", "fixed", "--lam", f"{lam:.6e}"] if lam > 0 else ["--lam-mode", "none"]
    return COMMON + MEM[rate] + mode + [
        "--seed", str(seed), "--coef-unif", "0", "--steps", "50000", "--val-shuffle", "--validate-every", "2000",
        "--stop-on-collapse"] + (["--keep-every", str(keep)] if keep else [])


jobs = []


def add(name, args, prio, needs=(), gpus=(0,)):
    jobs.append(dict(name=name, cmd=PY + ["--run-name", name] + args, needs=list(needs), gpus=list(gpus), prio=prio))


# --- headline: anneal from R0 (seed 0) and its lambda = 0 controls
add("ra_m1_det_s0", cont("det", 0, LAM["det"], save="full"), 1)
add("ra_m1_gmc_s0", cont("mc", 0, LAM["mc"], save="full"), 1)
add("ra_m1ctl_det_s0", cont("det", 0, 0.0), 2)
add("ra_m1ctl_gmc_s0", cont("mc", 0, 0.0), 2)
# --- equal-steps reference: R0's own objective for 30k more steps (decoder trainable, no adapter, no rate)
add("ra_r0cont_s0", COMMON + ["--init-from", R0[0], "--seed", "0", "--coef-unif", "0.1", "--steps", "30000",
                              "--rate", "det", "--rate-sigma", "0.5", "--val-shuffle", "--validate-every", "1500"], 3)
# --- classical baselines from scratch: nothing (B0), fixed weight (B1: lam0 * 2^k, k = 0, 7, 15)
add("ra_b0_gmc_s0", scratch("mc", 0.0, keep=20000), 3, gpus=(0, 1))
add("ra_b0_det_s0", scratch("det", 0.0), 4, gpus=(0, 1))
for k, prio in ((7, 4), (0, 7), (15, 7)):
    for rate in ("det", "mc", "kl"):
        add(f"ra_b1_{'g' + rate if rate != 'det' else rate}_k{k:02d}_s0", scratch(rate, LAM[rate] * 2 ** k), prio,
            gpus=(0, 1))
# --- the textbook fix: KL annealing from scratch = B0-G's first 20k (no uniformity ever) + the M1 continuation
add("ra_b2_gkl_s0", cont("kl", 0, LAM["kl"], unif="0", init="logdir/smt_sd3/ra_b0_gmc_s0/step_20000.pt"), 6,
    needs=["logdir/smt_sd3/ra_b0_gmc_s0/step_20000.pt"])
# --- estimator (KL bound instead of Monte Carlo) and kinetics (4x faster heating = quench)
add("ra_m1_gkl_s0", cont("kl", 0, LAM["kl"]), 5)
add("ra_m1fast_det_s0", cont("det", 0, LAM["det"], stage_steps=375, validate=375), 5)
# --- replication: R0 at seeds 1, 2 (R0's exact recipe), then the headline runs on each
for s in (1, 2):
    add(f"sg04s_smt_reward_unif0p1_s{s}",
        ["--cache", CACHE, "--monitor-episodes", "6700:7200", "--coef-unif", "0.1", "--coef-reward", "1.0",
         "--steps", "20000", "--seed", str(s), "--device", "cuda:0", "--wandb-group", "smt_sd3"], 5)
    for rate in ("det", "mc"):
        nm = "det" if rate == "det" else "gmc"
        add(f"ra_m1_{nm}_s{s}", cont(rate, s, LAM[rate]), 6, needs=[R0[s]])
        add(f"ra_m1ctl_{nm}_s{s}", cont(rate, s, 0.0), 6, needs=[R0[s]])

(ROOT / "logs/rate").mkdir(parents=True, exist_ok=True)
tmp = ROOT / "logs/rate/jobs.json.tmp"
tmp.write_text(json.dumps(jobs, indent=1) + "\n")
tmp.replace(ROOT / "logs/rate/jobs.json")
print(f"{len(jobs)} jobs -> logs/rate/jobs.json")
for j in jobs:
    print(f"  prio {j['prio']}  {j['name']}  gpus {j['gpus']}  needs {j['needs']}")
