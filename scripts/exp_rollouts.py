"""Qualitative rollouts for a hypothesis write-up: 8 imagined rollouts per model of an experiment set
(scripts/exp_models.py), one video per env, small (< 5 MB, Notion) only.

    pixi run python scripts/exp_rollouts.py --exp h2            # run the evals that are missing, then draw
    pixi run python scripts/exp_rollouts.py --exp h2 --no-eval  # only draw from existing frame dumps

Episodes (always the same, chosen on content / geometry only, never on model scores):
  cube-drawer      held-out 4512: no cube left outside the drawer (nothing visible gives the contents away)
  unknown-com-bar  held-out 4881, its second probe (the first probe's tilt was seen), bar nearly parallel to the camera
  shell-game       eval v2 episode 103 (4 swaps); only the cup holding the ball is lifted
Output: figures/qualitative_checks/<exp>/<exp>-{cube-drawer,shell-game,unknown-com-bar}.mp4 (< 5 MB) + .png stills.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import exp1_rollouts as er  # noqa: E402  (shell_game; sets qc.S = 8)
import qualitative_checks as qc  # noqa: E402
from exp_models import EXPERIMENTS, MODELS  # noqa: E402

DC_EPS, OG_EPS, SG_SETS = ["4512"], ["4881"], [("v2_n0-4_k16", 4, [103], "shellgame_4_swaps")]
FINAL = {"cube-drawer": "cube-drawer/4512", "shell-game": "shell-game/shellgame_4_swaps",
         "unknown-com-bar": "unknown-com-bar/4881_probe5"}                # composed file -> <exp>-<env>
SG_EVENTS = "outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/events_shellgame_eval_v2_k2_G0_rep.npz"
PLAIN = {"ctx": ("P_ctx", "P_ctx"), "ctxht": ("P_ctx=h_t", "P_inf"), "txt": ("P_txt", "P_txt"),
         "kf": ("P_key-frames", "P_key-frames"), "ft": ("P_txt+ft", "P_txt"), "cont": ("P_txt*", "P_txt"),
         "kf_cont": ("P_key-frames*", "P_key-frames"), "kf_ft": ("P_key-frames+ft", "P_key-frames")}


def run(cmd, log):
    with open(ROOT / "logs" / log, "w") as f:
        r = subprocess.run(["pixi", "run", "python"] + cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"{' '.join(cmd[:3])} ... exit {r.returncode}", flush=True)


def evals(keys, Q, dev):
    for k in keys:
        m = MODELS[k]
        d = Q / "cube-drawer" / "frames" / f"recall_v3red_{m['dc']}_eps"
        if not all((d / f"{e}.npz").exists() for e in DC_EPS):
            run(["scripts/drawercube_recall_eval.py", "--tag", "v3red", "--run", f"logdir/sd3fm/{m['dc']}", "--device", dev,
                 "--episodes", *DC_EPS, "--samples", "8", "--save-video", "--batch-eps", "2", "--out",
                 str((Q / "cube-drawer").relative_to(ROOT))], f"rollouts_dc_{m['dc']}.log")
        d = Q / "unknown-com-bar" / "frames" / f"recall_{m['og']}_eps"
        if not d.exists():
            run(["scripts/ogbar_recall_eval.py", "--run", f"logdir/sd3fm/{m['og']}", "--device", dev, "--episodes", *OG_EPS,
                 "--samples", "8", "--save-video", "--out", str((Q / "unknown-com-bar").relative_to(ROOT))],
                f"rollouts_og_{m['og']}.log")
        if m["sg"]:
            r, suf = m["sg"]
            ck = "ema_060k.pt" if suf == "_ema_060k" else "final_ema.pt"
            for gal, mx, eps, _ in SG_SETS:
                g = ROOT / "logdir/sd3fm" / r / "eval_shellgame" / f"{gal}{suf}_gallery" / "frames.npz"
                have = g.exists() and all(e in __import__("numpy").load(g)["episodes"] for e in eps)
                if not have:
                    ev = ["--events", SG_EVENTS] if "ptxt" in r else []
                    run(["scripts/eval_shellgame_sd3.py", "--run", f"logdir/sd3fm/{r}", "--checkpoint", ck, "--store", "v2",
                         "--max-swaps", str(mx), "--device", dev, "--episodes", ",".join(map(str, eps))] + ev,
                        f"rollouts_sg_{r}_{gal}.log")


def finalise(Q, exp):
    """Keep only the three standard videos, < 5 MB each: <exp>-<env>.mp4 (+ <exp>-<env>.png still) in Q."""
    for env, stem in FINAL.items():
        src, out = Q / f"{stem}.mp4", Q / f"{exp}-{env}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-crf", "30", "-preset",
                        "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        (Q / f"{stem}_still.png").replace(Q / f"{exp}-{env}.png")
        print(f"{out} {out.stat().st_size / 1e6:.2f} MB", flush=True)
    for f in list(Q.glob("*/*.mp4")) + list(Q.glob("*/*_still.png")):   # intermediates (frame dumps are kept)
        f.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="h2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    keys = EXPERIMENTS[a.exp][0]
    Q = ROOT / "figures/qualitative_checks" / a.exp
    if not a.no_eval:
        evals(keys, Q, a.device)
    qc.S, qc.Q = 8, Q
    qc.MODELS = [PLAIN[k] + (MODELS[k]["dc"], MODELS[k]["sg"], MODELS[k]["og"]) for k in keys]
    qc.cube_drawer(skip=3)
    qc.com_bar(skip=3)
    shell = [m for m in qc.MODELS if m[3] is not None]                 # models trained on the shell game
    full = qc.MODELS
    qc.MODELS = shell
    for gal, _, eps, name in SG_SETS:
        er.shell_game(gal, eps, name)
    qc.MODELS = full
    finalise(Q, a.exp)


if __name__ == "__main__":
    main()
