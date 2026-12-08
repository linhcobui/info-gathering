"""8-draw rollout videos of the best shell-game model, P_{z->future+reward+min I(H;Z)} (sg04s_sd3fm_pbinfomog_s0;
2026-11-24), in the experiment-writeup style (scripts/exp1_rollouts.shell_game): real row on top, 8 imagined draws of
lifting the cup that holds the ball, the scored frame held at the end with p(ball) of 16 rollouts.
Episodes (content only, never chosen on scores): eval v2 103 (4 swaps, an unseen order; the standard one) and the first
10-swap episode of eval v2 (487; training had 0-4 swaps).
Output: figures/qualitative_checks/roll_mini/roll_mini-shell-game-{4,10}swaps.mp4 (+ .png still), small (CRF 30).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import exp1_rollouts as er  # noqa: E402
import qualitative_checks as qc  # noqa: E402

R = "sg04s_sd3fm_pbinfomog_s0"
Q = ROOT / "figures/qualitative_checks/roll_mini"
for gal, mx, ep in (("v2_n0-4_k16", 4, 103), ("v2_n0-10_k16", 10, 487)):
    if not (ROOT / "logdir/sd3fm" / R / "eval_shellgame" / f"{gal}_gallery" / "frames.npz").exists():
        subprocess.run(["pixi", "run", "python", "scripts/eval_shellgame_sd3.py", "--run", f"logdir/sd3fm/{R}", "--store",
                        "v2", "--max-swaps", str(mx), "--device", "cuda:0", "--episodes", str(ep)], cwd=ROOT, check=True)
qc.S, qc.Q = 8, Q
qc.MODELS = [("P_z->future+reward\n+ min I(H;Z)", "P_future", None, (R, ""), None)]
for gal, n, ep in (("v2_n0-4_k16", 4, 103), ("v2_n0-10_k16", 10, 487)):
    er.shell_game(gal, [ep], f"tmp_{n}swaps")
    src = Q / "shell-game" / f"tmp_{n}swaps.mp4"
    out = Q / f"roll_mini-shell-game-{n}swaps.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-crf", "30", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    (Q / "shell-game" / f"ep{ep}_{n}swaps_still.png").replace(Q / f"roll_mini-shell-game-{n}swaps.png")
    src.unlink()
    print(out, f"{out.stat().st_size / 1e6:.2f} MB", flush=True)
