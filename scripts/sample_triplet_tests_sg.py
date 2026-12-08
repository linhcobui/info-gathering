"""Sample tests for qualitative review (docs/TRIPLETLOSS_TESTS.md §2.3), shell game 0-4, g-test episodes.

Test rule (user, 2026-11-19; not conditioned on actions): g's per-frame flag = the max over the 16 predictions of a frame
>= 0.5. For each run of flagged frames: the test starts at the first flagged frame and ends 16 frames after the last
flagged frame. Memory z is read at the frame just before the test (t_q = first flagged frame - 1). Each run is one
test; tests are drawn uniformly from the pool of runs.

Per sampled test: an mp4 of the whole episode (half speed) with the frames outside the test dimmed and g's per-frame
score below; plus a contact sheet of the test frames (what the VLM would see).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, OBVIOUS, apply  # noqa: E402

AFTER = 16
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--fire", type=float, default=0.5)
p.add_argument("--traces", default="outputs/error_classifier_sg/traces_delta_p75_max_fire0.5_cal.json")
p.add_argument("--out", default="outputs/triplet_tests/review")
p.add_argument("--tests", default=None, help="a precomputed pool (e.g. outputs/reward_entropy_sg/tests.json from "
               "scripts/entropy_tests_sg.py: entropy flags, start at the dip in g) instead of runs of --traces")
p.add_argument("--traces2", default=None, help="a second per-frame trace to draw (grey), e.g. g's score")
p.add_argument("--trace-label", default="g score")
a = p.parse_args()

st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
act = st["action"][:]; phase = st["phase"][:]; ball = st["ball_slot"][:]
PHASE = {0: "settle", 1: "start lift", 2: "start lower", 3: "swap", 4: "end lift", 5: "end lower", 6: "tail"}
tr = json.load(open(ROOT / a.traces))


def trace(ep):
    return np.array([np.nan if v is None else v for v in tr[str(ep)]["g"]], float)


tests = []
for ep in sorted(int(e) for e in tr):
    L = int(ends[ep] - st0[ep])
    f = np.flatnonzero(np.nan_to_num(trace(ep), nan=0) >= a.fire)
    if not len(f):
        continue
    br = np.flatnonzero(np.diff(f) > 1)
    for r0, r1 in zip(f[np.r_[0, br + 1]], f[np.r_[br, len(f) - 1]]):
        tests.append(dict(ep=ep, start=int(r0), flag_end=int(r1), end=min(int(r1) + AFTER, L - 1), t_q=int(r0) - 1))
if a.tests:
    tests = json.load(open(ROOT / a.tests))
tr2 = json.load(open(ROOT / a.traces2)) if a.traces2 else None
for t in tests:
    t.setdefault("flag_start", t["start"])
comp = {}
for t in tests:
    k = PHASE[int(phase[st0[t["ep"]] + t["flag_start"]])]; comp[k] = comp.get(k, 0) + 1
print(f"{len(tests)} runs of flags = tests ({len(tr)} episodes); by phase at the first flagged frame: {comp}")
rng = np.random.default_rng(a.seed)
pick = [tests[i] for i in sorted(rng.choice(len(tests), a.n, replace=False))]

apply()
from matplotlib import pyplot as plt  # noqa: E402
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
for q in out.glob("*"):                                                 # one review set at a time
    q.unlink()
meta = []
for i, t in enumerate(pick):
    ep = t["ep"]; s0 = st0[ep]; L = int(ends[ep] - s0)
    mp4 = ROOT / f"data/shellgame_train04s_512px/ep{ep:05d}.mp4"           # only ~600 episodes have one
    frames = (list(iio.imiter(str(mp4), plugin="pyav")) if mp4.exists()
              else list(st["rgb"][s0:s0 + L]))                              # else the store's 224 px frames
    gv = trace(ep)
    ph = phase[s0:s0 + L]; b = ball[s0:s0 + L]; ac = act[s0:s0 + L]
    lifts = [(int(f), int(np.flatnonzero(ac[f])[0]) if ac[f].sum() == 1 else "all") for f in
             np.flatnonzero(np.r_[False, (ac[1:] != ac[:-1]).any(1)] & ac.any(1)) if t["t_q"] <= f <= t["end"]]
    info = dict(t, phase_at_first_flag=PHASE[int(ph[t["flag_start"]])], ball_cup_at_t_q=int(b[t["t_q"]]),
                lift_actions=lifts, swap_frames_in_test=int((ph[t["start"]:t["end"] + 1] == 3).sum()),
                episode_length=L)
    meta.append(info)
    tag = f"test{i + 1}_ep{ep}_f{t['start']}-{t['end']}"
    tmp = out / f"_{tag}"
    tmp.mkdir(exist_ok=True)
    for k in range(L):
        fig = plt.figure(figsize=(5.12, 6.9), dpi=100)
        ax = fig.add_axes([0, 0.26, 1, 0.74])
        img = frames[k].astype(np.float32)
        inside = t["start"] <= k <= t["end"]
        ax.imshow((img if inside else img * 0.35).astype(np.uint8))
        ax.axis("off")
        part = ("TEST: start (g dip)" if k < t["flag_start"] else "TEST: flagged" if k <= t["flag_end"]
                else "TEST: +16 after flags") if inside else \
            ("history" + (" (memory z here)" if k == t["t_q"] else "") if k < t["start"] else "after test")
        ax.text(8, 24 * img.shape[0] / 512, f"frame {k}  {part}", color=HIGHLIGHT if inside else "white",
                fontsize=12, weight="bold")
        bx = fig.add_axes([0.1, 0.06, 0.86, 0.17])
        bx.axvspan(t["start"] - 0.5, t["flag_start"] - 0.5, color=OBVIOUS[2], alpha=0.35, lw=0)
        bx.axvspan(t["flag_start"] - 0.5, t["flag_end"] + 0.5, color=HIGHLIGHT, alpha=0.30, lw=0)
        if tr2 is not None:
            g2 = np.array([np.nan if v is None else v for v in tr2[str(ep)]["g"]], float)
            bx.plot(np.arange(L), g2, color=OBVIOUS[1], lw=1.0)
        bx.axvspan(t["flag_end"] + 0.5, t["end"] + 0.5, color=HIGHLIGHT, alpha=0.12, lw=0)
        bx.plot(np.arange(L), gv, color=HIGHLIGHT, lw=1.3)
        bx.axvline(k, color=OBVIOUS[0], lw=0.8)
        bx.set_xlim(-0.5, L - 0.5); bx.set_ylim(-0.03, 1.03)
        bx.set_ylabel(a.trace_label, fontsize=7)
        bx.set_xlabel("frame (20 fps); dark shade = flagged run, light shade = +16 frames", fontsize=7)
        fig.savefig(tmp / f"{k:04d}.png"); plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "23",
                    str(out / f"{tag}.mp4")], check=True)
    for q in tmp.iterdir():
        q.unlink()
    tmp.rmdir()
    idx = list(range(t["start"], t["end"] + 1)); cols = 8; nr = int(np.ceil(len(idx) / cols))
    fig, axs = plt.subplots(nr, cols, figsize=(cols * 1.3, nr * 1.4), squeeze=False)
    for j, ax in enumerate(axs.ravel()):
        ax.axis("off")
        if j < len(idx):
            ax.imshow(frames[idx[j]])
            flagged = t["flag_start"] <= idx[j] <= t["flag_end"]
            ax.set_title(f"{idx[j]}" + (" flag" if flagged else " start" if idx[j] < t["flag_start"] else ""),
                         fontsize=7, pad=2,
                         color=HIGHLIGHT if flagged else "black")
    fig.suptitle(f"test {i + 1}: episode {ep}; starts {t['start']}, flags {t['flag_start']}–{t['flag_end']}, runs to {t['end']}; "
                 f"memory z at frame {t['t_q']}", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"{tag}_frames.png", dpi=110); plt.close(fig)
    print(tag, json.dumps(info))
json.dump(meta, open(out / "sampled_tests.json", "w"), indent=1)
