"""Annotated ~10 s video of one info-gathering expert episode (scripts/generate_ogbar_search.py).

    pixi run python scripts/ogbar_search_video.py --store data/ogbar_v5_search.zarr --ep 3

Top: the 512 px camera view. Bottom strip: the bar in its own coordinates (red end = -x, blue end = +x, as rendered),
the interval that can still hold the CoM after each probe (orange), the current grip point (black), the expert's
estimate (orange line) and the true CoM (red dot; the expert never sees it). Text: probe number, grip point, held tilt,
what the expert concluded. Writes <store>_videos/ep<k>_annotated.mp4.
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import zarr
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--store", default="data/ogbar_v5_search.zarr")
p.add_argument("--ep", type=int, default=0, help="row of the store (episode_index in the jsonl)")
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--fps", type=int, default=20)
a = p.parse_args()

g = zarr.open_group(str(ROOT / a.store), mode="r")
meta = [json.loads(l) for l in open(ROOT / a.store.replace(".zarr", "_episodes.jsonl"))]
m = next(x for x in meta if x["episode_index"] == a.ep)
ends = np.asarray(g["episode_ends"]); t0 = 0 if a.ep == 0 else int(ends[a.ep - 1]); t1 = int(ends[a.ep])
seg = np.asarray(g["segment_type"][t0:t1]); stage = np.asarray(g["probe_stage"][t0:t1])
gs = np.asarray(g["grasp_offset_s"][t0:t1]) * 100; tilt = np.degrees(np.asarray(g["bar_tilt"][t0:t1]))
succ = np.asarray(g["success"][t0:t1]).astype(bool); held = np.asarray(g["pad_contact_l"][t0:t1]) & np.asarray(g["pad_contact_r"][t0:t1])
c = m["c_cm"]; S = m["search"]; T = t1 - t0
frames = imageio.mimread(m["video"], memtest=False)[:T]

# which probe each frame belongs to, and when its reading is known (the hold stage ends: 'lower' = stage 3)
PROBE, SLIDE = 0, 1
pk = np.full(T, -1); k = -1
for t in range(T):
    if seg[t] == PROBE:
        if t == 0 or seg[t - 1] != PROBE or abs(gs[t] - gs[t - 1]) > 0.05:
            k += 1
        pk[t] = k
known = {}                                     # probe k -> first frame its reading is known
for t in range(T):
    if pk[t] >= 0 and stage[t] == 3 and pk[t] not in known:
        known[pk[t]] = t
# probes that slipped give no entry in S: map S entries to probes by grip point
srow = {}
for d in S:
    cand = [kk for kk in sorted(known) if kk not in srow.values() and abs(np.nanmedian(gs[pk == kk]) - d["s"]) < 0.3]
    if cand:
        srow[d["k"]] = cand[0]

W, H0, HS = 512, 512, 210
F_B = "/usr/share/fonts/opentype/urw-base35/P052-Bold.otf"; F_R = "/usr/share/fonts/opentype/urw-base35/P052-Roman.otf"
fb, fr, fs = ImageFont.truetype(F_B, 22), ImageFont.truetype(F_R, 19), ImageFont.truetype(F_R, 15)
ORANGE, RED, BLUE, GREY = (255, 149, 0), (241, 49, 75), (40, 90, 200), (120, 120, 120)
X0, X1 = 40, W - 40
sx = lambda s: X0 + (s + 20) / 40 * (X1 - X0)


def strip(t):
    im = Image.new("RGB", (W, HS), "white"); d = ImageDraw.Draw(im)
    done = [dd for dd in S if dd["k"] in srow and known[srow[dd["k"]]] <= t]
    lo, hi = (done[-1]["lo"], done[-1]["hi"]) if done else (-12.6, 12.6)
    level = done and done[-1]["level"]
    est = done[-1]["s"] if level else (0.5 * (lo + hi) if done else None)
    # text
    if seg[t] == PROBE and pk[t] >= 0:
        kk = pk[t]; row = next((dd for dd in S if srow.get(dd["k"]) == kk), None)
        head = f"probe {kk + 1}: grip at {np.nanmedian(gs[pk == kk]):+.1f} cm"
        if row is not None and known[kk] <= t:
            verdict = "level: grip here" if row["level"] else (
                "blue end went up -> CoM is towards red" if row["tilt"] > 0 else "blue end went down -> CoM is towards blue")
            sub = f"held tilt {row['tilt']:+.1f} deg: {verdict}"
        else:
            sub = f"lifting... tilt now {tilt[t]:+.1f} deg" if held[t] else "gripping the bar"
    elif seg[t] == SLIDE or succ[t]:
        head = f"insert: grip at the estimate {m['est_cm']:+.1f} cm, slide in"
        sub = "SEATED" if succ[:t + 1].any() else f"tilt {tilt[t]:+.1f} deg"
    else:
        head, sub = "", ""
    d.text((12, 6), head, font=fb, fill="black"); d.text((12, 36), sub, font=fr, fill="black")
    # bar diagram
    y = 120
    d.rectangle([sx(-20), y - 7, sx(0), y + 7], fill=(230, 120, 120)); d.rectangle([sx(0), y - 7, sx(20), y + 7], fill=(120, 150, 230))
    d.rectangle([sx(lo), y - 16, sx(hi), y + 16], outline=ORANGE, width=3)
    d.text((sx(lo), y - 40), "CoM must be in here", font=fs, fill=ORANGE)
    if est is not None:
        d.line([sx(est), y - 22, sx(est), y + 22], fill=ORANGE, width=4)
    gnow = gs[t] if np.isfinite(gs[t]) else None
    if gnow is not None and seg[t] in (PROBE, SLIDE):
        d.polygon([(sx(gnow) - 8, y + 34), (sx(gnow) + 8, y + 34), (sx(gnow), y + 20)], fill="black")
        d.text((sx(gnow) - 14, y + 36), "grip", font=fs, fill="black")
    d.ellipse([sx(c) - 6, y - 6, sx(c) + 6, y + 6], fill=RED, outline="white")
    d.text((12, HS - 22), f"red dot = true CoM {c:+.1f} cm (the expert never sees it)",
           font=fs, fill=GREY)
    return im


n_out = int(a.seconds * a.fps); idx = np.linspace(0, T - 1, n_out).round().astype(int)
out = ROOT / a.store.replace(".zarr", "_videos") / f"ep{a.ep}_annotated.mp4"; out.parent.mkdir(parents=True, exist_ok=True)
w = imageio.get_writer(str(out), fps=a.fps, codec="libx264", quality=None, ffmpeg_params=["-crf", "26", "-pix_fmt", "yuv420p"])
for t in idx:
    im = Image.new("RGB", (W, H0 + HS), "white"); im.paste(Image.fromarray(frames[t]).resize((W, H0)), (0, 0)); im.paste(strip(t), (0, H0))
    w.append_data(np.asarray(im))
for _ in range(a.fps):                         # hold the last frame 1 s
    w.append_data(np.asarray(im))
w.close()
Image.fromarray(np.asarray(im)).save(out.with_suffix(".png"))
print(out)
