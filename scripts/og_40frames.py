"""40 raw frames (= the decoder's open-loop chunk, dec_chunk 8 k5 steps) from the start of a probe lift, for the user to
check by eye what a 40-frame imagination has to cover (2026-12-07). Training play episodes of OGBar v5, 512 px video.
Orange border = the 8 frames the k5 model actually sees (every 5th). Label: frame offset, bar tilt (deg), probe stage.

    pixi run python scripts/og_40frames.py
-> figures/ogbar_40frames/<kind>_ep<e>_f<t0>.png  (kind = tilted / level)
"""
import sys
from pathlib import Path

import subprocess
import matplotlib.pyplot as plt
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figure_style as fs  # noqa: E402

fs.apply(9)
s = zarr.open_group(ROOT / "data/ogbar_v5_train.zarr", mode="r")
ends = s["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
stages = s.attrs["probe_stages"]; LIFT = stages.index("lift")
S = {k: s["segment"][k][:] for k in ("episode", "type", "t_start", "t_end", "probe_tilt_deg", "s_planned")}
c = s["episode"]["com_offset_c"][:]
probe = s.attrs["play_segments"].index("probe")
rng = np.random.default_rng(7)


def pick(kind):
    ok = (S["type"] == probe) & (S["episode"] < 4500)
    tilt = np.abs(S["probe_tilt_deg"]); d = np.abs(S["s_planned"] - c[S["episode"]]) * 100
    ok &= (tilt > 20) if kind == "tilted" else ((tilt < 3) & (d < 3))
    return rng.choice(np.where(ok)[0])


for kind in ("tilted", "level"):
    i = pick(kind); e = int(S["episode"][i]); a = starts[e]
    ps = s["probe_stage"][a + S["t_start"][i]: a + S["t_end"][i]]
    t0 = int(S["t_start"][i] + np.where(ps == LIFT)[0][0])                          # first lift frame of this probe
    t0 -= t0 % 5                                                                     # align to a k5 step
    tilt = np.degrees(s["bar_tilt"][a + t0: a + t0 + 40]); st = s["probe_stage"][a + t0: a + t0 + 40]
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", str(ROOT / f"data/ogbar_v5_train_512px/ep{e:05d}.mp4"),
                          "-vf", f"select=between(n\\,{t0}\\,{t0 + 39})", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-"], capture_output=True, check=True).stdout
    vid = np.frombuffer(raw, np.uint8).reshape(-1, 512, 512, 3); assert len(vid) == 40, vid.shape
    fig, ax = plt.subplots(5, 8, figsize=(16, 10.8))
    for k in range(40):
        A = ax[k // 8, k % 8]; A.imshow(vid[k][::2, ::2]); A.set_xticks([]); A.set_yticks([])
        col = fs.HIGHLIGHT if k % 5 == 0 else fs.FAINT
        for sp in A.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(4 if k % 5 == 0 else 0.6)
        A.set_title(f"+{k}  tilt {tilt[k]:.0f}°  {stages[st[k]] or '-'}", fontsize=9, color=fs.INK if k % 5 == 0 else fs.MUTED)
    fig.suptitle(f"OGBar v5 training ep {e}, frames {t0}–{t0 + 39} (one decoder chunk = 8 k5 steps = 40 frames = 2 s), "
                 f"{kind} probe: grip {S['s_planned'][i] * 100:+.1f} cm, CoM c {c[e] * 100:+.1f} cm, probe tilt "
                 f"{S['probe_tilt_deg'][i]:.0f}°.  Orange = frames the k5 model sees.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = ROOT / f"figures/ogbar_40frames/{kind}_ep{e:05d}_f{t0}.png"; fig.savefig(out, dpi=80); plt.close(fig)
    print(out, "| probe lasts", S["t_end"][i] - S["t_start"][i], "frames; lift..end",
          S["t_end"][i] - t0, "frames", flush=True)
