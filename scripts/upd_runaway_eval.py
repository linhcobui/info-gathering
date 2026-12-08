"""Runaway test of carried-memory updaters on the long v5 search episodes the GCBC policy trains on (2026-12-06; the KL
stage-11 residual updater exploded on 23 of 2,670 of them). For every updater in outputs/com_post/ogpost5_gkl11_*_s0 (+ the
8-d b updater for reference): the carried b over every training search episode (as gcbc_v2.py all_b feeds the policy),
then
  - episodes whose |b| ever exceeds 5 / 50, the largest |b|;
  - out-of-range steps: |b| > 2 x the 99th percentile of the target's |b*| on play data (metrics.json target_norm_p99);
  - mean |b| by frame (0-1000 = the play-episode horizon, beyond it = longer than any DMT training episode);
  - the per-dim spread the policy's input scaling would see (median over dims of the std over all steps).
No targets exist on the search episodes (the teacher never ran there), so this measures stability, not accuracy.

    OGBAR_VER=v5 pixi run python scripts/upd_runaway_eval.py
-> outputs/com_post/upd_runaway_eval.{json,md}
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); A = ap.parse_args()
sys.argv = ["gcbc_v2.py", "train", "--device", A.device]
spec = importlib.util.spec_from_file_location("g", ROOT / "scripts/gcbc_v2.py"); g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
D = g.load_data(); eps = np.array(D["tr"])
runs = sorted(p.parent.name for p in (ROOT / "outputs/com_post").glob("ogpost5_gkl11_*_s0/updater.pt")) + ["ogpost5_a4rr_infomix_b8_s0"]
res, lines = {}, ["| updater | cell | noise | stitch | eps \\|b\\|>5 | eps \\|b\\|>50 | max \\|b\\| | out-of-range steps | "
                  "mean \\|b\\| frames 0-1000 / 1000-1500 / 1500+ | per-dim std (median) | read-out R2 after >=2 probes | "
                  "stitch4 err steps 0-200 / 200-400 / 400-600 / 600+ |", "|" + "---|" * 12]
for run in runs:
    ck = torch.load(ROOT / "outputs/com_post" / run / "updater.pt", map_location="cpu", weights_only=False)
    u = g.Updater(ck["model"]).to(g.dev).eval(); g.MD = int(u.b0.shape[0])
    with torch.no_grad():
        B = g.all_b(u, D, eps).numpy()
    met = json.load(open(ROOT / "outputs/com_post" / run / "metrics.json"))
    p99 = met.get("target_norm_p99")
    mx = np.array([np.linalg.norm(B[D["starts"][e]:D["ends"][e]:g.K], axis=1).max() for e in eps])
    rows = np.concatenate([np.arange(D["starts"][e], D["ends"][e], g.K) for e in eps])
    fr = np.concatenate([np.arange(0, D["ends"][e] - D["starts"][e], g.K) for e in eps])
    nb = np.linalg.norm(B[rows], axis=1)
    oor = float((nb > 2 * p99).mean()) if p99 else None
    seg = [float(nb[(fr >= lo) & (fr < hi)].mean()) if ((fr >= lo) & (fr < hi)).any() else None
           for lo, hi in ((0, 1000), (1000, 1500), (1500, 10 ** 9))]
    sd = float(np.median(B[rows].std(0)))
    a = ck["args"]
    r = dict(cell=a.get("cell", "residual"), noise=a.get("state_noise", 0.0), stitch=a.get("stitch", 1),
             eps_over5=int((mx > 5).sum()), eps_over50=int((mx > 50).sum()), max_norm=float(mx.max()), out_of_range=oor,
             mean_norm_by_frame=seg, per_dim_std_median=sd, readout_r2_2plus=met.get("carried_b_c_r2_after_2plus_probes"),
             readout_r2_all=met.get("carried_b_c_r2_all"),
             stitch4=[met.get(f"stitch4_mse_steps_{lo}_{hi}") for lo, hi in ((0, 200), (200, 400), (400, 600), (600, 1000))])
    res[run] = r
    f = lambda x: "-" if x is None else f"{x:.3g}"
    lines.append(f"| {run} | {r['cell']} | {r['noise']} | {r['stitch']} | {r['eps_over5']} | {r['eps_over50']} | {r['max_norm']:.3g} | "
                 f"{f(oor)} | {' / '.join(f(x) for x in seg)} | {sd:.3g} | {f(r['readout_r2_2plus'])} | {' / '.join(f(x) for x in r['stitch4'])} |")
    print(lines[-1], flush=True)
(ROOT / "outputs/com_post/upd_runaway_eval.json").write_text(json.dumps(res, indent=1) + "\n")
hdr = ["# Carried-memory updaters: runaway on long search episodes + accumulation test", "",
       f"{len(eps)} v5 search training episodes (frames up to {max(D['ends'][e] - D['starts'][e] for e in eps)}; DMT trained on "
       "play episodes <= 1000 frames). |b| = Euclidean norm of the carried memory; out-of-range = share of k5 steps with |b| > 2 x "
       "the 99th pct of the target's norm on play data. Read-out R2 = 15-NN CoM read-out of the carried b on play episodes "
       "4500-4999 after >= 2 probes (metrics.json). stitch4 err = squared error (summed over dims) of the carried b vs the "
       "per-episode target over 4 held-out play episodes run back to back, by step position (steps 0-200 = the first episode).", ""]
(ROOT / "outputs/com_post/upd_runaway_eval.md").write_text("\n".join(hdr + lines) + "\n")
print("wrote outputs/com_post/upd_runaway_eval.md")
