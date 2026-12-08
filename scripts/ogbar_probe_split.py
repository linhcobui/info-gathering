"""OGBar recall split by evidence (user 2026-12-04): the standard 3-column table for any world model on the CoM bar.

    OGBAR_VER=v5 pixi run python scripts/ogbar_probe_split.py ogv5_sd3fm_h8f16_s0 ogv5_sd3fm_pa4rrinfomix_s0 [--split held-out]

Columns (each a set of probes; the score is the imagined bar tilt in the hold, read by the tilt reader):
  first   each episode's FIRST probe: no tilt of this bar seen yet -> what the model knows without evidence
  level   later probes with >= 1 earlier LEVEL lift in the episode (true hold tilt < --level-deg): the most precise
          evidence (the CoM is within ~4.5 cm of that grip point)
  tilted  later probes whose earlier lifts were ALL tilted: evidence of the side, less of the position
Per column: err = mean |imagined - true| tilt (deg), averaged per episode then over episodes; sign = share of the
imagined draws (4 per probe) tilting the right way, same averaging; n = probes / episodes; gain = paired drop in err
from the same episode's first probe (deg, + = better after evidence). A memory that recognises training episodes is
already good in `first` on seen episodes; real inference shows as gain on held-out episodes.
Inputs: recall CSVs of scripts/ogbar_recall_eval.py (later probes: recall_<run>.csv, first: recall_<run>_first.csv;
seen = <dir>/seen (episodes 0-499; later probes also in <dir>/seen_b), held-out = <dir>, episodes 4500-4999).
Output: table to stdout + <dir>/probe_split_<split>.csv (one row per run x column).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

OGV = os.environ.get("OGBAR_VER", "v4")
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="WM run names (logdir/sd3fm/<run>)")
p.add_argument("--split", choices=["held-out", "seen"], default="held-out")
p.add_argument("--dir", default=None, help="recall CSV dir (default figures/ogbar_recall_v5 for v5, figures/ogbar_recall for v4)")
p.add_argument("--level-deg", type=float, default=5.0)
a = p.parse_args()
D = ROOT / (a.dir or ("figures/ogbar_recall_v5" if OGV == "v5" else "figures/ogbar_recall"))


def load(run):
    if a.split == "held-out":
        first, later = [D / f"recall_{run}_first.csv"], [D / f"recall_{run}.csv"]
    else:
        first, later = [D / "seen" / f"recall_{run}_first.csv"], [D / "seen" / f"recall_{run}.csv", D / "seen_b" / f"recall_{run}.csv"]
    missing = [str(f) for f in first + later if not f.exists()]
    if missing:
        return None, missing
    f = pd.concat([pd.read_csv(x) for x in first]).assign(first=True)
    l = pd.concat([pd.read_csv(x) for x in later]).assign(first=False)
    return pd.concat([f, l]).sort_values(["ep", "k_probe"]), None


out = []
for run in a.runs:
    d, missing = load(run)
    if d is None:
        print(f"{run}: missing {missing}"); continue
    rows = []
    for ep, g in d.groupby("ep"):
        tr = g.truth_deg.abs().values
        for i, r in enumerate(g.itertuples()):
            col = "first" if r.first else ("level" if (tr[:i] < a.level_deg).any() else "tilted")
            rows.append(dict(ep=ep, col=col, err=r.abs_err, sign=r.sign_right))
    r = pd.DataFrame(rows)
    fe = r[r.col == "first"].groupby("ep").err.mean()
    line = [f"{run:34s}"]
    for col in ["first", "level", "tilted"]:
        x = r[r.col == col]
        if not len(x):
            line.append(f"{col}: -"); continue
        e = x.groupby("ep").err.mean(); s = x.groupby("ep").sign.mean()
        gain = (fe.reindex(e.index) - e).dropna().mean() if col != "first" else np.nan
        out.append(dict(run=run, split=a.split, column=col, err_deg=e.mean(), sign=s.mean(), n_probes=len(x),
                        n_eps=x.ep.nunique(), paired_gain_deg=gain))
        line.append(f"{col} {e.mean():5.1f}° {100 * s.mean():4.1f}% n={len(x)}/{x.ep.nunique()}"
                    + ("" if col == "first" else f" gain {gain:+.1f}°"))
    print(" | ".join(line))
if out:
    pd.DataFrame(out).to_csv(D / f"probe_split_{a.split}.csv", index=False)
    print(f"-> {D / f'probe_split_{a.split}.csv'}")
