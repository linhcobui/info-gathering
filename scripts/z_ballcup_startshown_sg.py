"""How well does the frozen SMT memory z_t (P_z->future + reward) decode the ball's CURRENT cup, on episodes whose
start lift SHOWED the ball (so the cup is knowable from the past at every frame after the reveal)? (user, 2026-11-25)

Probes z_t (512) -> ball_slot (3), fitted on start-shown training episodes 0..6699 of shellgame_train04s, frames from the
first start_lower frame on (the ball has been seen; earlier frames are excluded):
  linear  multinomial logistic regression (scripts/smt_sd3_probe.py fit_probe)
  mlp     512-512-512-3 GELU (scripts/smt_sd3_probe.py fit_mlp)
  knn15   15-nearest-neighbour on 40k fit frames
Scored on
  monitor: start-shown episodes 6700..7199 (the SMT trained on them, the probes did not), at the settled moments
           "k swaps done": k = 0 -> last frame before the first swap; k >= 1 -> last frame of swap k (ball_slot already
           updated); plus "end lifts" = every end-lift/lower frame. Reference: guess the start cup.
  eval v2: z at the last context frame (last swap frame) of every eval-v2 episode (all start-shown), by swap count
           0..10, 4 swaps split seen / unseen order.
The true cup is used only to fit and score the probes. Writes figures/smt_probe/<run>_startshown/{monitor,eval_v2}.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from info_gathering.shellgame import allowed_sequences  # noqa: E402
from smt_sd3_probe import fit_mlp, fit_probe  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="sg04s_smt_reward_unif0p1_s0")
p.add_argument("--device", default="cuda:1")
a = p.parse_args()
import torch  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

dev = torch.device(a.device)
key = f"smt_z/{a.run}"
ts = zarr.open_group(str(ROOT / "data/shellgame_train04s.zarr"), mode="r")
Z = zarr.open_group(str(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"), mode="r")[key][:].astype(np.float32)
ends = ts["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
ph, ball = ts["phase"][:], ts["ball_slot"][:].astype(np.int64)
shown, bstart, nsw = ts["start_shown"][:], ts["ball_start"][:], ts["n_swaps"][:]
P = {k: v for k, v in ts.attrs["phases"].items()}


def after_reveal(ep):
    lo, hi = starts[ep], ends[ep]
    f = lo + np.flatnonzero(ph[lo:hi] == P["start_lower"])[0]
    return np.arange(f, hi)


def moments(ep):
    """{k: global frame} for k swaps done, plus 'end' frames."""
    lo, hi = starts[ep], ends[ep]
    pe = ph[lo:hi]
    sw = np.flatnonzero(pe == P["swap"])
    first_sw = sw[0] if len(sw) else np.flatnonzero(pe == P["end_lift"])[0]
    out = {0: lo + first_sw - 1}
    for k in range(len(sw) // 6):
        out[k + 1] = lo + sw[6 * k + 5]
    out["end"] = lo + np.flatnonzero((pe == P["end_lift"]) | (pe == P["end_lower"]))
    return out


fit_eps = [e for e in range(6700) if shown[e]]
mon_eps = [e for e in range(6700, 7200) if shown[e]]
fit_rows = np.concatenate([after_reveal(e) for e in fit_eps])
rs = np.random.default_rng(0)
fit = rs.choice(fit_rows, min(150_000, len(fit_rows)), replace=False)
lin = fit_probe(Z[fit], ball[fit], dev)
mlp = fit_mlp(Z[fit], ball[fit], dev)
knn = KNeighborsClassifier(15).fit(Z[fit[:40_000]], ball[fit[:40_000]])
probes = dict(linear=lin.predict, mlp=mlp.predict, knn15=knn.predict)

# ---- monitor: settled moments
mon = {}
for e in mon_eps:
    for k, g in moments(e).items():
        mon.setdefault(k, []).append((np.atleast_1d(g), e))
rows = []
for k in [k for k in mon if k != "end"] + ["end"]:
    g = np.concatenate([x for x, _ in mon[k]])
    eps = np.concatenate([np.full(len(x), e) for x, e in mon[k]])
    r = dict(moment=f"{k} swaps done" if k != "end" else "end lifts (all frames)", n=int(len(g)))
    for name, f in probes.items():
        r[name] = round(float((f(Z[g]) == ball[g]).mean()), 3)
    r["guess_start_cup"] = round(float((bstart[eps] == ball[g]).mean()), 3)
    rows.append(r)
mon_rows = rows

# ---- eval v2 context end
es = zarr.open_group(str(ROOT / "data/shellgame_eval_v2.zarr"), mode="r")
EZ = zarr.open_group(str(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr"), mode="r")[key][:].astype(np.float32)
ee = es["episode_ends"][:].astype(np.int64); es0 = np.r_[0, ee[:-1]]
n_e, fin, st_e, sh_e = es["n_swaps"][:], es["final_slot"][:], es["ball_start"][:], es["start_shown"][:]
keep = np.flatnonzero((n_e <= 10) & (sh_e == 1))
X = EZ[es0[keep] + es["context_len"][:][keep] - 1]
tcfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
seen_set = {tuple(map(tuple, q)) for n in range(int(tcfg["max_swaps"]) + 1)
            for q in allowed_sequences(n, tcfg.get("swap_subset"))}
pairs = es["swap_pairs"][:]
seen = np.array([tuple(tuple(int(x) for x in pr) for pr in pairs[e][:n_e[e]]) in seen_set for e in keep])
preds = {name: f(X) for name, f in probes.items()}
y, n = fin[keep], n_e[keep]
groups = [("0-3 (all seen)", n <= 3), ("4 seen", (n == 4) & seen), ("4 unseen", (n == 4) & ~seen)]
groups += [(str(k), n == k) for k in range(5, 11)] + [("5-10", n >= 5)]
ev_rows = []
for gname, m in groups:
    r = dict(group=gname, n=int(m.sum()))
    for name in probes:
        r[name] = round(float((preds[name][m] == y[m]).mean()), 3)
    r["guess_start_cup"] = round(float((st_e[keep][m] == y[m]).mean()), 3)
    ev_rows.append(r)

out = ROOT / f"figures/smt_probe/{a.run}_startshown"; out.mkdir(parents=True, exist_ok=True)
import pandas as pd  # noqa: E402
pd.DataFrame(mon_rows).to_csv(out / "monitor.csv", index=False)
pd.DataFrame(ev_rows).to_csv(out / "eval_v2.csv", index=False)
print(json.dumps(dict(fit_eps=len(fit_eps), mon_eps=len(mon_eps), fit_frames=len(fit)), indent=0))
print(pd.DataFrame(mon_rows).to_string(index=False))
print(pd.DataFrame(ev_rows).to_string(index=False))
