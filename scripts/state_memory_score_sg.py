"""Score P_states G1 beliefs on the shell game against the ideal observer (docs/ABLATIONS.md section 12e).
Privileged data (ball_start, start_action, swap_pairs, lifts) is read ONLY here.

    pixi run python scripts/state_memory_score_sg.py [--dir annotate] [--eps selection|all]

State map (written once by Claude after consolidation, 2026-11-19, frozen): a Qwen state's ball slot is its
`ball_location` value: under_left_cup -> 0, under_middle_cup -> 1, under_right_cup -> 2 (slot 0 = image left,
checked on the 224 px frames); on_floor -> no slot (the ball is always under some cup in this env: "on floor" means
"visible right now"). Every other property (cup_arrangement, ball_velocity) is summed over.

Ideal belief b*_t over slots 0..2: uniform until the start lift shows (frame 6 = 2 settle + 4 up); then one-hot on
ball_start if all cups were lifted or the lifted cup held the ball, else 0 on the lifted cup and 1/2 on the others;
swap k (frames 14+6k .. 14+6k+5) swaps the two entries at its last frame (as ball_slot does); an end lift shows its
cup from onset+4 and conditions on ball_here.

Metrics (frames of each episode, then averaged over episodes):
- json_ok, valid updates, invalid reasons;
- floor mass: mean Qwen probability on on_floor states;
- TV: total variation 1/2 sum_s |b_t(s) - b*_t(s)| over the 3 slots, Qwen's slot mass renormalised (all mass on the
  floor -> uniform);
- at t* = onset of the first end lift (the ball is not visible yet): expected accuracy of Qwen's MAP slot (1/#ties
  if the true slot is among the ties), the ideal observer's own expected accuracy, and how often Qwen's belief at t*
  is already one-hot on the truth when the ideal one is not (backdating = a leak from later frames of the clip).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs/state_memory/g1_sg04s_20fps"
STORE = ROOT / "data/shellgame_train04s.zarr"
SLOT = {"under_left_cup": 0, "under_middle_cup": 1, "under_right_cup": 2}


def ideal(e, g, starts, ends, L):
    s0, n = starts[e], ends[e] - starts[e]
    b = np.full(3, 1 / 3)
    B = np.zeros((n, 3))
    sa, bs = g["start_action"][e], int(g["ball_start"][e])
    pairs = [p for p in g["swap_pairs"][e] if p[0] >= 0]
    lifts = sorted((int(o), int(sl), int(h)) for o, sl, h, ep in L if ep == e)   # onset_frame is episode-relative
    ev = {6: ("start",)}
    for k, (i, j) in enumerate(pairs):
        ev[14 + 6 * k + 5] = ("swap", int(i), int(j))
    for o, sl, h in lifts:
        ev.setdefault(o + 4, ("lift", sl, h))
    for t in range(n):
        if t in ev:
            x = ev[t]
            if x[0] == "start":
                if sa.sum() == 3 or sa[bs]:
                    b = np.eye(3)[bs]
                else:
                    b = np.where(sa > 0, 0.0, 0.5)
            elif x[0] == "swap":
                b[[x[1], x[2]]] = b[[x[2], x[1]]]
            else:
                _, sl, h = x
                b = np.eye(3)[sl] if h else np.where(np.arange(3) == sl, 0, b)
                b = b / b.sum()
        B[t] = b
    return B, (lifts[0][0] if lifts else None)


def exp_acc(b, truth):
    m = np.isclose(b, b.max(), atol=1e-6)
    return m[truth] / m.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="annotate")
    p.add_argument("--eps", choices=["selection", "all"], default="selection")
    a = p.parse_args()
    import state_memory_g1 as sm
    sm.set_dataset("sg04s20")
    states = json.loads((OUT / "states.json").read_text())
    smap = [SLOT.get(str(s["values"].get("ball_location"))) for s in states["states"]]
    g = zarr.open_group(str(STORE), mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    L = list(zip(g["lifts/onset_frame"][:], g["lifts/slot"][:], g["lifts/ball_here"][:], g["lifts/episode"][:]))
    slot = g["ball_slot"]
    eps = json.loads((OUT / "episodes.json").read_text())["annotate"] if a.eps == "selection" else None
    files = [OUT / a.dir / f"ep{e:05d}.json" for e in eps] if eps else sorted((OUT / a.dir).glob("ep*.json"))
    files = [f for f in files if f.exists()]
    rows, reasons = [], {}
    for f in files:
        rec = json.loads(f.read_text())
        e = rec["episode"]
        n = int(ends[e] - starts[e])
        Q = sm.frame_beliefs(rec, n)                                   # n x |S|
        M = np.zeros((len(smap), 4))
        for k, sl in enumerate(smap):
            M[k, 3 if sl is None else sl] = 1
        Qs = Q @ M                                                     # n x (3 slots + floor)
        floor = Qs[:, 3]
        cups = Qs[:, :3]
        cups = np.where(cups.sum(1, keepdims=True) > 0, cups / np.maximum(cups.sum(1, keepdims=True), 1e-12), 1 / 3)
        B, tstar = ideal(e, g, starts, ends, L)
        tv = 0.5 * np.abs(cups - B).sum(1)
        calls = rec["calls"]
        ups = [u for c in calls for u in ((c.get("parsed") or {}).get("updates") or []) if isinstance(u, dict)]
        for u in ups:
            if not u.get("valid", True):
                reasons[u.get("invalid_reason", "?").split(" != ")[0]] = reasons.get(
                    u.get("invalid_reason", "?").split(" != ")[0], 0) + 1
        row = dict(episode=e, n_swaps=int(g["n_swaps"][e]), json_ok=np.mean([c["json_ok"] for c in calls]),
                   n_updates=len(ups), n_valid=len(rec["updates"]), floor=float(floor.mean()), tv=float(tv.mean()))
        if tstar is not None:
            truth = int(slot[starts[e] + tstar])
            row.update(acc=float(exp_acc(cups[tstar], truth)), ideal_acc=float(exp_acc(B[tstar], truth)),
                       tv_tstar=float(tv[tstar]),
                       backdated=bool(B[tstar].max() < 0.99 and cups[tstar][truth] > 0.99))
        rows.append(row)
    keys = ["json_ok", "n_updates", "n_valid", "floor", "tv", "tv_tstar", "acc", "ideal_acc", "backdated"]
    summ = {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}
    by_n = {}
    for nsw in sorted({r["n_swaps"] for r in rows}):
        rr = [r for r in rows if r["n_swaps"] == nsw and "acc" in r]
        by_n[nsw] = dict(n=len(rr), acc=float(np.mean([r["acc"] for r in rr])),
                         ideal_acc=float(np.mean([r["ideal_acc"] for r in rr])),
                         tv=float(np.mean([r["tv"] for r in rr])))
    res = dict(n_episodes=len(rows), summary=summ, by_n_swaps=by_n, invalid_reasons=reasons, episodes=rows)
    (OUT / f"score_{a.dir}_{a.eps}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
