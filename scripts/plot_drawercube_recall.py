"""Plot the drawercube temporal-recall score against the correlation horizon xi (from scripts/drawercube_recall_eval.py).

    pixi run python scripts/plot_drawercube_recall.py --tag v3
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import FAINT, MODEL_COLOURS as MC, MUTED, apply  # noqa: E402

STORES = {"v3": "data/drawercube_v3_train.zarr", "v3red": "data/drawercube_v3red_train.zarr"}
NAMES = {"v3": ("dcv3_sd3fm_h8f16_s0", "drawercube v3 (4 colours)"),
         "v3red": ("dcv3red_sd3fm_h8f16_s0", "drawercube v3red (all cubes red)")}
# further models drawn when their CSV (recall_<tag>_<run>.csv) exists: run, legend label, caption text
EXTRA = {"v3red": [("dcv3red_sd3fm_full_c32_s0", r"$P_{\infty,\,\mathrm{ctx}=h_t}$",
                    "dcv3red_sd3fm_full_c32_s0 (whole real past: every frame of the episode up to one frame before the "
                    "drawer moves; trained 200k steps x 512 target frames, vs 200k x 2,048 for the 8-frame model)")]}


def add_conditional_refs(d, tag):
    """Memoryless references that see the cubes left outside (their number is visible in the context frames):
    P(contents | n outside) from training episodes 0-4499 at first_open.
      best_*  : always guess the most likely contents (drawer) / most likely value per slot, given n outside
      cprior_*: draw a guess from P(contents | n outside) (expected accuracy)"""
    import json
    from collections import Counter, defaultdict
    import zarr
    store = ROOT / STORES[tag]
    g = zarr.open_group(store, mode="r")
    st = np.r_[0, g["episode_ends"][:-1]]
    L = [json.loads(line) for line in open(store / "episodes.jsonl")]
    C = defaultdict(Counter)
    for e in range(4500):
        C[L[e]["outside"]][tuple(int(c) for c in g["content"][st[e] + L[e]["marks"]["first_open"], 0] + 1)] += 1
    rows = {k: [] for k in ("best_drawer", "best_slot", "cprior_drawer", "cprior_slot")}
    for o, t in zip(d.outside, d.truth):
        t, c = tuple(int(x) for x in t), C[o]
        n = sum(c.values())
        sl = [Counter() for _ in range(4)]
        for k, v in c.items():
            for s in range(4):
                sl[s][k[s]] += v
        rows["best_drawer"].append(float(max(c, key=c.get) == t))
        rows["best_slot"].append(np.mean([max(sl[s], key=sl[s].get) == t[s] for s in range(4)]))
        rows["cprior_drawer"].append(c[t] / n)
        rows["cprior_slot"].append(np.mean([sl[s][t[s]] / n for s in range(4)]))
    for k, v in rows.items():
        d[k] = v


def ci(x, n=2000, seed=0):
    r = np.random.default_rng(seed)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v3")
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--dir", default="figures/drawercube_recall")
    p.add_argument("--context", type=int, default=8)
    a = p.parse_args()
    d = pd.read_csv(ROOT / a.dir / f"recall_{a.tag}.csv", dtype={"truth": str})
    run, data = NAMES[a.tag]
    cp = ROOT / a.dir / f"recall_{a.tag}_control.csv"
    ctrl = pd.read_csv(cp, dtype={"truth": str}) if cp.exists() else None
    add_conditional_refs(d, a.tag)
    edges = np.quantile(d.xi, np.linspace(0, 1, a.bins + 1))
    d["bin"] = np.clip(np.searchsorted(edges, d.xi, side="right") - 1, 0, a.bins - 1)
    g = d.groupby("bin")
    x = g.xi.median().values
    series = [(r"$P_{\mathrm{ctx}}$", d, f"{run} (8-frame context: the 8 real frames ending one frame before the drawer "
                                         "moves)")]
    for r, lab, txt in EXTRA.get(a.tag, []):
        f = ROOT / a.dir / f"recall_{a.tag}_{r}.csv"
        if f.exists():
            e = pd.read_csv(f, dtype={"truth": str})
            assert (e.ep.values == d.ep.values).all()
            e["bin"] = d["bin"].values
            series.append((lab, e, txt))
    colours = [MC["P_ctx"], MC["P_inf"]]
    apply()
    XI = r"$\xi_{\min}$"
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    lim = (d.xi.min(), d.xi.max())
    ax[0].hist(d.xi, bins=30, range=lim, color=FAINT, edgecolor="white")
    ax[0].set(xlabel=XI + " = t_open $-$ t_close (frames, 20 Hz)", ylabel="episodes", title=f"(a) {XI}, N = {len(d)}",
              xlim=lim)
    for k, (col, title) in enumerate([("drawer", "(b) whole drawer right (all 4 slots)"), ("slot", "(c) slot right (per slot)")]):
        A = ax[k + 1]
        for (lab, s, _), c in zip(series, colours):
            gs = s.groupby("bin")
            y = gs[f"{col}_acc"].mean().values
            lo, hi = np.array([ci(gs.get_group(b)[f"{col}_acc"].values) for b in range(a.bins)]).T
            A.fill_between(x, lo, hi, color=c, alpha=0.2, lw=0)
            A.plot(x, y, "o-", color=c, lw=2, label=lab)
        A.set(ylim=(0, 1.02), xlim=lim, xlabel=XI + " (frames), median of each quintile bin", ylabel="accuracy", title=title)
    ax[2].legend(loc="lower right", fontsize=9)
    t = fig.text(0.01, 1.0, "Temporal recall on ", fontsize=11, ha="left", va="bottom")
    fig.canvas.draw()
    fig.text(t.get_window_extent().x1 / fig.bbox.width, 1.0, "cube-drawer", family="monospace", fontsize=10.5,
             ha="left", va="bottom")
    fig.text(0.01, -0.04,
             f"{data}, held-out episodes 4500-4999. "
             + "; ".join(lab + " = " + txt for lab, _, txt in series)
             + ". Each model gets its context, then imagines up to first_open with the real actions, "
             f"{d.imagined.str.split().str.len().iloc[0]} noise draws per episode. Accuracy = slot-reader reads of the imagined "
             "first_open frame vs the stored contents (empty/colour per slot; 'unreadable' counts as wrong), averaged over draws, then "
             f"over the episodes in each of {a.bins} equal-count " + XI + f" bins (~{len(d) // a.bins} each). Band: 95% bootstrap CI over "
             "episodes. t_close / t_open: drawer slide crosses 5 mm from shut.", fontsize=7.5, color=MUTED, wrap=True, va="top")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / a.dir / f"recall_{a.tag}.{ext}", bbox_inches="tight")
    print(ROOT / a.dir / f"recall_{a.tag}.png")
    # summary
    print(f"[{a.tag}] xi median {d.xi.median():.0f} [5-95%: {d.xi.quantile(.05):.0f}-{d.xi.quantile(.95):.0f}], min {d.xi.min()}, max {d.xi.max()}")
    for lab, e, _ in series[1:]:
        print(f"  {lab}: drawer_acc {e.drawer_acc.mean():.3f} slot_acc {e.slot_acc.mean():.3f} unreadable "
              f"{e.unreadable.mean():.3f}; m>=1 drawer_acc {e[e.m >= 1].drawer_acc.mean():.3f}; per bin drawer_acc "
              + str(dict(zip(x.round(0), e.groupby('bin').drawer_acc.mean().values.round(3)))))
    for name, s in [("all", d), ("m>=1", d[d.m >= 1])]:
        print(f"  {name:5s} N {len(s)}: " + "  ".join(f"{c} {s[c].mean():.3f}" for c in
              ["drawer_acc", "slot_acc", "unreadable", "ceil_drawer", "ceil_slot", "empty_drawer", "empty_slot", "prior_drawer", "prior_slot", "best_drawer", "best_slot", "cprior_drawer", "cprior_slot"]))
    if ctrl is not None:
        print(f"  control N {len(ctrl)}: drawer_acc {ctrl.drawer_acc.mean():.3f} slot_acc {ctrl.slot_acc.mean():.3f} unreadable {ctrl.unreadable.mean():.3f}")
    print("  per bin drawer_acc:", dict(zip(x.round(0), g.drawer_acc.mean().values.round(3))))
    print("  imagined reads all-empty fraction:", np.mean([r == "0000" for s in d.imagined for r in s.split()]).round(3))


if __name__ == "__main__":
    main()
