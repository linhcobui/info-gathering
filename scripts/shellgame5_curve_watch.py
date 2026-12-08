"""Learning curves for the 5-cup shell-game DreamerV3 runs (configs/dreamer/train_shellgame5_k*.yaml).

Watches logdir/world_model/dreamerv3_shellgame5_k*/<run>/checkpoints for wm_step<step>.pt, scores every checkpoint whose
step is a multiple of --every on the 5-cup eval (scripts/eval_shellgame.py --v2, K = 16 majority, imagination seed 0)
into <run>/eval_shellgame/learning_curve/step<step>/v2_k16, then rebuilds per run
    learning_curve.csv   step, exact find + 95% CI per bucket, F1 4-30
    belief_vs_step.csv   step, mean p_hat on the ball's cup / on empty cups, right cup ranked first (strictly highest
                         p_hat of the 5) per bucket
and the figures figures/shellgame5/dreamerv3_k<k>_learning_curve_belief.png and dreamerv3_learning_curves_all.png,
and logs the numbers to one wandb run (group dreamerv3_shellgame5, x-axis train_step).

    CUDA_VISIBLE_DEVICES=0 pixi run python scripts/shellgame5_curve_watch.py [--every 10000] [--until 150000]
"""
import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
EVAL = "data/shellgame5_eval.zarr"
BUCKETS = [("0-3", 0, 3), ("4-10", 4, 10), ("11-20", 11, 20), ("21-30", 21, 30), ("4-30", 4, 30), ("0-30", 0, 30)]


EVAL3 = "data/shellgame_eval_v2.zarr"   # the 3-cup control run (train_shellgame3_k3) is scored on the 3-cup eval v2


def runs():
    pats = ("dreamerv3_shellgame5_k*/*", "dreamerv3_shellgame3_*/*")
    return sorted(p for pat in pats for p in (ROOT / "logdir/world_model").glob(pat) if (p / "checkpoints").is_dir())


def k_of(run):
    """run label: 'k<k>' for a 5-cup run, '3cup-k<k>' for the 3-cup control"""
    m = re.search(r"shellgame(\d)_(\w+?)/", str(run) + "/")
    return m.group(2) if m.group(1) == "5" else f"3cup-{m.group(2)}"


def score(ckpt, out):
    if (out / "summary.json").exists():
        return True
    store = EVAL3 if "shellgame3_" in str(ckpt) else EVAL
    cmd = [sys.executable, "scripts/eval_shellgame.py", "--v2", "--zarr", store, "--checkpoint", str(ckpt),
           "--out", str(out), "--wandb", "off"]
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def belief_row(pq):
    """per_question.csv -> mean p_hat on ball / empty cups, right cup strictly ranked first, per bucket"""
    d = pd.read_csv(pq)
    row = {"pT": d[d.label].p_hat.mean(), "pF": d[~d.label].p_hat.mean()}
    def top(e):
        p = np.sort(e.p_hat.values)
        return bool(e.label.values[e.p_hat.values.argmax()]) and p[-1] > p[-2]
    g = d.groupby("episode")
    first, ns = g.apply(top), g.n_swaps.first()
    for name, lo, hi in BUCKETS:
        sel = (ns >= lo) & (ns <= hi)
        row[f"rank_{name}"] = first[sel].mean() if sel.any() else np.nan
    return row


def rebuild(run):
    lc = run / "eval_shellgame" / "learning_curve"
    rows, brows = [], []
    for d in sorted(lc.glob("step*"), key=lambda p: int(p.name[4:])):
        v2 = d / "v2_k16"
        if not (v2 / "summary.json").exists():
            continue
        step = int(d.name[4:])
        b = {r["bucket"]: r for r in csv.DictReader(open(v2 / "buckets.csv"))}
        row = {"step": step}
        for name, _, _ in BUCKETS:
            if name in b:
                row.update({name: float(b[name]["exact_find"]), f"{name}_lo": float(b[name]["exact_find_lo"]),
                            f"{name}_hi": float(b[name]["exact_find_hi"])})
        if "4-30" in b:
            row["f1_4-30"] = float(b["4-30"]["f1"])
        rows.append(row)
        brows.append({"step": step, **belief_row(v2 / "per_question.csv")})
    if rows:
        pd.DataFrame(rows).to_csv(lc / "learning_curve.csv", index=False)
        pd.DataFrame(brows).to_csv(lc / "belief_vs_step.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(brows)


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as fs
    fs.apply()
    out = ROOT / "figures/shellgame5"
    out.mkdir(parents=True, exist_ok=True)
    cols = [("0-3", fs.OBVIOUS[1], "0–3 swaps"), ("4-10", fs.INTERESTING[0], "4–10"),
            ("11-20", fs.HIGHLIGHT, "11–20"), ("21-30", fs.RIVAL, "21–30")]
    for k, (lc, bl) in curves.items():
        if lc.empty:
            continue
        x = lc.step / 1000
        fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), sharex=True)
        for c, col, lab in cols:
            if c in lc:
                ax[0].plot(x, lc[c], "-o", ms=3, color=col, label=lab)
                ax[0].fill_between(x, lc[f"{c}_lo"], lc[f"{c}_hi"], color=col, alpha=.15, lw=0)
        cups = 3 if k.startswith("3cup") else 5
        what = "0–3 swaps (4,860 of 7,200)" if k.endswith("mix03") else f"exactly {k.split('k')[-1]} swaps"
        ax[0].set_title(f"a) Exact find (majority of 16 ≥ 8)\n{cups} cups, trained on {what}")
        ax[0].set_ylabel("fraction of episodes")
        ax[1].plot(x, bl.pT, "-o", ms=3, color=fs.HIGHLIGHT, label="cup that has the ball")
        ax[1].plot(x, bl.pF, "-o", ms=3, color=fs.OBVIOUS[1], label="empty cups")
        ax[1].axhline(.5, ls="--", lw=.8, color=fs.OBVIOUS[0])
        ax[1].set_title("b) How often the model draws a ball\n(mean fraction of 16 rollouts, 0–30 swaps)")
        for c, col, lab in cols:
            ax[2].plot(x, bl[f"rank_{c}"], "-o", ms=3, color=col, label=lab)
        ax[2].axhline(1 / cups, ls=":", lw=.8, color=fs.OBVIOUS[2])
        ax[2].set_title(f"c) Right cup ranked first\n(highest ball rate of the {cups} cups; chance 1/{cups})")
        for a in ax:
            a.set_ylim(0, 1.02); a.set_xlabel("training step (k)"); a.legend(frameon=False, fontsize=7.5)
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"dreamerv3_{k}_learning_curve_belief.png", dpi=200)
        plt.close(fig)
    # all runs: exact find on unseen-length buckets and right-cup ranking over 0-30
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.1), sharex=True)
    palette = {"k3": fs.INTERESTING[0], "k6": fs.INTERESTING[2], "k9": fs.HIGHLIGHT, "k12": fs.RIVAL,
               "3cup-k3": fs.OBVIOUS[1], "3cup-mix03": fs.OBVIOUS[0]}
    name = lambda k: ("3 cups, 0–3 swaps" if k.endswith("mix03") else f"3 cups, {k.split('k')[-1]} swaps") \
        if k.startswith("3cup") else f"5 cups, {k[1:]} swaps"
    for k, (lc, bl) in sorted(curves.items(), key=lambda kv: (kv[0].startswith("3cup"), kv[0])):
        if lc.empty:
            continue
        x = lc.step / 1000
        ax[0].plot(x, lc["0-30"], "-o", ms=3, color=palette.get(k, "k"), label=f"trained: {name(k)}")
        ax[1].plot(x, bl["rank_0-30"], "-o", ms=3, color=palette.get(k, "k"), label=name(k))
    ax[0].set_title("Exact find, all 0–30-swap eval episodes"); ax[0].set_ylabel("fraction of episodes")
    ax[1].set_title("Right cup ranked first, 0–30 swaps\n(chance 1/5 for 5 cups, 1/3 for 3)")
    ax[1].axhline(1 / 5, ls=":", lw=.8, color=fs.OBVIOUS[2])
    for a in ax:
        a.set_ylim(0, 1.02); a.set_xlabel("training step (k)"); a.legend(frameon=False, fontsize=7.5)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "dreamerv3_learning_curves_all.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=10000)
    ap.add_argument("--until", type=int, default=150000)
    ap.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()
    import wandb
    wb = wandb.init(project="info-gathering-wm", group="dreamerv3_shellgame5", job_type="learning_curve",
                    name="dreamerv3_shellgame5_curves", mode=args.wandb, resume="allow", id="shellgame5-curves")
    wb.define_metric("train_step")
    wb.define_metric("*", step_metric="train_step")
    logged = set()
    while True:
        busy, curves = False, {}
        for run in runs():
            k = k_of(run)
            lc_dir = run / "eval_shellgame" / "learning_curve"
            for ckpt in sorted((run / "checkpoints").glob("wm_step*.pt")):
                step = int(re.findall(r"\d+", ckpt.stem)[0])
                out = lc_dir / f"step{step:06d}" / "v2_k16"
                if step % args.every or (out / "summary.json").exists():
                    continue
                time.sleep(20)   # let a fresh checkpoint finish writing
                print(f"=== {time.ctime()} k={k} {run.name} step {step}", flush=True)
                score(ckpt, out)
                busy = True
            lc, bl = rebuild(run)
            curves[k] = (lc, bl)
            for _, r in lc.merge(bl, on="step").iterrows() if not lc.empty else []:
                key = (k, int(r.step))
                if key not in logged:
                    wb.log({"train_step": int(r.step), **{f"{k}/{c}": float(v) for c, v in r.items()
                                                           if c != "step" and not str(c).endswith(("_lo", "_hi"))}})
                    logged.add(key)
        if curves:
            plot(curves)
        done = runs() and all((r / "eval_shellgame/learning_curve" / f"step{args.until:06d}/v2_k16/summary.json").exists()
                              for r in runs())
        if done:
            break
        if not busy:
            time.sleep(120)
    wb.finish()
    print("all checkpoints scored", flush=True)


if __name__ == "__main__":
    main()
