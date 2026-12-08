"""Live status of the rate-annealing runs (docs/RATE_ANNEALING_PROTOCOL.md): one Markdown page and four figures.

Reads files only (CPU, no torch): the job list logs/rate/jobs.json, the queue's record logs/rate/queue_state.json,
every run's logdir/smt_sd3/<run>/{training,validation}.jsonl (a half-written last line is skipped; a resumed run's
re-logged steps keep their last copy) and logdir/smt_sd3/rate_calib.json. Writes

    docs/RATE_ANNEALING_STATUS.md                     one table per group of runs + the lambda* rule + definitions
    figures/rate_annealing/live/heating_det.png       M1 vs its lambda = 0 control (+ R0-cont), against step
    figures/rate_annealing/live/heating_gauss.png     M1-G vs its control (+ R0-cont), against step
    figures/rate_annealing/live/phase_vs_lambda.png   stage-end values of the anneals against lambda
    figures/rate_annealing/live/baselines.png         from-scratch runs against step

    pixi run python scripts/rate_status.py                                                 # one pass
    nohup pixi run python scripts/rate_status.py --loop 600 > logs/rate/status.log 2>&1 &  # every 10 min

Collapse = z spread < 1e-4 AND memory gain < 1e-5 (the trainer's --stop-on-collapse rule). z spread alone is not
enough: the deterministic anneals shrink z to a spread of ~1e-4 while the head still uses it as much as R0 does.
"""
import argparse
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figure_style as fs  # noqa: E402

LOGS = ROOT / "logs/rate"
OUT_MD = ROOT / "docs/RATE_ANNEALING_STATUS.md"
FIG_DIR = ROOT / "figures/rate_annealing/live"
FIG_REL = "../figures/rate_annealing/live"
R0 = "sg04s_smt_reward_unif0p1_s0"
SPREAD_MIN, GAIN_MIN = 1e-4, 1e-5          # collapse rule (train_smt_sd3.py --stop-on-collapse)
TOL_D, TOL_REV = 1.05, 1.10                 # protocol section 5: the lambda* rule
GPU_NAMES = {0: "4090", 1: "3060 Ti"}       # PCI order, as in rate_queue.py
STALE_MIN = 15
COL = dict(method=fs.HIGHLIGHT, control=fs.INTERESTING[0], ref=fs.MUTED, fast=fs.INTERESTING[1],
           gkl=fs.INTERESTING[3], b2=fs.RIVAL, b0=fs.INK, k00=fs.INTERESTING[5], k07=fs.INTERESTING[2],
           k15=fs.INTERESTING[4])
CODES = [(r"_hold\d+$", "hold"), (r"_cool$", "cooling"), (r"^ra_m1ctl_", "control"), (r"^ra_m1fast_det", "M1-fast"),
         (r"^ra_m1_det", "M1"), (r"^ra_m1_gmc", "M1-G"), (r"^ra_m1_gkl", "M1-G-KL"), (r"^ra_r0cont", "R0-cont"),
         (r"^ra_b0_det", "B0"), (r"^ra_b0_gmc", "B0-G"), (r"^ra_b1_det", "B1"), (r"^ra_b1_gmc", "B1-G′"),
         (r"^ra_b1_gkl", "B1-G"), (r"^ra_b2_gkl", "B2-G"), (r"^sg04s_smt_reward_unif0p1_s", "R0 replicate")]
GROUPS = ["Anneals from R0 and their λ = 0 controls (seed 0)", "Reference", "Holds and cooling (from seed-0 anneals)",
          "From-scratch baselines", "Replication seeds", "Other"]
_cache = {}


# ----------------------------------------------------------------------------------------------- reading

def read_json(path, default):
    try:
        val = json.loads(path.read_text())
        _cache[path] = val
        return val
    except (OSError, ValueError):
        return _cache.get(path, default)            # mid-write: keep the last good copy


def read_jsonl(path):
    try:
        text = path.read_text()
    except OSError:
        return []
    by_step = {}
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue                                 # half-written line
        if isinstance(r, dict) and isinstance(r.get("step"), (int, float)):
            by_step[int(r["step"])] = r
    return [by_step[s] for s in sorted(by_step)]


def argmap(cmd):
    out, i = {}, 0
    while i < len(cmd):
        if cmd[i].startswith("--"):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                out[cmd[i]] = cmd[i + 1]
                i += 2
                continue
            out[cmd[i]] = True
        i += 1
    return out


def num(rec, key):
    if rec is None:
        return None
    if key == "D":
        a, b = num(rec, "fit/decoder"), num(rec, "fit/reward")
        return a + b if a is not None and b is not None else None
    x = rec.get(key)
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


class Run:
    def __init__(self, name, job, state):
        self.name, self.job, self.state = name, job or {}, state or {}
        a = self.a = argmap(self.job.get("cmd", []))
        self.dir = ROOT / a.get("--logdir", "logdir/smt_sd3") / name
        self.tr = read_jsonl(self.dir / "training.jsonl")
        self.va = read_jsonl(self.dir / "validation.jsonl")
        self.va_at = {r["step"]: r for r in self.va}
        self.mem = "gauss" if a.get("--memory") == "gauss" else "det"
        self.rate = a.get("--rate", "none")
        self.mode = a.get("--lam-mode", "none")
        self.total = int(a.get("--steps", 20000))
        self.batch = int(a.get("--batch-size", 128))
        self.start = int(a.get("--stage-start", 6000))
        self.sstep = int(a.get("--stage-steps", 2000))
        self.nst = int(a.get("--n-stages", 12))
        self.lam0 = float(a.get("--lam0", 0))
        lv = a.get("--lam-values")
        self.lam_values = [float(v) for v in lv.split(",")] if isinstance(lv, str) else \
            [self.lam0 * 2.0 ** k for k in range(self.nst)]
        self.code = next((c for p, c in CODES if re.search(p, name)), "")
        self.anneal = self.mode == "stairs" and self.lam0 > 0 and self.code not in ("cooling",)
        init = str(a.get("--init-from", ""))
        self.offset = 20000 if "ra_b0_gmc_s0/step_20000" in init else 0     # B2-G continues B0-G at 20k
        self.group = (GROUPS[2] if self.code in ("hold", "cooling") else
                      GROUPS[4] if re.search(r"_s[12]$", name) else
                      GROUPS[3] if name.startswith("ra_b") else
                      GROUPS[1] if name.startswith("ra_r0cont") else
                      GROUPS[0] if name.startswith("ra_m1") else GROUPS[5])

    @property
    def step(self):
        return int(self.tr[-1]["step"]) if self.tr else 0

    @property
    def last(self):
        return self.va[-1] if self.va else None

    def stage_end(self, k):
        """Validation at the end of stairs stage k (k = -1: the warm phase)."""
        return self.va_at.get(self.start + self.sstep * (k + 1))


def collapsed(rec):
    s, g = num(rec, "fit/z_spread"), num(rec, "fit/memory_gain")
    return s is not None and g is not None and s < SPREAD_MIN and g < GAIN_MIN


# ----------------------------------------------------------------------------------------------- formatting

def sci(v, d=1):
    if v is None:
        return "–"
    if v == 0:
        return "0"
    m, e = f"{v:.{d}e}".split("e")
    return f"{m}e{int(e)}"


def fmt(v, kind):
    if v is None:
        return "–"
    if kind == "D":
        return f"{v:.5f}"
    if kind == "bce":
        return f"{v:.3f}"
    if kind == "gain":
        return sci(v, 2)
    if kind == "spread":
        return f"{v:.3f}" if v >= 0.01 else sci(v)
    if kind == "rate":
        return f"{v:,.0f}" if v >= 100 else f"{v:.2f}" if v >= 0.01 else sci(v)
    return str(v)


def dur(sec):
    m = int(round(sec / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def clock(ts, now):
    if not ts:
        return ""
    try:
        t = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return ts
    return time.strftime("%H:%M" if time.strftime("%F", time.localtime(t)) == time.strftime("%F", time.localtime(now))
                         else "%b %d %H:%M", time.localtime(t))


def describe(r, cal):
    a, est = r.a, {"det": f"kernel rate σ {r.a.get('--rate-sigma', '0.5')}", "mc": "MC rate", "kl": "KL rate"}.get(r.rate, "")
    mem = "Gaussian z" if r.mem == "gauss" else "det z"
    init = str(a.get("--init-from", ""))
    m = re.search(r"logdir/smt_sd3/([^/]+)/(\w+)\.pt", init)
    sd = re.search(r"_s(\d)/", init)
    start = ("from scratch" if not init else
             "from R0" + ("" if init.startswith(f"logdir/smt_sd3/{R0}/") else f" seed {sd.group(1) if sd else '?'}")
             if "sg04s_smt_reward_unif0p1" in init else
             "from B0-G at step 20k" if r.offset else f"from {m.group(1)} {m.group(2)}" if m else f"from {init}")
    unif = float(a.get("--coef-unif", 1e-3))
    parts = [mem]
    if r.code == "cooling":
        nz = [v for v in r.lam_values if v > 0]
        parts.append(f"{est}, λ halved every {r.sstep:,} steps {sci(nz[0])} → {sci(nz[-1])}, then λ = 0")
    elif r.mode == "stairs":
        parts.append(f"{est}, λ ×2 every {r.sstep:,} steps" + (" (top λ then held)" if r.start + r.sstep * r.nst < r.total
                                                                  else "") if r.lam0 > 0 else "λ = 0 control (same protocol)")
    elif r.mode == "fixed":
        lam = float(a.get("--lam", 0))
        base = dict(det=cal.get("lam0_det"), mc=cal.get("lam0_mc"), kl=cal.get("beta0_kl")).get(r.rate)
        k = f" (λ0·2^{round(math.log2(lam / base))})" if base and lam > 0 and r.code != "hold" else ""
        parts.append(f"{est}, fixed λ {sci(lam)}{k}" + (f", {r.total:,} steps" if r.code == "hold" else ""))
    elif "sg04s_smt_reward_unif0p1" in init and not a.get("--adapter"):
        parts.append("R0's objective continued (uniformity 0.1, no rate, decoder trainable)")
        unif = -1
    elif r.code == "R0 replicate":
        parts.append(f"R0's recipe (uniformity {unif:g}, no rate, {r.total:,} steps)")
        unif = -1
    else:
        parts.append("no rate")
    if unif == 0 and not r.name.startswith("ra_m1"):
        parts.append("no uniformity")
    parts.append(start)
    return (f"**{r.code}** · " if r.code else "") + ", ".join(parts)


# ----------------------------------------------------------------------------------------------- status

def log_age(r, now):
    ts = [p.stat().st_mtime for p in (r.dir / "training.jsonl", r.dir / "validation.jsonl", LOGS / f"{r.name}.log")
          if p.exists()]
    return now - max(ts) if ts else None


def log_tail(name, n=6000):
    p = LOGS / f"{name}.log"
    try:
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - n))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def status(r, now):
    s = r.state
    st = s.get("status")
    if st is None:
        miss = [n for n in r.job.get("needs", []) if not (ROOT / n).exists()]
        txt = "waiting for " + ", ".join(f"`{Path(n).parent.name}/{Path(n).name}`" for n in miss) if miss else "queued"
    elif st == "running":
        pid, age = s.get("pid"), log_age(r, now)
        if pid and not Path(f"/proc/{pid}").exists():
            txt = "running per queue, but its process is gone"
        elif age is not None and age > STALE_MIN * 60:
            txt = f"running, no log for {age / 60:.0f} min"
        else:
            txt = "running"
    elif st == "done":
        txt = f"done {clock(s.get('end'), now)}"
        if "collapsed (3 validations" in log_tail(r.name):
            txt += ", stopped on collapse"
    elif st in ("failed", "retry"):
        err = [ln for ln in log_tail(r.name).splitlines() if re.search(r"Error|Exception|Killed", ln)]
        txt = (f"failed (rc {s.get('rc')})" if st == "failed" else f"failed once (rc {s.get('rc')}), queued to resume") + \
            (f": {err[-1].strip()[:90]}" if err else "")
    elif st == "lost":
        txt = "lost (queue restarted), queued to resume"
    else:
        txt = st
    if collapsed(r.last):
        txt = "**collapsed** · " + txt
    return txt


def eta(r, now):
    if r.state.get("status") != "running" or not r.tr:
        return "–"
    aps = [x["anchors_per_s"] for x in r.tr[-10:] if x.get("step", 0) > 1 and (x.get("anchors_per_s") or 0) > 0]
    if not aps:
        return "–"
    sec = max(0, r.total - r.step) * r.batch / float(np.median(aps))
    return f"{dur(sec)} ({time.strftime('%H:%M', time.localtime(now + sec))})"


def stage_lam(r):
    if not r.tr:
        return "–", "–"
    t = r.tr[-1]
    lam = sci(t.get("lam"), 2) if t.get("lam") is not None else "–"
    if r.mode != "stairs":
        return "–", lam
    k = int(t.get("stage", -1))
    if r.code == "cooling":
        return str(k), lam
    held = r.step > r.start + r.sstep * r.nst
    return ("−1 (warm)" if k < 0 else f"{k} (held)" if held else str(k)), lam


def row(r, now, cal, note=""):
    v = r.last
    gpu = r.state.get("gpu")
    stg, lam = stage_lam(r)
    gain = fmt(num(v, "fit/memory_gain"), "gain")
    spread = num(v, "fit/z_spread")
    return [f"`{r.name}`", describe(r, cal), status(r, now), "–" if gpu is None else str(gpu),
            f"{r.step:,} / {r.total:,}" if r.tr else f"– / {r.total:,}", eta(r, now), stg, lam,
            f"{int(v['step']) + r.offset:,}" if v else "–", f"**{gain}**" if v else "–", fmt(num(v, "D"), "D"),
            fmt(num(v, "fit/reward_reveal_bce"), "bce"), fmt(spread, "spread") + note, fmt(num(v, "fit/rate"), "rate")]


HEAD = ["run", "what it is", "status", "GPU", "step / total", "ETA (finish)", "stage", "λ now", "val step",
        "memory gain", "D", "reveal BCE", "z spread", "rate (nats)"]


def md_table(rows):
    out = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in rw) + " |" for rw in rows]
    return "\n".join(out)


def queue_procs():
    pids = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if len(cmd) > 1 and b"python" in cmd[0] and cmd[1].endswith(b"rate_queue.py"):
                pids.append(int(p.name))
    return pids


def lam_star(r):
    """Protocol section 5, label-free: lambda of the last stage before the first stage over tolerance."""
    base = r.stage_end(-1)
    d0, b0 = num(base, "D"), num(base, "fit/reward_reveal_bce")
    if d0 is None or b0 is None:
        return None
    ends = [(k, r.stage_end(k)) for k in range(r.nst) if r.stage_end(k) is not None]
    first = next(((k, e) for k, e in ends if num(e, "D") > TOL_D * d0 or num(e, "fit/reward_reveal_bce") > TOL_REV * b0),
                 None)
    return dict(d0=d0, b0=b0, ends=ends, first=first)


def control_of(r, runs):
    m = re.match(r"ra_m1(?:fast)?_(det|gmc|gkl)_s(\d)$", r.name)
    if not m:
        return None
    return runs.get(f"ra_m1ctl_{'det' if m.group(1) == 'det' else 'gmc'}_s{m.group(2)}")


# ----------------------------------------------------------------------------------------------- figures

def save(fig, path):
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    tmp.replace(path)


def header(fig, H, title, sub, handles=None, ncol=3):
    fig.text(0.012, 1 - 0.12 / H, title, fontsize=11.5, va="top", weight="bold")
    fig.text(0.012, 1 - 0.42 / H, sub, fontsize=7.4, va="top", color=fs.MUTED, linespacing=1.45)
    if handles:
        nl = sub.count("\n") + 1
        fig.legend(handles=handles, loc="upper left", ncol=ncol, fontsize=8.2,
                   bbox_to_anchor=(0.006, 1 - (0.5 + 0.155 * nl) / H), handlelength=2.2, columnspacing=1.6)


def hin_for(sub, nleg, ncol=3):
    """Header height (inches): title + subtitle lines + legend rows."""
    return 0.6 + 0.155 * (sub.count("\n") + 1) + 0.24 * max(1, math.ceil(nleg / ncol)) + 0.3


def placeholder(path, title, msg):
    fig = plt.figure(figsize=(8, 2.2))
    fig.text(0.03, 0.8, title, fontsize=11.5, weight="bold", va="top")
    fig.text(0.03, 0.5, msg, fontsize=9, color=fs.MUTED, va="top")
    save(fig, path)


def grid(npanels, ncols, pw, ph, header_in):
    nrows = max(1, math.ceil(npanels / ncols))
    W, H = ncols * pw + 0.7, nrows * ph + header_in + 0.45
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(nrows, ncols, left=0.75 / W, right=1 - 0.2 / W, top=1 - header_in / H, bottom=0.5 / H,
                          hspace=0.42, wspace=0.26)
    return fig, gs, W, H


def shade(ax, r):
    for k in range(0, r.nst, 2):
        ax.axvspan(r.start + r.sstep * k, r.start + r.sstep * (k + 1), color=fs.FAINT, alpha=0.2, lw=0, zorder=0)


def xy(recs, key, offset=0, positive=False):
    pts = [(int(x["step"]) + offset, num(x, key)) for x in recs]
    pts = [(s, y) for s, y in pts if y is not None and (y > 0 or not positive)]
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if pts else (np.array([]), np.array([]))


COMMON_DEF = (
    "Each point is one validation on N = 2,048 anchors (episode, t) of monitor episodes 6700–7199 (training episodes), "
    "shuffled once and scored in 16 micro-batches of 128; values are means over the micro-batches.\n"
    "Memory gain = future-head latent MSE (per standardised SD3 latent number) with the neighbouring anchor's memory "
    "minus with its own: > 0 means the head uses the memory. D = that latent MSE + reward BCE (nats per future frame),\n"
    "each averaged over the anchor's valid future frames, then anchors. Reveal BCE = reward BCE on reveal frames only "
    "(the frame after a lift starts, cup still down: only memory can answer). z spread = variance of the memory\n"
    "across a micro-batch, per dimension, averaged over the 512 dimensions (a small spread is not a collapse while the "
    "memory gain stays > 0).")


def fig_heating(runs, mem, path):
    an = runs.get("ra_m1_det_s0" if mem == "det" else "ra_m1_gmc_s0")
    ctl = runs.get("ra_m1ctl_det_s0" if mem == "det" else "ra_m1ctl_gmc_s0")
    ref = runs.get("ra_r0cont_s0")
    lines = [(x, c, lab, lw) for x, c, lab, lw in
             [(an, COL["method"], f"{an.name if an else ''}: anneal ({'M1' if mem == 'det' else 'M1-G'})", 2.0),
              (ctl, COL["control"], f"{ctl.name if ctl else ''}: λ = 0 control, same protocol", 1.5),
              (ref, COL["ref"], "ra_r0cont_s0: R0's own objective, +30k steps (reference)", 1.3)]
             if x is not None and x.va]
    title = (f"{'Deterministic' if mem == 'det' else 'Gaussian'} memory: raising the rate weight λ from R0, against "
             f"the λ = 0 control ({time.strftime('%Y-%m-%d %H:%M')})")
    if an is None or not lines:
        return placeholder(path, title, "No validation yet for the anneal run.")
    panels = [("lam", "rate weight λ (log)", True), ("fit/memory_gain", "memory gain (latent MSE)", False),
              ("D", "D (latent MSE + reward BCE)", False), ("fit/reward_reveal_bce", "reveal BCE (nats)", False),
              ("fit/z_spread", "z spread (log)", True), ("fit/rate", "rate, the run's own estimator (nats, log)", True)]
    if mem == "gauss":
        panels += [("fit/active_dims", "active dimensions (of 512)", False), ("fit/sigma_med", "median σ", False)]
    data = []
    for key, lab, log in panels:
        ser = []
        for x, c, _, lw in lines:
            if key == "lam":
                if x is an:
                    ser.append((x, c, lw, xy(x.tr, "lam", positive=True)))
            elif key == "fit/rate" and x.mem != mem:
                continue                     # the reference's kernel rate is not the Gaussian runs' estimator
            else:
                ser.append((x, c, lw, xy(x.va, key, positive=log)))
        ser = [s for s in ser if len(s[3][0])]
        if ser:
            data.append((key, lab, log, ser))
    spec = ("Rate = kernel estimate Î of I(h; z) at resolution σ = 0.5 on unit-normalised z, leave-one-out over the "
            "128 codes of a micro-batch (nats)." if mem == "det" else
            "z ~ N(μ, diag σ²), the decoder reads one sample; z spread uses μ. Rate = leave-one-out Monte Carlo estimate "
            "of I(h; z) (nats). Active dimension: ½ ln(1 + Var(μ_d) / mean σ_d²) > 0.01 nats. Median σ over anchors × dims.")
    sub = (COMMON_DEF + "\n" + spec + "\nSteps count from R0 (which had 20,000). Steps 0–5,000: uniformity 0.1 → 0 and "
           "the decoder is frozen from 5,000; λ = 0 until 6,000, then stage k holds λ = λ0·2^k for 1,500 steps "
           "(shaded: even stages).")
    fig, gs, W, H = grid(len(data), 2, 5.4, 2.05, hin_for(sub, len(lines)))
    for i, (key, lab, log, ser) in enumerate(data):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        shade(ax, an)
        for x, c, lw, (sx, sy) in ser:
            if key == "lam":
                ax.plot(sx, sy, color=c, lw=lw, drawstyle="steps-post")
            else:
                ax.plot(sx, sy, color=c, lw=lw, marker="o", ms=2.6, zorder=3 if x is an else 2)
        if log:
            ax.set_yscale("log")
        if key == "lam":
            ax.text(0.01, 0.95, "λ = 0 before step 6,000, and throughout the control and the reference",
                    transform=ax.transAxes, fontsize=7, color=fs.MUTED, va="top")
        ax.set_xlim(0, an.total)
        ax.set_title(lab, fontsize=9, loc="left")
        ax.tick_params(labelsize=7.5)
        if i >= len(data) - 2:
            ax.set_xlabel("optimiser steps since R0", fontsize=8)
    header(fig, H, title, sub, [Line2D([], [], color=c, lw=lw, marker="o" if lw < 2 else None, ms=3, label=lab)
                                for _, c, lab, lw in lines], ncol=3)
    save(fig, path)


def fig_phase(runs, path):
    fams = [("det", "deterministic z, kernel rate (σ = 0.5)", ["ra_m1_det_s0", "ra_m1_det_s1", "ra_m1_det_s2",
                                                                    "ra_m1fast_det_s0"]),
            ("mc", "Gaussian z, Monte Carlo rate", ["ra_m1_gmc_s0", "ra_m1_gmc_s1", "ra_m1_gmc_s2"]),
            ("kl", "Gaussian z, KL rate (upper bound)", ["ra_m1_gkl_s0", "ra_b2_gkl_s0"])]
    style = {"ra_m1fast_det_s0": (COL["fast"], 1.6, 1, "M1-fast (375-step stages)"),
             "ra_m1_gkl_s0": (COL["gkl"], 1.8, 1, "M1-G-KL (from R0)"),
             "ra_b2_gkl_s0": (COL["b2"], 1.6, 1, "B2-G (from B0-G at 20k, never uniformity)")}
    cols = []
    for fam, ftitle, names in fams:
        rs = [runs[n] for n in names if n in runs and runs[n].stage_end(-1) is not None and runs[n].stage_end(0) is not None]
        if rs:
            cols.append((fam, ftitle, rs))
    title = f"Stage-end values of the anneals against the rate weight λ ({time.strftime('%Y-%m-%d %H:%M')})"
    if not cols:
        return placeholder(path, title, "No anneal has finished a stage yet (stage −1 ends at step 6,000, stage 0 at 7,500).")
    rows = [("D", "D / D at stage −1", TOL_D), ("fit/reward_reveal_bce", "reveal BCE / its stage −1 value", TOL_REV),
            ("fit/memory_gain", "memory gain / its stage −1 value", None), ("rate", "rate at stage end (nats, log)", None),
            ("C", "C_k = (D_k − D_k−1) / ln 2", None)]
    sub = ("Each point: the validation at the end of one stage of the λ stairs (N = 2,048 monitor anchors, as in the "
           "heating figures), plotted at that stage's λ. Ratios are to the same run's value at the end of stage −1\n"
           "(step 6,000, λ = 0). Rate: each column's own estimator (not comparable across columns). C_k: change in D per "
           "e-fold of λ between consecutive stage ends, k ≥ 1 (λ doubles each stage).\nDark blue: the λ = 0 control at the "
           "same steps as the seed's anneal, plotted at the λ the anneal had then. Light red: over the pre-registered "
           "tolerance (D +5 %, reveal BCE +10 %; protocol §5).\nOrange: M1 / M1-G, thick = seed 0, thin = seeds 1, 2.")
    hin = hin_for(sub, 5)
    W, H = len(cols) * 4.3 + 0.7, len(rows) * 1.95 + hin + 0.45
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(len(rows), len(cols), left=0.75 / W, right=1 - 0.2 / W, top=1 - hin / H, bottom=0.5 / H,
                          hspace=0.42, wspace=0.3)
    handles = {}
    for j, (fam, ftitle, rs) in enumerate(cols):
        for i, (key, lab, tol) in enumerate(rows):
            ax = fig.add_subplot(gs[i, j])
            ys_all = []
            for r in rs:
                c, lw, al, lab_r = style.get(r.name, (COL["method"], 2.0 if r.name.endswith("_s0") else 1.0,
                                                      1 if r.name.endswith("_s0") else 0.55,
                                                      "M1 / M1-G (seed 0 thick)"))
                pairs = [(r, c, lw, al, lab_r)]
                ctl = control_of(r, runs) if r.name.startswith("ra_m1_") else None
                if ctl is not None and key != "C":
                    pairs.append((ctl, COL["control"], lw * 0.75, al, "λ = 0 control at the same steps"))
                for src, c2, lw2, al2, lab2 in pairs:
                    base = src.stage_end(-1) if src is r else src.va_at.get(r.start)
                    xs, ys = [], []
                    prev = num(base, "D")
                    for k in range(r.nst):
                        e = r.stage_end(k)
                        if e is None:
                            continue
                        lam = num(e, "fit/lam")
                        rec = e if src is r else src.va_at.get(int(e["step"]))
                        if rec is None or not lam:
                            continue
                        if key == "C":
                            d = num(rec, "D")
                            if k >= 1 and prev is not None and d is not None and r.stage_end(k - 1) is not None:
                                xs.append(lam)
                                ys.append((d - prev) / math.log(2))
                            prev = d
                        elif key == "rate":
                            y = num(rec, "fit/rate")
                            if y and y > 0:
                                xs.append(lam)
                                ys.append(y)
                        else:
                            y, y0 = num(rec, key), num(base, key)
                            if y is not None and y0:
                                xs.append(lam)
                                ys.append(y / y0)
                    if xs:
                        ax.plot(xs, ys, color=c2, lw=lw2, alpha=al2, marker="o", ms=2.6)
                        ys_all += ys
                        handles.setdefault(lab2, Line2D([], [], color=c2, lw=2 if c2 == COL["method"] else lw2,
                                                        marker="o", ms=3, label=lab2))
            if not ys_all:
                ax.set_visible(False)
                continue
            ax.set_xscale("log")
            if key == "rate":
                ax.set_yscale("log")
            if tol is not None:
                lo, hi = min(min(ys_all), 0.98), max(max(ys_all), tol + 0.02)
                pad = 0.04 * (hi - lo)
                ax.set_ylim(lo - pad, hi + pad)
                ax.axhspan(tol, hi + pad, color=fs.RIVAL, alpha=0.07, lw=0, zorder=0)
            ax.set_title((ftitle + "\n" if i == 0 else "") + lab, fontsize=8.6, loc="left")
            ax.tick_params(labelsize=7.5)
            if i == len(rows) - 1 or key == "rate":
                ax.set_xlabel("rate weight λ (log)", fontsize=8)
    header(fig, H, title, sub, list(handles.values()), ncol=3)
    save(fig, path)


def fig_baselines(runs, path):
    fams = [("det", "deterministic z, kernel rate"), ("mc", "Gaussian z, Monte Carlo rate"),
            ("kl", "Gaussian z, KL rate")]
    lev = {"b0": ("B0 / B0-G: no rate", COL["b0"]), "k00": ("B1: fixed λ = λ0", COL["k00"]),
           "k07": ("B1: fixed λ = λ0·2^7", COL["k07"]), "k15": ("B1: fixed λ = λ0·2^15", COL["k15"]),
           "b2": ("B2-G: KL annealing from B0-G at 20k", COL["b2"])}

    def members(fam):
        g = "det" if fam == "det" else "gmc"
        out = [("b0", runs.get(f"ra_b0_{g}_s0"))]
        out += [(k, runs.get(f"ra_b1_{'det' if fam == 'det' else 'g' + fam}_{k}_s0")) for k in ("k00", "k07", "k15")]
        if fam == "kl":
            out.append(("b2", runs.get("ra_b2_gkl_s0")))
        return [(k, r) for k, r in out if r is not None and r.va]

    cols = [(f, t, members(f)) for f, t in fams if members(f)]
    title = f"From-scratch baselines: does the memory survive? ({time.strftime('%Y-%m-%d %H:%M')})"
    if not cols:
        return placeholder(path, title, "No from-scratch run has a validation yet.")
    rows = [("fit/memory_gain", "memory gain (latent MSE)", False), ("fit/z_spread", "z spread (log)", True),
            ("D", "D (latent MSE + reward BCE)", False), ("fit/reward_reveal_bce", "reveal BCE (nats)", False)]
    sub = ("Validation every 2,000 steps on N = 2,048 monitor anchors (episodes 6700–7199, 16 shuffled micro-batches of "
           "128); no uniformity in any of these runs. λ0 = the stage-0 weight of each estimator (4.4e-5 kernel,\n"
           "1.6e-7 MC, 4.1e-7 KL; rate term = 1 % of R0's D). B0-G (no rate) appears in both Gaussian columns. B2-G "
           "continues B0-G from its step 20,000 and is drawn at 20,000 + its own step.\n"
           "Memory gain, D, reveal BCE and z spread as defined in the heating figures. Collapse = z spread < 1e-4 and "
           "memory gain < 1e-5.")
    hin = hin_for(sub, 5)
    W, H = len(cols) * 4.3 + 0.7, len(rows) * 1.95 + hin + 0.45
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(len(rows), len(cols), left=0.75 / W, right=1 - 0.2 / W, top=1 - hin / H, bottom=0.5 / H,
                          hspace=0.42, wspace=0.3)
    used = {}
    for j, (fam, ftitle, mem) in enumerate(cols):
        for i, (key, lab, log) in enumerate(rows):
            ax = fig.add_subplot(gs[i, j])
            n = 0
            for k, r in mem:
                sx, sy = xy(r.va, key, r.offset, positive=log)
                if len(sx):
                    ax.plot(sx, sy, color=lev[k][1], lw=1.6 if k != "b0" else 1.3, marker="o", ms=2.4)
                    used[k] = lev[k]
                    n += 1
            if not n:
                ax.set_visible(False)
                continue
            if log:
                ax.set_yscale("log")
            ax.set_xlim(0, 50000)
            ax.set_title((ftitle + "\n" if i == 0 else "") + lab, fontsize=8.6, loc="left")
            ax.tick_params(labelsize=7.5)
            if i == len(rows) - 1:
                ax.set_xlabel("optimiser steps from scratch", fontsize=8)
    header(fig, H, title, sub, [Line2D([], [], color=c, lw=1.6, marker="o", ms=3, label=lab)
                                for k, (lab, c) in lev.items() if k in used], ncol=3)
    save(fig, path)


# ----------------------------------------------------------------------------------------------- one pass

def one_pass():
    t0, now = time.time(), time.time()
    jobs = read_json(LOGS / "jobs.json", [])
    state = read_json(LOGS / "queue_state.json", {})
    cal = read_json(ROOT / "logdir/smt_sd3/rate_calib.json", {})
    runs = {j["name"]: Run(j["name"], j, state.get(j["name"])) for j in jobs if "name" in j}
    for name in state:                                    # launched but since removed from the job list
        if name not in runs:
            runs[name] = Run(name, None, state[name])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fs.apply()
    figs = []
    for fn, fname, args in [(fig_heating, "heating_det.png", ("det",)), (fig_heating, "heating_gauss.png", ("gauss",)),
                            (fig_phase, "phase_vs_lambda.png", ()), (fig_baselines, "baselines.png", ())]:
        try:
            fn(runs, *args, FIG_DIR / fname) if args else fn(runs, FIG_DIR / fname)
            figs.append(fname)
        except Exception:                                 # one bad figure must not stop the page
            traceback.print_exc()

    # ---- page
    groups = {g: [] for g in GROUPS}
    r0src = next((runs[n] for n in ("ra_m1_det_s0", "ra_m1ctl_det_s0", "ra_m1fast_det_s0") if n in runs
                  and 0 in runs[n].va_at), None)
    if r0src is not None:
        v = r0src.va_at[0]
        rd = ROOT / "logdir/smt_sd3" / R0 / "final.pt"
        done = time.strftime("%b %d", time.localtime(rd.stat().st_mtime)) if rd.exists() else ""
        groups[GROUPS[1]].append([f"`{R0}` (R0)", "**R0** · det z, uniformity 0.1, no rate, from scratch; the start "
                                  "of every continuation", f"done {done}", "–", "20,000 / 20,000", "–", "–", "0",
                                  f"20,000 (= step 0 of `{r0src.name}`)", f"**{fmt(num(v, 'fit/memory_gain'), 'gain')}**",
                                  fmt(num(v, "D"), "D"), fmt(num(v, "fit/reward_reveal_bce"), "bce"),
                                  fmt(num(v, "fit/z_spread"), "spread"), fmt(num(v, "fit/rate"), "rate")])
    for r in runs.values():
        note = " †" if r.code == "R0 replicate" else ""
        groups[r.group].append(row(r, now, cal, note))

    st = [r.state.get("status", "queued") for r in runs.values()]
    cnt = {k: st.count(k) for k in ("running", "done", "failed", "retry", "lost", "queued")}
    qp = queue_procs()
    per_gpu = {}
    for r in runs.values():
        if r.state.get("status") == "running":
            per_gpu.setdefault(r.state.get("gpu"), []).append(f"`{r.name}`")
    L = ["# Rate annealing: live status", "",
         f"*Auto-generated by `scripts/rate_status.py` at {time.strftime('%Y-%m-%d %H:%M:%S %Z')}. Do not edit: every "
         "pass overwrites it (every 600 s while the `--loop` process runs).* Protocol: "
         "[RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md). Every column is defined at the bottom.", "",
         f"**Queue:** `scripts/rate_queue.py` {'running (pid ' + ', '.join(map(str, qp)) + ')' if qp else '**NOT running**'}"
         f" · {cnt['running']} running · {cnt['done']} done · {cnt['queued']} queued"
         + "".join(f" · {cnt[k]} {k}" for k in ("failed", "retry", "lost") if cnt[k]) + ".  "
         + "  ".join(f"GPU {g} ({GPU_NAMES.get(g, '?')}): {', '.join(n)}." for g, n in sorted(per_gpu.items(), key=lambda x: str(x[0]))),
         "",
         "**Read memory gain first.** z spread alone is misleading: the deterministic anneals shrink z to a spread of "
         "~1e-4 while the future head uses it as much as R0 does. A run is marked **collapsed** only when z spread "
         "< 1e-4 *and* memory gain < 1e-5 (the trainer's own stop rule).", ""]
    for g in GROUPS:
        if groups[g]:
            L += [f"## {g}", "", md_table(groups[g]), ""]
            if g == GROUPS[4] and any(r.code == "R0 replicate" for r in runs.values()):
                L += ["† R0's recipe validates every 1,000 steps on *unshuffled* anchors (each micro-batch holds few "
                      "episodes), so its memory gain and z spread are not comparable with the other rows.", ""]

    # ---- lambda* rule
    rule = []
    for r in runs.values():
        if not r.anneal or r.group not in (GROUPS[0], GROUPS[3], GROUPS[4]):
            continue
        ls = lam_star(r)
        if ls is None or not ls["ends"]:
            continue
        k_last, e_last = ls["ends"][-1]
        ctl = control_of(r, runs) if r.name.startswith("ra_m1") else None
        cline = "–"
        if ctl is not None and ctl.va_at.get(r.start):
            c0 = ctl.va_at[r.start]
            cr = [x for x in ctl.va if x["step"] <= e_last["step"]][-1]
            cline = (f"{num(cr, 'D') / num(c0, 'D'):.3f} / {num(cr, 'fit/reward_reveal_bce') / num(c0, 'fit/reward_reveal_bce'):.3f}"
                     + (f" (step {cr['step']:,})" if cr["step"] != e_last["step"] else ""))
        if ls["first"] is None:
            star = f"not reached (no stage over tolerance up to k = {k_last})"
        else:
            kf, ef = ls["first"]
            why = " and ".join(w for w, ok in [(f"D ×{num(ef, 'D') / ls['d0']:.3f}", num(ef, "D") > TOL_D * ls["d0"]),
                                               (f"reveal BCE ×{num(ef, 'fit/reward_reveal_bce') / ls['b0']:.3f}",
                                                num(ef, "fit/reward_reveal_bce") > TOL_REV * ls["b0"])] if ok)
            star = (f"**{sci(num(r.stage_end(kf - 1), 'fit/lam'), 2)}** (stage {kf - 1}; stage {kf} broke it: {why})"
                    if kf > 0 else f"**0** (stage 0 already over: {why})")
        g0 = num(r.stage_end(-1), "fit/memory_gain")
        rule.append(f"| `{r.name}` | {ls['d0']:.5f} | {ls['b0']:.3f} | {k_last} ({sci(num(e_last, 'fit/lam'), 2)}) | "
                    f"{num(e_last, 'D') / ls['d0']:.3f} | {num(e_last, 'fit/reward_reveal_bce') / ls['b0']:.3f} | "
                    f"{num(e_last, 'fit/memory_gain') / g0:.2f} | {cline} | {star} |" if g0 else "")
    if rule:
        L += ["## Operating point λ* so far (protocol §5, label-free)", "",
              "λ* = the λ of the last stage before the first stage whose end-of-stage validation has D > 1.05 × its "
              "stage −1 value or reveal BCE > 1.10 × its stage −1 value. Ratios below are at the latest stage end.", "",
              "| anneal | D (stage −1) | reveal BCE (stage −1) | latest stage end k (λ) | D ratio | reveal BCE ratio | "
              "memory gain ratio | control D / reveal BCE ratio, same step | λ* |", "|---|---|---|---|---|---|---|---|---|"]
        L += [x for x in rule if x] + [""]

    L += ["## Figures", ""]
    cap = {"heating_det.png": "Deterministic memory: M1 vs its λ = 0 control and R0-cont, against step.",
           "heating_gauss.png": "Gaussian memory: M1-G vs its λ = 0 control and R0-cont, against step.",
           "phase_vs_lambda.png": "Stage-end values of every anneal against λ (ratios to stage −1, rate, heat capacity).",
           "baselines.png": "From-scratch runs (B0, B1, B2-G) against step."}
    for f in figs:
        L += [f"**[{f}]({FIG_REL}/{f})**: {cap[f]}", "", f"![{f}]({FIG_REL}/{f})", ""]

    tail = (LOGS / "queue.log").read_text(errors="replace").splitlines()[-8:] if (LOGS / "queue.log").exists() else []
    if tail:
        L += ["## Last queue events (`logs/rate/queue.log`)", "", "```"] + tail + ["```", ""]

    L += ["## Definitions", "",
          "Every validation value is computed on the same N = 2,048 anchors (episode, t), evenly spread over monitor "
          "episodes 6700–7199 (training episodes), shuffled once (seed 0) and scored in 16 micro-batches of 128 "
          "(the training batch size); each column is the mean over the 16 micro-batches. Values come from the run's "
          "latest validation (column *val step*), not from the current step.", "",
          "| column | definition |", "|---|---|",
          "| run | directory `logdir/smt_sd3/<run>/`; job command in `logs/rate/jobs.json` |",
          "| what it is | protocol name, then from the job's flags: memory (det z = deterministic 512-d memory; Gaussian z "
          "= z ~ N(μ, diag σ²), the decoder reads one sample), the rate estimator, the λ schedule and the start point. "
          "*Kernel rate σ 0.5*: Î_σ, a leave-one-out kernel estimate of I(h; z) at resolution σ on unit-normalised z. "
          "*MC rate*: leave-one-out Monte Carlo estimate of I(h; z) for the Gaussian memory. *KL rate*: mean "
          "KL(q(z∣h) ‖ N(0, I)), the VIB upper bound. *λ ×2 every 1,500 steps*: λ = 0 to step 6,000 (uniformity "
          "0.1 → 0 over 0–5,000, decoder frozen from 5,000), then stage k = 0…15 at λ0·2^k. R0 = "
          f"`{R0}` (20k steps). |",
          "| status | from `logs/rate/queue_state.json`; *queued* = not launched yet; *waiting for* = a checkpoint it "
          "starts from does not exist yet; a running job is flagged if its logs are older than 15 min or its process "
          "is gone. **collapsed** = latest z spread < 1e-4 and memory gain < 1e-5 |",
          "| GPU | nvidia-smi index in PCI order: 0 = RTX 4090, 1 = RTX 3060 Ti |",
          "| step / total | last optimiser step in `training.jsonl` (written every 50 steps) / the run's `--steps`. "
          "Continuations count from their start checkpoint (R0 had 20,000); from-scratch runs may stop early on collapse |",
          "| ETA (finish) | remaining steps × 128 / median anchors per second of the last 10 training-log records (the "
          "last 500 steps); validation pauses are excluded (they add ~2 %), the clock time is the expected finish |",
          "| stage | stage k of the λ stairs at the current step (−1 = steps 0–6,000; *held* = past the last stage, top λ "
          "kept); – for runs without stairs |",
          "| λ now | the rate weight on the training loss at the current step |",
          "| val step | step of the latest validation (for B2-G: 20,000 + its own step, i.e. counted from scratch) |",
          "| memory gain | future-head latent MSE (per standardised SD3 latent number, mean over the anchor's valid "
          "future frames, then anchors) when each anchor's memory is replaced by its neighbour's in the micro-batch, "
          "minus the same with its own memory. > 0: the head uses the memory. R0: 2.6e-3 |",
          "| D | distortion = that latent MSE with its own memory + reward BCE (nats per future frame, same averaging) |",
          "| reveal BCE | reward BCE (nats) on reveal frames only: the frame right after a lift action starts, cup still "
          "down, so only memory can answer (~200 reveal frames per micro-batch; found from actions alone) |",
          "| z spread | variance of the memory (z for det, μ for Gaussian) across the 128 anchors of a micro-batch, per "
          "dimension, averaged over the 512 dimensions. R0 ≈ 1 (RMS-normalised z). Small is not collapse while "
          "memory gain > 0 |",
          "| rate (nats) | the run's own rate estimator (above) on each micro-batch of 128; kernel, MC and KL values are "
          "on different scales and are not comparable with each other |", ""]
    tmp = OUT_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(OUT_MD)
    print(f"[{time.strftime('%F %T')}] pass ok in {time.time() - t0:.1f} s: {len(runs)} runs, figures {figs}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loop", type=float, default=0, help="regenerate every SECONDS (default: one pass)")
    args = p.parse_args()
    while True:
        t0 = time.time()
        try:
            one_pass()
        except Exception:
            traceback.print_exc()
            if not args.loop:
                return 1
        if not args.loop:
            return 0
        time.sleep(max(1.0, args.loop - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
