"""Event-firing student distilled from Qwen's causal G1 logs (docs/EVENT_MEMORY.md, P_txt). Test run, 2026-11-12.

The student sees, at frame t (20 Hz), the 8 SD3 latents of frames t-7..t (16x8x8 each) and the 8 actions t-7..t,
standardised with training-frame statistics, flattened to 8 x 1024 + 8 x 5 = 8,232 numbers, into an MLP with 3 hidden
layers of 512 (GELU). Output: one softmax over null + every (event type, argument values) combination of the frozen
schema (16 for the red schema). Loss: soft-target cross-entropy weighted 1.0 per event class and 0.02 for null.

Targets come ONLY from Qwen's log (type, arguments, available_at); no privileged data enters training or the target
design. For a Qwen event at tau = available_at * 20 (frames):
    cos  raised cosine  y_c(t) += 0.5 (1 + cos(pi (t - tau) / 10))  for |t - tau| <= 10 frames (W = 0.5 s)
    box  binary         y_c(t)  = 1                                  for |t - round(tau)| <= 1  (3 frames)
Overlaps: each class is capped at 1; if the event classes of a frame sum above 1 they are scaled to sum to 1; null
gets 1 - sum. (A frame shared by two events thus has a split target; at inference one argmax shows only one of them.)

Inference: class c fires at frame t when it is the argmax (beats null and every other class). Memory write rule
(UniMem): a fired class is written only if it differs from the last WRITTEN event; null frames write nothing and do
not reset that rule. grab,grab,grab -> grab; grab,null,grab -> grab; grab,place,grab -> grab,place,grab.

    pixi run python scripts/event_memory_student.py train --target cos --tag cos      # trains, then infers
    pixi run python scripts/event_memory_student.py compare --tag cos                # vs Qwen + vs truth
Outputs: <G1 dir>/student/<tag>/{model.pt, train.json, train/ep*.json, eval/ep*.json, probs/ep*.npz, compare.json}
Train episodes = the Qwen-annotated episodes in --train-range (default 0-499; the first test run, before that range
was annotated, used the 50 G1 episodes); eval = the 50 held-out episodes 4500-4999
(episodes.json "eval"; Qwen's log of them in annotate_eval/).
"""
import argparse
import itertools
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_memory_g1 as g  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = {"v3red": "data/cache/drawercube_v3red_train_sd3_64px.zarr", "v3": "data/cache/drawercube_v3_train_sd3_64px.zarr",
         "sg04s": "data/cache/shellgame_train04s_sd3_64px.zarr",
         "sg04s20": "data/cache/shellgame_train04s_sd3_64px.zarr",
         "ogv4": "data/cache/ogbar_v4_train_sd3_64px.zarr"}
TRUTH_SCORER = {"v3red", "v3"}            # datasets with the privileged drawercube event scorer (g.cmd_score)
CTX, HZ = 8, 20.0
W_COS, BOX_HALF = 10, 1                  # raised-cosine half-width (frames, 0.5 s); box half-width (3 frames)
NULL_WEIGHT = 0.02


# ----------------------------------------------------------------------------------------------------- classes
def classes(schema):
    """null + every (type, argument values) combination, arguments in schema order."""
    out = [("null", ())]
    for et in schema["event_types"]:
        names = [a["name"] for a in et["arguments"]]
        for vals in itertools.product(*[a["values"] for a in et["arguments"]]):
            out.append((et["name"], tuple(zip(names, vals))))
    return out


def class_name(c):
    t, args = c
    return t if t == "null" else f"{t}(" + ", ".join(f"{k}={v}" for k, v in args) + ")"


def class_of(ev, schema, index):
    """Qwen log event -> class index, or None if its arguments do not pin one combination (missing field with more
    than one possible value, or a value outside this type's list)."""
    et = next(e for e in schema["event_types"] if e["name"] == ev["type"])
    args = ev.get("arguments") or {}
    key = []
    for a in et["arguments"]:
        v = args.get(a["name"])
        if v is None and len(a["values"]) == 1:
            v = a["values"][0]
        if str(v) not in a["values"]:
            return None
        key.append((a["name"], str(v)))
    return index[(ev["type"], tuple(key))]


def dedup(seq):
    """UniMem write rule on a time-ordered list of (time, class): keep a class only if it differs from the last kept."""
    out, last = [], None
    for t, c in seq:
        if c != last:
            out.append((t, c))
            last = c
    return out


def write_events(am, k=1, gap=0, unimem=True):
    """Causal write rule on a per-frame argmax sequence (0 = null) -> [(frame, class)].
    k   minimum run: a class is written only when it has won k frames in a row (written at that k-th frame);
    gap merge: a class is not written again if it last won (with a run >= k) less than `gap` frames before this run
        began (removes A in A, B, A flicker);
    and the UniMem rule: never the same class as the last written event (null does not reset it); unimem=False drops
        it (shell game, user 2026-11-13: the same pair can be swapped twice in a row), so a class can be written again
        after a run of another class or of null.
    k=1, gap=0 is exactly dedup() of every non-null frame (the user's original rule)."""
    out, last, run_c, run_n, last_win = [], None, None, 0, {}
    for t, c in enumerate(am):
        c = int(c)
        run_n = run_n + 1 if c == run_c else 1
        run_c = c
        if c == 0:
            continue
        if run_n == k:
            prev = last_win.get(c)
            if (c != last or not unimem) and not (prev is not None and t - k + 1 - prev < gap):
                out.append((t, c))
                last = c
        if run_n >= k:
            last_win[c] = t
    return out


# -------------------------------------------------------------------------------------------------------- data
def load_episodes(eps, dataset, cache=None):
    z = zarr.open(str(ROOT / (cache or CACHE[dataset])), mode="r")
    ends = z["episode_ends"][:]
    lat, act = [], []
    for e in eps:
        a, b = (ends[e - 1] if e else 0), ends[e]
        lat.append(z["latents"][a:b].reshape(b - a, -1).astype(np.float32))
        act.append(z["action"][a:b].astype(np.float32))
    return lat, act


def targets(log, T, n_cls, kind, schema, index):
    Y = np.zeros((T, n_cls), np.float32)
    t_idx = np.arange(T)
    dropped = 0
    for ev in log:
        c = class_of(ev, schema, index)
        if c is None:
            dropped += 1
            continue
        tau = ev["available_at"] * HZ
        if kind == "cos":
            d = t_idx - tau
            Y[:, c] += np.where(np.abs(d) <= W_COS, 0.5 * (1 + np.cos(np.pi * d / W_COS)), 0.0)
        else:
            Y[np.abs(t_idx - round(tau)) <= BOX_HALF, c] = 1.0
    Y = np.minimum(Y, 1.0)
    s = Y.sum(1, keepdims=True)
    Y = np.where(s > 1, Y / np.maximum(s, 1e-9), Y)
    Y[:, 0] = 1.0 - Y.sum(1)
    return Y, dropped


class Windows:
    """All episodes on one device, each prefixed by 7 pad frames (latents: copy of frame 0; actions: 0 after
    standardisation), so the window of frame t of episode i is rows off_i + t .. off_i + t + 7."""
    def __init__(self, lat, act, stats, device):
        lm, ls, am, as_ = stats
        L, A, self.off, self.T = [], [], [], []
        o = 0
        for l, a in zip(lat, act):
            l = (l - lm) / ls
            a = (a - am) / as_
            L.append(np.concatenate([np.repeat(l[:1], CTX - 1, 0), l]))
            A.append(np.concatenate([np.zeros((CTX - 1, a.shape[1]), np.float32), a]))
            self.off.append(o)
            self.T.append(len(l))
            o += len(l) + CTX - 1
        self.L = torch.tensor(np.concatenate(L), dtype=torch.float16, device=device)
        self.A = torch.tensor(np.concatenate(A), device=device)
        self.ar = torch.arange(CTX, device=device)

    def rows(self, ep_i, t):              # global row of the window start
        return torch.as_tensor(np.asarray(self.off)[ep_i] + t, device=self.L.device)

    def x(self, start):
        idx = start[:, None] + self.ar[None]
        return torch.cat([self.L[idx].float().flatten(1), self.A[idx].flatten(1)], 1)


def mlp(d_in, n_out, width=512, depth=3):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.GELU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


# ---------------------------------------------------------------------------------------------------- commands
def infer(model, W, eps, cls, out_dir, probs_dir, batch=4096):
    out_dir.mkdir(parents=True, exist_ok=True)
    probs_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i, e in enumerate(eps):
            T = W.T[i]
            P = []
            for s in range(0, T, batch):
                t = np.arange(s, min(T, s + batch))
                P.append(torch.softmax(model(W.x(W.rows(np.full(len(t), i), t))), 1).cpu())
            P = torch.cat(P).numpy()
            am = P.argmax(1)
            fired = [(t / HZ, int(c)) for t, c in enumerate(am) if c != 0]
            log = [dict(type=cls[c][0], arguments=dict(cls[c][1]), available_at=t) for t, c in dedup(fired)]
            (out_dir / f"ep{e:05d}.json").write_text(json.dumps(dict(
                episode=e, duration=T / HZ, annotator="student", calls=[], log=log,
                n_frames_fired=int((am != 0).sum())), indent=1))
            np.savez_compressed(probs_dir / f"ep{e:05d}.npz", probs=P.astype(np.float16))


def cmd_train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    schema = json.loads((g.OUT / "schema.json").read_text())
    cls = classes(schema)
    index = {c: i for i, c in enumerate(cls)}
    eps_all = json.loads((g.OUT / "episodes.json").read_text())
    lo, hi = map(int, a.train_range.split("-"))
    tr_eps = sorted(e for e in (int(f.stem[2:]) for f in (g.OUT / "annotate").glob("ep*.json")) if lo <= e <= hi)
    ev_eps = eps_all.get("eval", [])                  # shell game: no in-store held-out (eval store is separate)
    va_eps = sorted(e for e in (int(f.stem[2:]) for f in (g.OUT / "annotate").glob("ep*.json"))
                    if e not in set(tr_eps) and e < g.N_TRAIN)        # Qwen-labelled, not trained on: model selection
    assert not set(tr_eps) & set(ev_eps) and max(tr_eps) < g.N_TRAIN and (not ev_eps or g.N_TRAIN <= min(ev_eps))
    d = g.OUT / "student" / a.tag
    d.mkdir(parents=True, exist_ok=True)

    lat, act = load_episodes(tr_eps, a.dataset)
    Ys, n_drop, n_ev = [], 0, 0
    for e, l in zip(tr_eps, lat):
        r = json.loads((g.OUT / "annotate" / f"ep{e:05d}.json").read_text())
        dur_frames = round(r["duration"] * HZ)
        assert abs(dur_frames - len(l)) <= 1, (e, dur_frames, len(l))
        Y, dr = targets(r["log"], len(l), len(cls), a.target, schema, index)
        Ys.append(Y)
        n_drop += dr
        n_ev += len(r["log"])
    Lc, Ac = np.concatenate(lat), np.concatenate(act)
    stats = (Lc.mean(0), Lc.std(0) + 1e-6, Ac.mean(0), Ac.std(0) + 1e-6)   # training frames only
    Wtr = Windows(lat, act, stats, dev)
    Y = torch.tensor(np.concatenate(Ys), device=dev)
    ep_i = np.concatenate([np.full(T, i) for i, T in enumerate(Wtr.T)])
    t_in = np.concatenate([np.arange(T) for T in Wtr.T])
    start_all = Wtr.rows(ep_i, t_in)
    N = len(start_all)
    mass = Y.sum(0).cpu().numpy()
    print(f"{len(tr_eps)} train episodes, {N} frames, {n_ev} Qwen events ({n_drop} not mappable to one class), "
          f"{len(cls)} classes; target mass per class: " +
          ", ".join(f"{class_name(c)} {m:.0f}" for c, m in zip(cls, mass)), flush=True)

    model = mlp(CTX * (Lc.shape[1] + Ac.shape[1]), len(cls), a.width, a.depth).to(dev)
    weight = torch.full((len(cls),), 1.0, device=dev)
    weight[0] = NULL_WEIGHT
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    hist, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        j = torch.randint(0, N, (a.batch,), device=dev)
        loss = F.cross_entropy(model(Wtr.x(start_all[j])), Y[j], weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == 1:
            hist.append(dict(step=step, loss=loss.item()))
            print(f"step {step}: loss {loss.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save(dict(model=model.state_dict(), stats=stats, classes=cls, args=vars(a)), d / "model.pt")
    (d / "train.json").write_text(json.dumps(dict(args=vars(a), train_episodes=tr_eps, eval_episodes=ev_eps,
                                                  n_frames=N, n_qwen_events=n_ev, n_unmappable=n_drop,
                                                  classes=[class_name(c) for c in cls], target_mass=mass.tolist(),
                                                  loss=hist), indent=1))
    infer(model, Wtr, tr_eps, cls, d / "train", d / "probs")
    del Wtr, Y
    if ev_eps:
        lat, act = load_episodes(ev_eps, a.dataset)
        infer(model, Windows(lat, act, stats, dev), ev_eps, cls, d / "eval", d / "probs")
    if va_eps:
        lat, act = load_episodes(va_eps, a.dataset)
        infer(model, Windows(lat, act, stats, dev), va_eps, cls, d / "val", d / "probs")
    print("inference done", flush=True)


def cmd_label(a):
    """Run a trained student on every episode of the store (train and held-out) and save its event lists, after the
    write rule, as one file: frame (write frame at 20 Hz, = the frame where the class won the argmax), cls (1..K,
    index into `classes`; 0 = null is never stored), ep_ptr (episode e's events are rows ep_ptr[e]:ep_ptr[e+1])."""
    dev = torch.device(a.device)
    d = g.OUT / "student" / a.tag
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    cls = ck["classes"]
    targs = ck["args"]
    model = mlp(CTX * (1024 + len(ck["stats"][2])), len(cls), targs["width"], targs["depth"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    cache = a.cache or CACHE[a.dataset]
    z = zarr.open(str(ROOT / cache), mode="r")
    n_ep = len(z["episode_ends"])
    frames, classes_, ptr = [], [], [0]
    t0 = time.time()
    for c0 in range(0, n_ep, a.chunk):
        eps = list(range(c0, min(n_ep, c0 + a.chunk)))
        lat, act = load_episodes(eps, a.dataset, cache)
        W = Windows(lat, act, ck["stats"], dev)
        with torch.no_grad():
            for i, e in enumerate(eps):
                T = W.T[i]
                am = torch.cat([model(W.x(W.rows(np.full(len(t), i), t))).argmax(1).cpu()
                                for t in (np.arange(s, min(T, s + 4096)) for s in range(0, T, 4096))]).numpy()
                ev = write_events(am, a.min_run, a.gap, unimem=not a.no_unimem)
                frames += [t for t, _ in ev]
                classes_ += [c for _, c in ev]
                ptr.append(len(frames))
        del W
        print(f"{eps[-1] + 1}/{n_ep} episodes, {len(frames)} events, {time.time() - t0:.0f} s", flush=True)
    ptr = np.asarray(ptr, np.int64)
    n = np.diff(ptr)
    rep = "_rep" if a.no_unimem else ""
    out = d / (f"events_{Path(cache).name.removesuffix('_sd3_64px.zarr')}_k{a.min_run}_G{a.gap}{rep}.npz" if a.cache
               else f"events_all_k{a.min_run}_G{a.gap}{rep}.npz")
    np.savez_compressed(out, frame=np.asarray(frames, np.int32), cls=np.asarray(classes_, np.int16), ep_ptr=ptr)
    meta = dict(student=a.tag, min_run=a.min_run, gap=a.gap, unimem=not a.no_unimem, store=cache, n_episodes=n_ep, hz=HZ, classes=[class_name(c) for c in cls],
                note="cls indexes classes (0 = null, never stored); write rule applied; frame = write frame",
                events_per_episode=dict(mean=float(n.mean()), max=int(n.max()), p99=float(np.percentile(n, 99))),
                n_max_train=int(n[:g.N_TRAIN].max()), n_max_eval=int(n[g.N_TRAIN:].max()) if n_ep > g.N_TRAIN else None)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


def cmd_select(a):
    """Pick the best of the given students WITHOUT privileged data or test episodes: agreement with Qwen on the
    Qwen-labelled training-range episodes none of them trained on ("val"; the 48 G1 episodes outside 0-499), as F1
    over all events at class level (type + arguments), after the write rule, within --tol of compare. Prints the
    winning tag (last line)."""
    best = None
    for tag in a.tags:
        r = json.loads((g.OUT / "student" / tag / "compare.json").read_text())["val_vs_qwen"]["class"]["ALL"]
        key = (2 * r["recall"] * r["precision"] / max(r["recall"] + r["precision"], 1e-9),)
        print(tag, "val F1 vs Qwen", round(key[0], 3), f"(recall {r['recall']:.3f}, precision {r['precision']:.3f})",
              flush=True)
        if best is None or key > best[0]:
            best = (key, tag)
    print(best[1])


def cmd_compare(a):
    """Student log vs Qwen's log (both after the write rule; per class = type + arguments must agree, and per type),
    and both vs the privileged truth (G1 scorer, scoring only)."""
    schema = json.loads((g.OUT / "schema.json").read_text())
    cls = classes(schema)
    index = {c: i for i, c in enumerate(cls)}
    d = g.OUT / "student" / a.tag
    res = dict(tag=a.tag, tol_s=a.tol)
    for split, qdir in (("train", "annotate"), ("val", "annotate"), ("eval", "annotate_eval")):
        files = sorted((d / split).glob("ep*.json"))
        if not files:
            continue
        if a.dataset in TRUTH_SCORER:
            g.cmd_score(Namespace(tol=4.0, dir=f"student/{a.tag}/{split}"))     # vs truth (scoring only)
            res[f"{split}_vs_truth"] = {k: v for k, v in json.loads((d / split / "score.json").read_text()).items()
                                        if k != "episodes"}
        if not (g.OUT / qdir).exists():                                     # no Qwen labels for this split
            continue
        per = {lvl: {} for lvl in ("class", "type")}
        n_q_eps = 0
        for f in files:
            qf = g.OUT / qdir / f.name
            if not qf.exists():
                continue
            n_q_eps += 1
            s = json.loads(f.read_text())["log"]
            q = json.loads(qf.read_text())["log"]
            qs = sorted((ev["available_at"], class_of(ev, schema, index)) for ev in q
                        if class_of(ev, schema, index) is not None)
            qs = dedup(qs)
            ss = [(ev["available_at"], class_of(ev, schema, index)) for ev in s]
            for lvl in per:
                key = (lambda c: class_name(cls[c])) if lvl == "class" else (lambda c: cls[c][0])
                for k in {key(c) for _, c in qs + ss}:
                    Q = [(t, None) for t, c in qs if key(c) == k]
                    S = [(t, None) for t, c in ss if key(c) == k]
                    m = g.match(Q, S, a.tol)
                    r = per[lvl].setdefault(k, dict(qwen=0, student=0, matched=0, dt=[]))
                    r["qwen"] += len(Q); r["student"] += len(S); r["matched"] += len(m)
                    r["dt"] += [S[j][0] - Q[i][0] for i, j in m]
        for lvl in per:
            for k, r in per[lvl].items():
                r["recall"] = r["matched"] / max(r["qwen"], 1)
                r["precision"] = r["matched"] / max(r["student"], 1)
                r["dt_mean"] = float(np.mean(r["dt"])) if r["dt"] else None
                del r["dt"]
            tot = {x: sum(r[x] for r in per[lvl].values()) for x in ("qwen", "student", "matched")}
            per[lvl]["ALL"] = dict(tot, recall=tot["matched"] / max(tot["qwen"], 1),
                                   precision=tot["matched"] / max(tot["student"], 1))
        res[f"{split}_vs_qwen"] = dict(n_episodes_with_qwen=n_q_eps, **per)
    (d / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if "qwen" in k}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="v3red", choices=sorted(g.DATASETS))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--target", choices=["cos", "box"], required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--train-range", default="0-499",
                   help="A-B: train on the Qwen-labelled episodes in A..B (2026-11-12: 0-499, a clean 500)")
    s.add_argument("--steps", type=int, default=10000)
    s.add_argument("--batch", type=int, default=512)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--wd", type=float, default=0.01)
    s.add_argument("--width", type=int, default=512)
    s.add_argument("--depth", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="cuda:1")
    s = sub.add_parser("compare")
    s.add_argument("--tag", required=True)
    s.add_argument("--tol", type=float, default=2.0, help="seconds; student vs Qwen match tolerance")
    s = sub.add_parser("label")
    s.add_argument("--tag", required=True)
    s.add_argument("--chunk", type=int, default=250, help="episodes on the GPU at once")
    s.add_argument("--cache", default=None, help="label another SD3 cache (e.g. an eval store's) instead of the "
                   "dataset's training cache; output events_<cache stem>_k*_G*.npz")
    s.add_argument("--min-run", type=int, default=2, help="frames a class must win in a row before it is written")
    s.add_argument("--gap", type=int, default=40, help="frames: no re-write of a class that won less than this ago")
    s.add_argument("--no-unimem", action="store_true", help="allow the same class twice in a row (file suffix _rep)")
    s.add_argument("--device", default="cuda:0")
    s = sub.add_parser("select")
    s.add_argument("tags", nargs="+")
    a = p.parse_args()
    g.set_dataset(a.dataset)
    dict(train=cmd_train, compare=cmd_compare, label=cmd_label, select=cmd_select)[a.cmd](a)


if __name__ == "__main__":
    main()
