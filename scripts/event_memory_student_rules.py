"""Offline: different write rules on saved student probabilities (no retraining). Rules, all causal:
  k   = minimum run: a class is written only when it has won the argmax k frames in a row (written at the k-th frame)
  G   = gap merge: a class is not written again if it last won the argmax less than G frames ago (A,B,A blips)
plus the UniMem rule (never write the same class as the last written). Scores: val = F1 vs Qwen on the 48 unused
Qwen episodes (class level, +-2 s); eval = truth on 50 held-out episodes."""
import json, sys, shutil
from argparse import Namespace
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import event_memory_g1 as g
import event_memory_student as st
g.set_dataset("v3red")
O = g.OUT / "student"

def write_log(am, k, G):
    out, last, run_c, run_n, last_win = [], None, None, 0, {}
    for t, c in enumerate(am):
        run_n = run_n + 1 if c == run_c else 1
        run_c = c
        if c == 0:
            continue
        if run_n == k:                                      # the class has now won k frames in a row
            prev = last_win.get(c)
            if c != last and not (prev is not None and t - k + 1 - prev < G):
                out.append((t, int(c))); last = c
        if run_n >= k:
            last_win[c] = t
    return out

res = {}
for tag in sys.argv[1:]:
    tr = json.loads((O / tag / "train.json").read_text())
    cls = st.classes(json.loads((g.OUT / "schema.json").read_text()))
    index = {c: i for i, c in enumerate(cls)}
    val = sorted(e for e in (int(f.stem[2:]) for f in (g.OUT / "annotate").glob("ep*.json")) if e not in set(tr["train_episodes"]) and e < 4500)
    for k in (1, 2, 3, 5):
        for G in (0, 10, 20, 40):
            name = f"k{k}_G{G}"
            row = {}
            for split, eps in (("val", val), ("eval", tr["eval_episodes"])):
                d = O / tag / "pp" / name / split
                d.mkdir(parents=True, exist_ok=True)
                n_ev = []
                for e in eps:
                    am = np.load(O / tag / "probs" / f"ep{e:05d}.npz")["probs"].argmax(1)
                    ev = write_log(am, k, G)
                    n_ev.append(len(ev))
                    log = [dict(type=cls[c][0], arguments=dict(cls[c][1]), available_at=t / 20) for t, c in ev]
                    (d / f"ep{e:05d}.json").write_text(json.dumps(dict(episode=e, calls=[], log=log)))
                row[f"{split}_events_per_ep"] = float(np.mean(n_ev))
                if split == "val":
                    m = qn = sn = 0
                    for e in eps:
                        q = st.dedup(sorted((ev["available_at"], st.class_of(ev, json.loads((g.OUT / "schema.json").read_text()), index))
                                            for ev in json.loads((g.OUT / "annotate" / f"ep{e:05d}.json").read_text())["log"]
                                            if st.class_of(ev, json.loads((g.OUT / "schema.json").read_text()), index) is not None))
                        s = [(ev["available_at"], index[(ev["type"], tuple(ev["arguments"].items()))]) for ev in json.loads((d / f"ep{e:05d}.json").read_text())["log"]]
                        for c in set(c for _, c in q + s):
                            Q = [(t, None) for t, x in q if x == c]; S = [(t, None) for t, x in s if x == c]
                            m += len(g.match(Q, S, 2.0)); qn += len(Q); sn += len(S)
                    r, p = m / qn, m / max(sn, 1)
                    row["val_f1_vs_qwen"] = 2 * r * p / max(r + p, 1e-9)
                else:
                    import contextlib, io
                    with contextlib.redirect_stdout(io.StringIO()):
                        g.cmd_score(Namespace(tol=4.0, dir=f"student/{tag}/pp/{name}/eval"))
                    sc = json.loads((d / "score.json").read_text())
                    row["eval_contents"] = sc["contents_at_first_open_exact"]
                    row["eval_cats"] = {c: (round(x["recall"], 2), round(x["precision"], 2)) for c, x in sc["categories"].items()}
            res[f"{tag} {name}"] = row
            print(tag, name, f"val F1 {row['val_f1_vs_qwen']:.3f}  val ev/ep {row['val_events_per_ep']:.1f}  eval ev/ep {row['eval_events_per_ep']:.1f}  contents {row['eval_contents']:.2f}", row["eval_cats"], flush=True)
    shutil.rmtree(O / tag / "pp")
json.dump(res, open(sys.argv[0].replace(".py", "_results.json"), "w"), indent=1)
