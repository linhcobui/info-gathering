"""press_button belief probes on the memory (docs/PRESS_BUTTON.md). Fit on all frames of the 50 released demos, score
on the fresh test demos (seeds 4000+, never trained on). Linear (logistic regression) probes for

    r    presses left on the button being worked on (n1 - c1 while c1 < n1, else n2 - c2): 3 -> 2 -> 1 -> 0
    c1   left presses registered so far;  c2   middle presses so far;  n1, n2   the card numbers

from the teacher's belief centre mu_t of a stage (--stages), or from the carried b_t of a DMT updater (--dmt).
Accuracy split by phase (pre / left / middle / confirm, scripts/pb_frame_probe.py) and at the decision frames (the
end of every press's "up" segment, where the expert either presses again or moves on). Labels from the released
language annotations (pb_frame_probe.from_annotation). Writes outputs/pb_mem/<run>/probe[_dmt_<stage>].json.

    pixi run python scripts/pb_probe.py --run pb_kl_s0 --stages m1 03 06 08 10 --device cuda:0
    pixi run python scripts/pb_probe.py --run pb_kl_s0 --dmt 06 --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pb_frame_probe import PH, frame_labels, from_annotation  # noqa: E402
from pb_mem import OUT, PBData, load_ckpt  # noqa: E402

FIT_ANN = ROOT / "submodules/rmbench/data/demo_clean/press_button/aloha_agilex/language_annotation.json"
TEST_ANN = ROOT / "data/rmbench/pbtest_annotation.json"
KEYS = ("r", "c1", "c2", "n1", "n2")


def labels(D, cache, ann_path):
    """per-frame labels (N,), phase (N,), decision-frame mask (N,) in the cache's row order."""
    meta = json.load(open(Path(cache) / "meta.json"))
    ann = json.load(open(ann_path))
    Y, P, DEC = {k: [] for k in KEYS}, [], []
    for i, T in enumerate(meta["episode_lengths"]):                       # annotation key episode_<i> = cache row i
        segs = ann[f"episode_{i}"]
        r = from_annotation(segs)
        y, ph = frame_labels(r, T)
        for k in KEYS:
            Y[k].append(y[k])
        P.append(ph)
        # decision frames: end of each press's "up" segment (segment 3 of 3), +-2 frames
        t, ends, k3 = 0, [], 0
        for txt, n in segs:
            t += n
            if txt.startswith("Press the left") or txt.startswith("Press the middle"):
                k3 += 1
                if k3 % 3 == 0:
                    ends.append(t)
        dm = np.zeros(T, bool)
        for e in ends:
            dm[max(0, e - 2):min(T, e + 3)] = True
        DEC.append(dm)
    return {k: np.concatenate(v) for k, v in Y.items()}, np.concatenate(P), np.concatenate(DEC)


@torch.no_grad()
def teacher_mu(model, D):
    out = torch.zeros(len(D.act), model.gain.shape[0], device=D.dev)
    for i in range(0, D.E, 4):
        eps = list(range(i, min(D.E, i + 4)))
        with torch.autocast("cuda", torch.bfloat16):
            x, q, a, length, _ = D.episodes(eps)
            mu, _ = model.memory(x, q, a, length)
        for j, e in enumerate(eps):
            out[D.starts[e]:D.ends[e]] = mu[j, :D.len[e]].float()
    return out


def score(Xf, Yf, Xt, Yt, Pt, DEt, stride=2):
    res = {}
    for k in KEYS:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        clf.fit(Xf[::stride], Yf[k][::stride])
        hit = clf.predict(Xt) == Yt[k]
        res[k] = {p: round(float(hit[Pt == i].mean()), 3) for i, p in enumerate(PH)}
        res[k]["decision"] = round(float(hit[DEt].mean()), 3)
        res[k]["all"] = round(float(hit.mean()), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stages", nargs="*", default=[])
    ap.add_argument("--dmt", default=None, help="stage whose DMT updater (outputs/pb_mem/<run>/dmt_<stage>) to probe")
    ap.add_argument("--fit-cache", default=str(ROOT / "data/rmbench/pb50_dino"))
    ap.add_argument("--test-cache", default=str(ROOT / "data/rmbench/pbtest_dino"))
    ap.add_argument("--test-ann", default=str(TEST_ANN))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="", help="output name suffix, e.g. _final for the final test set")
    a = ap.parse_args()
    stages = [a.dmt] if a.dmt else a.stages
    first = load_ckpt(OUT / a.run / f"stage_{stages[0]}.pt" if stages[0] != "final" else OUT / a.run / "final.pt",
                      a.device)[1]
    Df = PBData(a.fit_cache, a.device, stats=first["stats"])
    Dt = PBData(a.test_cache, a.device, stats=first["stats"])
    Yf, Pf, _ = labels(Df, a.fit_cache, FIT_ANN)
    Yt, Pt, DEt = labels(Dt, a.test_cache, a.test_ann)
    res = dict(run=a.run, n_fit=Df.E, n_test=Dt.E, majority={}, stages={})
    for k in KEYS:
        m = np.bincount(Yf[k]).argmax()
        res["majority"][k] = round(float((Yt[k] == m).mean()), 3)
    for st in stages:
        path = OUT / a.run / ("final.pt" if st == "final" else f"stage_{st}.pt")
        model, _ = load_ckpt(path, a.device)
        if a.dmt:
            from pb_dmt import carried, load_updater                       # noqa: E402
            upd = load_updater(OUT / a.run / f"dmt_{st}" / "updater.pt", a.device)
            Xf, Xt = carried(upd, Df), carried(upd, Dt)
        else:
            Xf, Xt = teacher_mu(model, Df), teacher_mu(model, Dt)
        r = score(Xf.cpu().numpy(), Yf, Xt.cpu().numpy(), Yt, Pt, DEt)
        res["stages"][st] = r
        print(f"== {'dmt ' if a.dmt else ''}stage {st}", flush=True)
        for k, v in r.items():
            print(f"  {k:3s} " + "  ".join(f"{p} {x:.2f}" for p, x in v.items()), flush=True)
        name = f"probe_dmt_{st}{a.tag}.json" if a.dmt else f"probe{a.tag}.json"
        json.dump(res, open(OUT / a.run / name, "w"), indent=1)
    print("majority", res["majority"])


if __name__ == "__main__":
    main()
