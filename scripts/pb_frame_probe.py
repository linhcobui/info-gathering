"""press_button: how much of the belief is visible in the CURRENT frame? (no memory, no training of any WM)

    pixi run python scripts/pb_frame_probe.py --device cuda:0

Fit on all frames of the 50 released demos, score on the 20 fresh test demos (seeds 4000-4019). Linear probes
(logistic regression on standardised PCA-512 features) for the belief variables at every frame:
    n1, n2        the two card numbers (left / middle button targets)
    c1, c2        presses of the left / middle button registered so far
    r             presses left on the button being worked on (n1 - c1 while c1 < n1, else n2 - c2)
Labels come from the released language annotations (n1, n2 = number of press segments / 3; press step = start of
the down segment + 7, verified against the sim replay on 12 episodes, off by one for 6 of 105 presses). Action index t moves the scene from frame t to frame t+1, so a press at action step s is counted
from frame s+1 on.

Inputs: head   head camera 8x8 DINO grid (2x2-pooled 16x16 patch tokens), flattened, PCA-512
        all4   all 4 cameras, PCA-128 each (head = its first 128 components)
        +q     proprio (14 joints) appended
Accuracy split by phase: pre (before the first press is registered, cards in view), left (left presses), middle
(middle presses; the arm covers both cards), confirm (after the last middle press).
Writes outputs/pb_probe/frame_probe.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CAMS = ["cam_head", "cam_third_view", "cam_left_wrist", "cam_right_wrist"]
PH = ["pre", "left", "middle", "confirm"]


LEFT, MID = "Press the left button one time.", "Press the middle button one time."


def from_annotation(segs):
    """released language_annotation.json entry -> n1, n2 and the action step of every registered press. Each press
    is 3 segments (approach, down, up); the press registers 7 steps into the down segment (checked against the sim
    replay on 12 episodes: +7 for 99 presses, +6 for 6)."""
    t, starts = 0, []
    for txt, n in segs:
        starts.append((txt, t)); t += n
    steps = {}
    for key, name in (("left", LEFT), ("middle", MID)):
        s = [x[1] for x in starts if x[0] == name]
        assert len(s) % 3 == 0, len(s)
        steps[key] = [s[3 * i + 1] + 7 for i in range(len(s) // 3)]
    return dict(n1=len(steps["left"]), n2=len(steps["middle"]), press_steps=steps)


def frame_labels(r, T):
    t = np.arange(T)
    pl = np.array(r["press_steps"]["left"]) + 1
    pm = np.array(r["press_steps"]["middle"]) + 1
    c1 = (t[:, None] >= pl[None]).sum(1) if len(pl) else np.zeros(T, int)
    c2 = (t[:, None] >= pm[None]).sum(1) if len(pm) else np.zeros(T, int)
    n1, n2 = r["n1"], r["n2"]
    rem = np.where(c1 < n1, n1 - c1, n2 - c2)
    ph = np.where(c1 == 0, 0, np.where(c1 < n1, 1, np.where(c2 < n2, 2, 3)))
    return dict(n1=np.full(T, n1), n2=np.full(T, n2), c1=c1, c2=c2, r=rem), ph


def pooled(cache, cam, dev):
    """(N, 384*64) float16 on CPU: 2x2-pooled 8x8 DINO grid of one camera, flattened."""
    x = np.load(Path(cache) / f"{cam}_patch.npy", mmap_mode="r")
    out = []
    for s in range(0, len(x), 2048):
        v = torch.from_numpy(np.asarray(x[s:s + 2048])).to(dev).float().reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
        out.append(F.avg_pool2d(v, 2).flatten(1).half().cpu())
    return torch.cat(out)


def load(cache, ann_json):
    """labels (from the released language annotations) + rows, in the cache's episode order."""
    meta = json.load(open(Path(cache) / "meta.json"))
    ann = json.load(open(ann_json))
    Y, P, keep = {k: [] for k in ("n1", "n2", "c1", "c2", "r")}, [], []
    row = 0
    for i, T in enumerate(meta["episode_lengths"]):                       # annotation key episode_<i> = cache row i
        y, ph = frame_labels(from_annotation(ann[f"episode_{i}"]), T)
        for k in Y:
            Y[k].append(y[k])
        P.append(ph); keep.append(np.arange(row, row + T))
        row += T
    keep = torch.from_numpy(np.concatenate(keep))
    q = torch.from_numpy(np.load(Path(cache) / "qpos.npy"))[keep]
    return keep, q, {k: np.concatenate(v) for k, v in Y.items()}, np.concatenate(P)


def pca_fit(x, d, dev):
    mu = x.mean(0)
    _, _, V = torch.pca_lowrank((x - mu).to(dev), q=d, center=False, niter=4)
    return mu, V.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-cache", default=str(ROOT / "data/rmbench/pb50_dino"))
    ap.add_argument("--fit-ann", default=str(ROOT / "submodules/rmbench/data/demo_clean/press_button/aloha_agilex/language_annotation.json"))
    ap.add_argument("--test-cache", default=str(ROOT / "data/rmbench/pbtest_dino"))
    ap.add_argument("--test-ann", default=str(ROOT / "data/rmbench/pbtest_annotation.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pca", type=int, default=512)
    ap.add_argument("--stride", type=int, default=2, help="fit on every n-th frame (score on all)")
    a = ap.parse_args()
    kf, qf, Yf, Pf = load(a.fit_cache, a.fit_ann)
    kt, qt, Yt, Pt = load(a.test_cache, a.test_ann)
    print("fit frames", len(qf), "test frames", len(qt), flush=True)
    Zf, Zt = [], []                                                       # per camera PCA-(pca/4), fitted on fit set
    for c in CAMS:
        xf = pooled(a.fit_cache, c, a.device)[kf]
        xt = pooled(a.test_cache, c, a.device)[kt]
        d = a.pca if c == "cam_head" else a.pca // 4
        mu = xf[::a.stride].float().mean(0)
        _, _, V = torch.pca_lowrank((xf[::a.stride].float() - mu).to(a.device), q=d, center=False, niter=4)
        V = V.cpu()
        proj = lambda x: torch.cat([(x[s:s + 4096].float() - mu) @ V for s in range(0, len(x), 4096)])
        Zf.append(proj(xf)); Zt.append(proj(xt))
        del xf, xt
        print("pca", c, flush=True)
    res = {}
    for name in ("head", "all4"):
        zf = Zf[0] if name == "head" else torch.cat([Zf[0][:, :a.pca // 4]] + Zf[1:], 1)
        zt = Zt[0] if name == "head" else torch.cat([Zt[0][:, :a.pca // 4]] + Zt[1:], 1)
        for plus_q in (False, True):
            xf = torch.cat([zf] + ([qf] if plus_q else []), 1).numpy()
            xt = torch.cat([zt] + ([qt] if plus_q else []), 1).numpy()
            tag = name + ("+q" if plus_q else "")
            res[tag] = {}
            for k in Yf:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
                clf.fit(xf[::a.stride], Yf[k][::a.stride])
                hit = clf.predict(xt) == Yt[k]
                res[tag][k] = {p: round(float(hit[Pt == i].mean()), 3) for i, p in enumerate(PH)}
                res[tag][k]["all"] = round(float(hit.mean()), 3)
                print(tag, k, res[tag][k], flush=True)
    # chance = majority class of the fit set, scored on test
    res["majority"] = {}
    for k in Yf:
        m = np.bincount(Yf[k]).argmax()
        hit = Yt[k] == m
        res["majority"][k] = {p: round(float(hit[Pt == i].mean()), 3) for i, p in enumerate(PH)}
        res["majority"][k]["all"] = round(float(hit.mean()), 3)
    out = ROOT / "outputs/pb_probe"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "frame_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
