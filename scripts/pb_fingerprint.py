"""press_button: which frame representation lets a decoder MEMORISE the press count of the 50 training demos?
(design diagnostic for the decoder's observation; labels used only here)

A 2-layer MLP (GPU) is trained on single frames of the 50 demos to predict c (presses so far on the current button)
during the press phases, and n1. Train accuracy = what a decoder can memorise from one frame; test accuracy (20 fresh
demos) = what generalises. The count is not in a single frame, so a good decoder view has train ~ test ~ low on c,
while n1 (the cards) stays readable on test.

    pixi run python scripts/pb_fingerprint.py --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pb_frame_probe import CAMS, load, pooled  # noqa: E402

FIT_ANN = ROOT / "submodules/rmbench/data/demo_clean/press_button/aloha_agilex/language_annotation.json"


def mlp_acc(xf, yf, xt, yt, dev, steps=3000, noise=0.0):
    torch.manual_seed(0)
    mu, sd = xf.mean(0), xf.std(0) + 1e-4
    xf, xt = ((xf - mu) / sd).to(dev), ((xt - mu) / sd).to(dev)
    yf, yt = torch.as_tensor(yf, device=dev), torch.as_tensor(yt, device=dev)
    k = int(max(yf.max(), yt.max())) + 1
    net = nn.Sequential(nn.Linear(xf.shape[1], 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, k)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        i = torch.randint(len(xf), (512,), device=dev)
        x = xf[i] + noise * torch.randn_like(xf[i])
        loss = nn.functional.cross_entropy(net(x), yf[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((net(xf).argmax(1) == yf).float().mean()), float((net(xt).argmax(1) == yt).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    fc, tc = ROOT / "data/rmbench/pb50_dino", ROOT / "data/rmbench/pbtest_dino"
    kf, qf, Yf, Pf = load(fc, FIT_ANN)
    kt, qt, Yt, Pt = load(tc, ROOT / "data/rmbench/pbtest_annotation.json")
    feats_f, feats_t, pcs = [], [], []
    for c in CAMS:
        xf, xt = pooled(fc, c, a.device)[kf], pooled(tc, c, a.device)[kt]
        mu = xf[::2].float().mean(0)
        _, _, V = torch.pca_lowrank((xf[::2].float() - mu).to(a.device), q=128, center=False, niter=4)
        V = V.cpu()
        proj = lambda x: torch.cat([(x[s:s + 4096].float() - mu) @ V for s in range(0, len(x), 4096)])
        feats_f.append(proj(xf)); feats_t.append(proj(xt))
        del xf, xt
    cf = np.where(Yf["c1"] < Yf["n1"], Yf["c1"], Yf["c2"]); ct = np.where(Yt["c1"] < Yt["n1"], Yt["c1"], Yt["c2"])
    mf, mt = (Pf == 1) | (Pf == 2), (Pt == 1) | (Pt == 2)                  # press phases
    res = {}
    for k in (4, 16, 64, 128):
        for noise in (0.0, 0.5, 1.0):
            xf = torch.cat([f[:, :k] for f in feats_f] + [qf], 1)
            xt = torch.cat([f[:, :k] for f in feats_t] + [qt], 1)
            c_tr, c_te = mlp_acc(xf[mf], cf[mf], xt[mt], ct[mt], a.device, noise=noise)
            n_tr, n_te = mlp_acc(xf, Yf["n1"], xt, Yt["n1"], a.device, noise=noise)
            res[f"pca{k} noise{noise}"] = dict(count_train=c_tr, count_test=c_te, n1_train=n_tr, n1_test=n_te)
            print(f"pca{k:3d}/cam noise {noise}: count train {c_tr:.2f} test {c_te:.2f} | n1 train {n_tr:.2f} "
                  f"test {n_te:.2f}", flush=True)
    out = ROOT / "outputs/pb_probe"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "fingerprint.json", "w"), indent=1)


if __name__ == "__main__":
    main()
