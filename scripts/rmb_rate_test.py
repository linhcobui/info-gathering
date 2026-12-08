"""How much of the RMBench memory is just the current frame? Conditional rate, fitted on all 50 released demos, scored on
20 fresh demos (seeds 4000+, never seen by any memory run). Analysis only (docs/RMBENCH_PAUSE.md).

    pixi run python scripts/rmb_rate_test.py --run kl_s0 --stages m1 01 03 06 10 15 --device cuda:1

Memory: the frozen teacher's Gaussian q(z_t | history) = N(mu_t, exp(lv_t)) at every frame. All numbers are nats per
frame, summed over the memory dimensions, averaged over frames, split by phase (shelf visible 0-43 / hidden before the
arm moves / moving).

1. Learned prior p(z_t | x_t): a small MLP fitted on ALL frames of the 50 fit demos by minimising KL(q || p); scored on the
   fit demos and on the test demos. Inputs: none (a constant Gaussian), sd3 (the head-camera token the heads read),
   dino+q (mean-pooled DINO of the 4 cameras + proprio).
2. Monte Carlo against a bank, no network: the bank is EVERY frame of the 50 fit demos (no batch, so no batch noise;
   bound log N_bank ~ 8.9 nats instead of log B). Test frames are scored against the fit bank; fit frames against the
   fit bank minus their own episode. 4 samples z_i ~ q_i per frame;
     uncond      log q_i(z_i) - log mean_{j in other episodes} q_j(z_i)
     cond(x, c)  log q_i(z_i) - log sum_{j in other episodes} w_ij q_j(z_i),  w_ij = softmax_j(-|x_i - x_j|^2 / tau),
                 tau = c * median |x_i - x_j|^2 over the batch's cross-episode pairs
   Only OTHER episodes may explain frame i's memory (neighbouring frames of the same episode share its history), so
   nothing can fingerprint the episode.
3. Item probes: logistic regression on mu at frame 60, fitted on the 50 fit demos, accuracy on the 20 test demos.
Writes outputs/rmb_mem/<run>/rate_test.json.
"""
import argparse
import json
import math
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
from rmb_cond_rate import fit, kl_q_p, posterior, score  # noqa: E402
from rmb_dmt import load_stage  # noqa: E402
from rmb_mem import OUT, Data, table_feats  # noqa: E402
from rmb_probe import labels  # noqa: E402

WALL = 44
PH = ["shelf", "hidden", "moving"]


class Set:
    def __init__(self, cache, label_path, stats, dev):
        self.D = D = Data(cache, dev, lazy=True, stats=stats)
        self.Y = labels(label_path)
        ep = torch.tensor(np.repeat(np.arange(D.E), D.len))
        t = torch.tensor(np.concatenate([np.arange(n) for n in D.len]))
        tm = torch.tensor(D.t_move)[ep]
        self.ep, self.phase = ep, torch.where(t < WALL, 0, torch.where(t < tm, 1, 2))
        self.f60 = torch.tensor(D.starts + 60)

    def feats(self, dino_stats):
        D = self.D
        dino = D.pooled.float().reshape(len(D.pooled), 4, 64, 384).mean(2).reshape(len(D.pooled), -1)
        dm, ds = dino_stats if dino_stats is not None else (dino.mean(0), dino.std(0) + 1e-4)
        self.x = {"none": None, "sd3": D.sd3.float(),
                  "dino+q": torch.cat([((dino - dm) / ds).to(D.dev), D.q.float()], 1),
                  "tab": table_feats(D).to(D.dev)}                       # head-camera table view (rmb_mem.table_feats)
        return dm, ds

    def by_phase(self, v):
        v = v.cpu()
        out = {p: float(v[self.phase == i].mean()) for i, p in enumerate(PH)}
        out["all"] = float(v.mean())
        return out


def gauss_logpdf_matrix(z, mu, lv):
    """z (B,d), mu/lv (B,d) -> L[i,j] = log N(z_i; mu_j, exp(lv_j))."""
    iv = (-lv).exp()
    quad = (z ** 2) @ iv.T - 2 * z @ (mu * iv).T + ((mu ** 2) * iv).sum(-1)[None]
    return -0.5 * (quad + lv.sum(-1)[None] + z.shape[1] * math.log(2 * math.pi))


@torch.no_grad()
def bank_mc(Q, mu_q, lv_q, Bk, mu_b, lv_b, same_set, cs=(0.1, 0.3, 1.0), n_samples=4, chunk=256, seed=0):
    """Monte Carlo rate of every query frame against a bank of frames (no batch: the whole bank, so no batch noise).
    Q / Bk: Set objects (phase, ep, x); same_set: the bank is the query set itself -> exclude the query's own episode.
      uncond      log q_i(z_i) - log mean_{j in bank, other episodes} q_j(z_i)
      cond(x, c)  log q_i(z_i) - log sum_j w_ij q_j(z_i),  w_ij = softmax_j(-|x_i - x_j|^2 / tau)
    tau = c * median cross-episode squared distance (from a 2000 x 2000 subsample). Averaged over n_samples z_i."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = mu_b.device
    mb, vb = mu_b.double(), lv_b.double()
    eb = Bk.ep.to(dev)
    taus = {}
    for name in ("sd3", "dino+q", "tab"):
        xs = Bk.x[name][torch.randperm(len(mu_b), generator=g)[:2000]].double()
        d2 = torch.cdist(xs, xs) ** 2
        taus[name] = float(d2[d2 > 0].median())
    out = {}
    for s0 in range(0, len(mu_q), chunk):
        ii = torch.arange(s0, min(len(mu_q), s0 + chunk))
        m, v = mu_q[ii].double(), lv_q[ii].double()
        mask = (Q.ep[ii].to(dev)[:, None] == eb[None]) if same_set else torch.zeros(len(ii), len(mu_b), dtype=torch.bool, device=dev)
        n_other = (~mask).sum(1).double()
        logw = {}
        for name in ("sd3", "dino+q", "tab"):
            d2 = torch.cdist(Q.x[name][ii].double(), Bk.x[name].double()) ** 2
            for c in cs:
                lw = (-d2 / (c * taus[name])).masked_fill(mask, -float("inf"))
                logw[f"cond {name} c={c}"] = lw - torch.logsumexp(lw, 1, keepdim=True)
        rec = {}
        for _ in range(n_samples):
            z = m + (0.5 * v).exp() * torch.randn(m.shape, generator=g).to(m)
            self_ = -0.5 * ((((z - m) ** 2) / v.exp()).sum(-1) + v.sum(-1) + z.shape[1] * math.log(2 * math.pi))
            L = gauss_logpdf_matrix(z, mb, vb).masked_fill(mask, -float("inf"))
            r = {"uncond": self_ - (torch.logsumexp(L, 1) - n_other.log())}
            for k, lw in logw.items():
                r[k] = self_ - torch.logsumexp(L + lw, 1)
            for k, x in r.items():
                rec[k] = rec.get(k, 0) + x / n_samples
        for k, x in rec.items():
            out.setdefault(k, []).append(x.cpu())
    return {k: Q.by_phase(torch.cat(v)) for k, v in out.items()}


def probe(Xtr, ytr, Xte, yte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xtr, ytr)
    return float((clf.predict(Xte) == yte).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kl_s0")
    ap.add_argument("--stages", nargs="+", default=["m1", "01", "03", "06", "10", "15"])
    ap.add_argument("--fit-cache", default=str(ROOT / "data/rmbench/op50_dino"))
    ap.add_argument("--fit-labels", default=str(ROOT / "data/rmbench/observe_and_pickup_labels.json"))
    ap.add_argument("--test-cache", default=str(ROOT / "data/rmbench/optest_dino"))
    ap.add_argument("--test-labels", default=str(ROOT / "data/rmbench/optest_manifest.json"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    dev = a.device
    stats = torch.load(OUT / a.run / f"stage_{a.stages[0]}.pt", map_location="cpu")["stats"]
    F = Set(a.fit_cache, a.fit_labels, stats, dev)
    T = Set(a.test_cache, a.test_labels, stats, dev)
    T.feats(F.feats(None))                                                # test features standardised like fit
    # labels: encode test with the fit set's codes (names / meshes)
    res = dict(run=a.run, n_fit=F.D.E, n_test=T.D.E, stages={})
    for st in a.stages:
        model = load_stage(a.run, st, dev)
        r = {}
        mf, lf = posterior(model, F.D)
        mt, lt = posterior(model, T.D)
        for tag, S, mu, lv in (("fit", F, mf, lf), ("test", T, mt, lt)):
            r[f"KL_N01 {tag}"] = S.by_phase(0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1))
        for name in ("none", "dino+q"):
            p = fit(F.x[name], mf, lf, torch.arange(len(mf)), a.steps, dev)
            for tag, S, mu, lv in (("fit", F, mf, lf), ("test", T, mt, lt)):
                k, _ = score(p, S.x[name], mu, lv, torch.arange(len(mu)).to(dev))
                r[f"prior {name} {tag}"] = S.by_phase(k)
        for tag, S, mu, lv, same in (("fit", F, mf, lf, True), ("test", T, mt, lt, False)):
            for k, v in bank_mc(S, mu, lv, F, mf, lf, same).items():        # bank = all frames of the 50 fit demos
                r[f"MC {k} {tag}"] = v
        Xtr = mf[F.f60.to(dev)].cpu().numpy(); Xte = mt[T.f60.to(dev)].cpu().numpy()
        r["probe test f60"] = {}
        for kk in ("cls", "mesh"):
            ytr, yte = F.Y[kk + "_name"], T.Y[kk + "_name"]
            r["probe test f60"][kk] = probe(Xtr, ytr, Xte, yte)
        res["stages"][st] = r
        print(f"== stage {st}", flush=True)
        for k, v in r.items():
            print(f"  {k:28s} " + "  ".join(f"{p} {x:.2f}" for p, x in v.items()), flush=True)
        json.dump(res, open(OUT / a.run / "rate_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
