"""P_SMT sufficiency / generalisation probe (H4) on the shell game: can a LINEAR read-out of the frozen SMT memory z_t
say which cup the ball is under?

    pixi run python scripts/smt_sd3_probe.py --key smt_z/sg04s_smt_s0

Probes: multinomial logistic regression (linear) and a 2-hidden-layer MLP, z_t (512) -> ball slot (3), both fitted on frames of training episodes 0..6699 of
data/shellgame_train04s.zarr (privileged `ball_slot` per frame; evaluation only, never used to train the SMT).
Scored on
  - fit/monitor: every frame of training episodes 6700..7199 (not used by the probe; the SMT did train on them);
  - eval v2: z at the LAST CONTEXT FRAME (the last swap frame, ball hidden) of every data/shellgame_eval_v2.zarr
    episode vs its final slot, by swap count 0..30; 4 swaps split by whether the swap sequence is in training.
    Eval episodes with > 4 swaps are longer than any training episode, so the teacher sees longer prefixes than it
    was trained on (also a length extrapolation).
Reference: "ball still where it started" (accuracy of guessing the start slot), and chance 1/3.
Writes figures/smt_probe/<run>/probe_by_swaps.csv, summary.json, probe_by_swaps.png.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from info_gathering.shellgame import allowed_sequences  # noqa: E402


class LinearProbe:
    """Multinomial logistic regression, the sklearn objective with C = 1: mean cross-entropy + |W|^2 / (2 N),
    full-batch L-BFGS on the GPU (sklearn's lbfgs took > 12 min on the shared CPU)."""

    def __init__(self, W, b, dev):
        self.W, self.b, self.dev = W, b, dev

    def predict(self, X):
        import torch
        with torch.no_grad():
            return (torch.as_tensor(np.asarray(X, np.float32), device=self.dev) @ self.W + self.b).argmax(1).cpu().numpy()


def fit_probe(X, y, dev, iters=500):
    import torch
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    y = torch.as_tensor(y, device=dev)
    k = int(y.max()) + 1
    W = torch.zeros(X.shape[1], k, device=dev, requires_grad=True)
    b = torch.zeros(k, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, y) + W.pow(2).sum() / (2 * len(X))
        loss.backward()
        return loss
    opt.step(closure)
    return LinearProbe(W.detach(), b.detach(), dev)


def fit_mlp(X, y, dev, steps=4000, seed=0):
    """Non-linear probe: MLP 512 -> 512 -> 512 -> 3 (GELU), AdamW 1e-3, wd 1e-4, batch 4,096, cross-entropy."""
    import torch
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    y = torch.as_tensor(y, device=dev)
    d, k = X.shape[1], int(y.max()) + 1
    net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(),
                              torch.nn.Linear(512, k)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        b = torch.randint(0, len(X), (4096,), device=dev)
        loss = torch.nn.functional.cross_entropy(net(X[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    class P:
        def predict(self, A):
            with torch.no_grad():
                return net(torch.as_tensor(np.asarray(A, np.float32), device=dev)).argmax(1).cpu().numpy()
    return P()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--key", required=True, help="memory array, e.g. smt_z/sg04s_smt_s0")
    p.add_argument("--train-store", default="data/shellgame_train04s.zarr")
    p.add_argument("--train-cache", default="data/cache/shellgame_train04s_sd3_64px.zarr")
    p.add_argument("--eval-store", default="data/shellgame_eval_v2.zarr")
    p.add_argument("--eval-cache", default="data/cache/shellgame_eval_v2_sd3_64px.zarr")
    p.add_argument("--train-config", default="configs/shellgame/train04s.yaml")
    p.add_argument("--probe-episodes", type=int, default=6700, help="probe fit on episodes 0..N-1, scored after")
    p.add_argument("--max-fit-frames", type=int, default=150_000)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda:1")
    a = p.parse_args()
    import torch
    dev = torch.device(a.device)

    tz = zarr.open_group(str(ROOT / a.train_cache), mode="r")[a.key]
    ts = zarr.open_group(str(ROOT / a.train_store), mode="r")
    ends = ts["episode_ends"][:].astype(np.int64)
    assert tz.shape[0] == ends[-1], "memory rows != train store frames"
    Z, y = tz[:].astype(np.float32), ts["ball_slot"][:].astype(np.int64)
    cut = int(ends[a.probe_episodes - 1])
    rs = np.random.default_rng(0)
    fit = rs.choice(cut, min(a.max_fit_frames, cut), replace=False)
    probe = fit_probe(Z[fit], y[fit], dev)
    mlp = fit_mlp(Z[fit], y[fit], dev)
    mon_acc = float((probe.predict(Z[cut:]) == y[cut:]).mean())
    fit_acc = float((probe.predict(Z[fit]) == y[fit]).mean())

    ez = zarr.open_group(str(ROOT / a.eval_cache), mode="r")[a.key]
    es = zarr.open_group(str(ROOT / a.eval_store), mode="r")
    if ez.attrs.get("run") != tz.attrs.get("run") or ez.attrs.get("step") != tz.attrs.get("step"):
        sys.exit("train and eval memories come from different SMT checkpoints")
    e_ends = es["episode_ends"][:].astype(np.int64)
    e_starts = np.r_[0, e_ends[:-1]]
    ctx = es["context_len"][:].astype(np.int64)
    last = e_starts + ctx - 1
    n_sw, final, start = es["n_swaps"][:], es["final_slot"][:], es["ball_start"][:]
    EZ = ez[:][last].astype(np.float32)
    pred, mpred = probe.predict(EZ), mlp.predict(EZ)
    tcfg = yaml.safe_load(open(ROOT / a.train_config))
    seen = {tuple(map(tuple, q)) for n in range(int(tcfg["max_swaps"]) + 1)
            for q in allowed_sequences(n, tcfg.get("swap_subset"))}
    pairs = es["swap_pairs"][:]
    is_seen = np.array([tuple(tuple(int(x) for x in pr) for pr in pairs[e][:n_sw[e]]) in seen for e in range(len(n_sw))])

    rows = []
    for n in range(int(n_sw.max()) + 1):
        for tag, keep in (("all", n_sw == n), ("seen", (n_sw == n) & is_seen), ("unseen", (n_sw == n) & ~is_seen)):
            if tag != "all" and n != 4 or not keep.any():
                continue
            rows.append(dict(n_swaps=n, split=tag, n_episodes=int(keep.sum()),
                             probe_acc=float((pred[keep] == final[keep]).mean()),
                             mlp_acc=float((mpred[keep] == final[keep]).mean()),
                             start_slot_acc=float((start[keep] == final[keep]).mean())))
    out = ROOT / (a.out or f"figures/smt_probe/{a.key.split('/')[-1]}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "probe_by_swaps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    trained = (n_sw <= 4)
    summary = dict(key=a.key, smt_run=tz.attrs.get("run"), smt_step=tz.attrs.get("step"),
                   probe_fit_frames=len(fit), probe_fit_acc=fit_acc, monitor_frame_acc=mon_acc,
                   eval_0_4_acc=float((pred[trained] == final[trained]).mean()),
                   eval_5_plus_acc=float((pred[~trained] == final[~trained]).mean()) if (~trained).any() else None,
                   mlp_eval_0_4_acc=float((mpred[trained] == final[trained]).mean()),
                   mlp_eval_5_plus_acc=float((mpred[~trained] == final[~trained]).mean()) if (~trained).any() else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(r)

    import matplotlib.pyplot as plt
    from figure_style import HIGHLIGHT, INTERESTING, MUTED, apply
    apply()
    allr = [r for r in rows if r["split"] == "all"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.plot([r["n_swaps"] for r in allr], [r["mlp_acc"] for r in allr], "o-", color=HIGHLIGHT, ms=3,
            label="MLP probe")
    ax.plot([r["n_swaps"] for r in allr], [r["probe_acc"] for r in allr], "o-", color=INTERESTING[0], ms=3,
            label="linear probe")
    ax.legend(loc="upper right", fontsize=8)
    ax.axvspan(-0.5, 4.5, color="#b3b3b3", alpha=0.25, lw=0)
    ax.text(2, 1.02, "trained swap counts", ha="center", va="bottom", color=MUTED, fontsize=8)
    ax.set_xlabel("swaps in the episode")
    ax.set_ylabel("ball cup accuracy at context end")
    ax.set_ylim(0, 1.08)
    fig.tight_layout()
    fig.savefig(out / "probe_by_swaps.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
