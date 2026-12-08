"""When does g fire relative to the lift action? Chunk-level and frame-level, g-test episodes. docs/TRIPLETLOSS_TESTS.md §2.2"""
import json, sys
from pathlib import Path
import numpy as np, torch, zarr
from torch import nn
ROOT = Path("/home/linhco/info-gathering")
H, K = 16, 8
c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
g = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = c["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
act = c["action"][:].astype(np.float32)
phase = g["phase"][:]; ball = g["ball_slot"][:]
tr = json.load(open(ROOT / "outputs/error_classifier_sg/traces_delta_p75_max_fire0.5_cal.json"))
test_eps = sorted(int(e) for e in tr)
d = dict(np.load(ROOT / "outputs/error_classifier_sg/ctx_errors.npz"))
rows = np.flatnonzero(np.isin(d["ep"], test_eps))
ep_r, s_r = d["ep"][rows], d["start"][rows]
glob = st0[ep_r] + s_r
X = torch.from_numpy(np.stack([c["latents"][gs - K:gs].astype(np.float32) for gs in glob]))
A = torch.from_numpy(act[glob[:, None] + np.arange(-K, H - 1)[None]])

class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                                   nn.SiLU(), nn.Flatten(), nn.Linear(64 * 16, 256))
        self.head = nn.Sequential(nn.Linear(8 * 256 + 23 * 3, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, H))
    def forward(self, x, a):
        f = self.frame(x.flatten(0, 1)).reshape(x.shape[0], -1)
        return self.head(torch.cat([f, a.flatten(1)], 1))
m = G(); m.load_state_dict(torch.load(ROOT / "outputs/error_classifier_sg/g_delta_p75_max_fire0.5_cal.pt", map_location="cpu")); m.eval()
with torch.no_grad():
    P = torch.cat([torch.sigmoid(m(X[i], A[i])) for i in torch.arange(len(X)).split(2048)]).numpy()   # (n, 16)

off_first, off_peak, chunk_first, seg_kind, prof = [], [], [], {}, []
leak, moved8, n_end = 0, 0, 0
for ep in test_eps:
    s0, L = st0[ep], ends[ep] - st0[ep]
    ph = phase[s0:s0 + L]; a = act[s0:s0 + L]; b = ball[s0:s0 + L]
    gtr = np.array([np.nan if v is None else v for v in tr[str(ep)]["g"]], float)
    fired = np.nan_to_num(gtr, nan=0) >= 0.5
    chg = np.flatnonzero(np.r_[False, (a[1:] != a[:-1]).any(1)])        # frames where the action changes
    # segments (gaps <= 4 merged)
    fr = np.flatnonzero(fired); segs = []
    for f in fr:
        if segs and f - segs[-1][1] <= 5: segs[-1][1] = f
        else: segs.append([f, f])
    for f0, f1 in segs:
        k = ph[f0]; name = {1: "start lift", 2: "start lower", 3: "swap", 4: "end lift", 5: "end lower", 6: "tail", 0: "settle"}[int(k)]
        prev = chg[chg <= f0]; tq = prev[-1] if len(prev) and f0 - prev[-1] <= 8 else None
        key = (name, "kept" if tq is not None else "dropped")
        seg_kind[key] = seg_kind.get(key, 0) + 1
    # end lifts
    on = np.flatnonzero(np.diff(np.r_[0, (ph == 4).astype(int)]) == 1)
    for o in on:                                                       # o = action frame (cup still down)
        n_end += 1
        w = np.arange(o - 16, o + 13)
        valid = (w >= 8) & (w < L - 2)
        v = np.full(len(w), np.nan); v[valid] = gtr[w[valid]]; prof.append(v)
        fw = [f for f in range(max(o - 16, 8), min(o + 13, L - 2)) if fired[f]]
        if fw: off_first.append(fw[0] - o)
        seg = gtr[o:o + 12]; off_peak.append(int(np.nanargmax(seg)) if np.isfinite(seg).any() else np.nan)
        # chunk level: earliest chunk start s whose prediction for a frame of this lift (o+1..o+12) is >= 0.5
        rr = np.flatnonzero(ep_r == ep); best = None
        for r in rr[np.argsort(s_r[rr])]:
            s = s_r[r]; j = np.arange(H); tgt = s + j
            sel = (tgt >= o + 1) & (tgt <= o + 12)
            if sel.any() and P[r][sel].max() >= 0.5: best = s; break
        if best is not None: chunk_first.append(best - o)
        if o >= 8: moved8 += int(b[o - 8] != b[o])
print("end lifts:", n_end)
print("first fired frame - action frame:", np.unique(off_first, return_counts=True), "lifts with a fire:", len(off_first))
print("peak frame within o..o+11 (offset):", np.unique(off_peak, return_counts=True))
print("earliest firing CHUNK start s - action frame:", np.unique(chunk_first, return_counts=True))
pr = np.nanmean(np.array(prof), 0)
print("mean g by offset -16..+12:", " ".join(f"{o:+d}:{v:.2f}" for o, v in zip(range(-16, 13), pr)))
print("ball cup at o-8 differs from at o:", moved8, "of", n_end)
print("segments:", seg_kind)
