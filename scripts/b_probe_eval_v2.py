"""Guard probe for stage 1.5 (docs/CARRIED_B.md): ball read-out of the teacher's b at the eval-v2 context end.
Reads smt_z/<key> of the eval-v2 latent cache; 5-fold 15-NN ball cup accuracy for 0-4 and 5-10 swaps (true cups,
evaluation only). Prints one JSON line. --delete removes the array afterwards."""
import argparse
import json

import numpy as np
import zarr
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

p = argparse.ArgumentParser()
p.add_argument("--key", required=True)
p.add_argument("--delete", action="store_true")
a = p.parse_args()
G = zarr.open_group("data/shellgame_eval_v2.zarr", mode="r")
C = zarr.open_group("data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="a")
e = G["episode_ends"][:]; s0 = np.r_[0, e[:-1]]; n = G["n_swaps"][:]; keep = np.flatnonzero(n <= 10)
last = s0[keep] + G["context_len"][:][keep] - 1; y = G["final_slot"][:][keep]; nk = n[keep]
X = C[a.key][:][last].astype(np.float32)
out = {}
for lo, hi in ((0, 4), (5, 10)):
    m = (nk >= lo) & (nk <= hi)
    out[f"{lo}-{hi}"] = round(float(cross_val_score(KNeighborsClassifier(15), X[m], y[m], cv=5).mean()), 3)
if a.delete:
    del C[a.key]
print(json.dumps(out))
