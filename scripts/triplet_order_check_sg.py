"""How well the SMT memory z orders the VLM triplets (docs/TRIPLETLOSS_TESTS.md 6.5): share ordered / satisfied on the
train and held-out anchors (same held-out split as train_smt_sd3.py --trip-holdout 0.1, seed 0), for stage-1 SMT runs
and for the fine-tuned teacher inside a train_sd3fm.py --smt-finetune final_ema.pt."""
import json, sys, numpy as np, torch
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from world_model.models.smt_sd3.data import EpisodeAnchors
from world_model.models.smt_sd3.model import smt_from_checkpoint
import importlib.util
spec = importlib.util.spec_from_file_location("tr", "scripts/train_smt_sd3.py"); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
dev = torch.device("cuda:0")
data = EpisodeAnchors("data/cache/shellgame_train04s_sd3_64px.zarr", 0)
T = json.load(open("outputs/triplet_tests/triplets.json"))
an = np.array(sorted({t["anchor_test"] for t in T}))
held = set(np.random.default_rng(0).choice(an, int(round(len(an) * 0.1)), replace=False).tolist())
T_tr = np.array([i for i, t in enumerate(T) if t["anchor_test"] not in held]); T_va = np.array([i for i, t in enumerate(T) if t["anchor_test"] in held])
def ev(model, idx):
    model.to(dev).eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 64):
            out.append((min(64, len(idx) - i), tr.trip_loss(model, data, T, idx[i:i + 64], 1.0, dev)[1]))
    n = sum(w for w, _ in out)
    return {k: round(sum(w * m[k] for w, m in out) / n, 3) for k in ["trip_ordered", "trip_satisfied", "trip_d_ap", "trip_d_an"]}
def ft(smt_run, wm_run):
    m, _ = smt_from_checkpoint(f"logdir/smt_sd3/{smt_run}/final.pt")
    ck = torch.load(f"logdir/sd3fm/{wm_run}/final_ema.pt", map_location="cpu", weights_only=False)
    sd = ck["ema"] if "ema" in ck else ck["model"]
    sub = {k.removeprefix("_orig_mod.").removeprefix("smt."): v for k, v in sd.items() if k.removeprefix("_orig_mod.").startswith("smt.")}
    print(m.load_state_dict(sub, strict=False)); return m
models = {
 "P_z->future+reward (no triplet), stage 1": smt_from_checkpoint("logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0/final.pt")[0],
 "+ triplet, stage 1": smt_from_checkpoint("logdir/smt_sd3/sg04s_smt_rewardtrip_unif0p1_s0/final.pt")[0],
 "control after ft (posterior)": ft("sg04s_smt_reward_unif0p1_s0", "sg04s_sd3fm_preward_ft_posterior_s0"),
 "+ triplet after ft (posterior)": ft("sg04s_smt_rewardtrip_unif0p1_s0", "sg04s_sd3fm_prewardtrip_ft_posterior_s0"),
}
print(len(T_tr), "train triplets,", len(T_va), "held-out triplets,", len(held), "held-out anchors")
for k, m in models.items():
    print(k, "| train", ev(m, T_tr), "| held-out", ev(m, T_va)); m.cpu()
