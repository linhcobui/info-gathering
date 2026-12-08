"""Temporal recall on cube-drawer v3red for a DreamerV3 (r2dreamer) world model: the same episodes, timing, draws and
slot reader as scripts/drawercube_recall_eval.py, so its CSV drops into the same plots (plot_exp1_recall.py).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pixi run python scripts/drawercube_recall_eval_dreamer.py \
        --checkpoint logdir/world_model/dreamerv3_dcv3red_tbptt256/<run>/checkpoints/wm_step0150000.pt

Per held-out episode (4500-4999): t_close / t_open / first_open exactly as drawercube_recall_eval.py; ctx_end = t_open - 1.
The Dreamer FILTERS every real frame of the episode from frame 0 (is_first) to ctx_end with its posterior (its memory is
the carried RSSM state, so this is "the whole history", as in training where the state is carried across windows), then
imagines ctx_end+1 .. first_open with the real recorded actions (prior steps, --samples independent draws of the
stochastic latent from the same posterior state), and its own decoder renders the imagined first_open frame (64 px).
The slot reader (figures/drawercube_slot_reader/reader_v3red.json, UNREADABLE = wrong) reads its 4 slots; truth =
store `content` at first_open. Ceiling (its decoder, not the SD3 VAE): the reader on the Dreamer's POSTERIOR
reconstruction of the real first_open frame (filtered through first_open), i.e. what perfect memory could reach given
its decoder.
Writes figures/drawercube_recall/recall_v3red_<name>.csv (same columns as the SD3 evals; name default dreamerv3_dcv3red).
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drawercube.slot_reader import UNREADABLE, SlotReader, features  # noqa: E402
from eval_shellgame import load_model  # noqa: E402
from tensordict import TensorDict  # noqa: E402

SHUT = 0.115
STORE = "data/drawercube_v3red_train.zarr"


def timing(slide, marks):
    t_close = marks["loaded"] + int(np.argmax(slide[marks["loaded"]:] >= SHUT))
    assert slide[marks["hidden_end"]] >= SHUT
    t_open = marks["hidden_end"] + int(np.argmax(slide[marks["hidden_end"]:] < SHUT))
    return t_close, t_open


def write(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", default="dreamerv3_dcv3red")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch-eps", type=int, default=8)
    p.add_argument("--first", type=int, default=4500)
    p.add_argument("--last", type=int, default=4999)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="figures/drawercube_recall")
    p.add_argument("--sd3-decoder", default=None, help="outputs/dreamer_sd3dec/<name>: render through this decoder "
                   "(Dreamer state -> SD3 latent) + the frozen SD3 VAE instead of the Dreamer's own decoder")
    a = p.parse_args()
    dev = torch.device(a.device)
    model, state, cfg = load_model(str(ROOT / a.checkpoint), a.device, action_dim=5)
    render = model.render
    if a.sd3_decoder:                                  # Dreamer state -> SD3 latent -> frozen SD3 VAE (same as SD3 models)
        from dreamer_sd3_decoder_dc import CACHE, Dec, feat
        from world_model.encoders.sd3_vae import decode_latents, load_vae
        dec = Dec().to(dev).eval()
        dec.load_state_dict(torch.load(ROOT / a.sd3_decoder / "decoder.pt", map_location=dev)["state_dict"])
        ca = zarr.open_group(ROOT / CACHE, mode="r").attrs
        vae = load_vae(ca["vae"], a.device, ca.get("vae_revision"))

        def render(lat):                                                   # (B, 1) -> (B, 1, 64, 64, 3) in [0, 1]
            with torch.no_grad():
                z = dec(feat(lat)[:, 0])
            return torch.from_numpy(decode_latents(vae, z)).float().div(255)[:, None]
    torch.manual_seed(0)
    g = zarr.open_group(ROOT / STORE, mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    L = [json.loads(line) for line in open(ROOT / STORE / "episodes.jsonl")]
    content = g["content"]
    reader = SlotReader.load(ROOT / "figures/drawercube_slot_reader/reader_v3red.json")
    prior = Counter(tuple(content[int(starts[e]) + L[e]["marks"]["first_open"], 0] + 1) for e in range(4500))
    n_tr = sum(prior.values())
    slot_prior = [Counter(k[s] for k in prior.elements()) for s in range(4)]
    out = ROOT / a.out
    name = f"recall_v3red_{a.name}.csv"
    S, rows = a.samples, []
    eps = list(range(a.first, a.last + 1))
    for b0 in range(0, len(eps), a.batch_eps):
        info = []
        for e in eps[b0:b0 + a.batch_eps]:
            s0, mk = int(starts[e]), L[e]["marks"]
            t_close, t_open = timing(g["drawer_slide"][s0:int(ends[e]), 0], mk)
            fo = mk["first_open"]
            info.append(dict(ep=e, t_close=t_close, t_open=t_open, xi=t_open - t_close, ctx_end=t_open - 1,
                             first_open=fo, m=int(L[e]["m"][0]), outside=int(L[e]["outside"]),
                             truth=(content[s0 + fo, 0] + 1).astype(int)))
        B, T = len(info), max(d["first_open"] for d in info) + 1
        img = np.zeros((B, T, 64, 64, 3), np.uint8)
        prev = np.zeros((B, T, 5), np.float32)
        first = np.zeros((B, T), bool)
        first[:, 0] = True
        for i, d in enumerate(info):                                       # real frames 0 .. first_open
            s0, n = int(starts[d["ep"]]), d["first_open"] + 1
            img[i, :n] = g["rgb"][s0:s0 + n]
            prev[i, 1:n] = g["action"][s0:s0 + n - 1]                      # action[t-1] leads into frame t
        batch = {"image": torch.from_numpy(img).to(dev), "prev_action": torch.from_numpy(prev).to(dev),
                 "is_first": torch.from_numpy(first).to(dev)}
        post = model.observe(batch)                                        # (B, T): padding after first_open unused
        bi = torch.arange(B, device=dev)
        ce = torch.tensor([d["ctx_end"] for d in info], device=dev)
        fo = torch.tensor([d["first_open"] for d in info], device=dev)
        # ceiling: posterior reconstruction of the real first_open frame
        real = render(TensorDict({k: post[k][bi, fo][:, None] for k in ("stoch", "deter")}, batch_size=(B, 1)))
        real = (real[:, 0] * 255).round().to(torch.uint8).cpu().numpy()
        # imagination from the posterior at ctx_end, S draws, real actions ctx_end .. first_open - 1
        H = int((fo - ce).max())
        acts = np.zeros((B, H, 5), np.float32)
        for i, d in enumerate(info):
            s0, h, f_ = int(starts[d["ep"]]), d["ctx_end"], d["first_open"]
            acts[i, :f_ - h] = g["action"][s0 + h:s0 + f_]
        ctx = TensorDict({k: post[k][bi, ce][:, None].repeat_interleave(S, 0) for k in ("stoch", "deter")},
                         batch_size=(B * S, 1))
        lat = model.imagine(ctx, torch.from_numpy(acts).to(dev).repeat_interleave(S, 0))      # (B*S, H)
        idx = (fo - ce - 1).repeat_interleave(S)
        last = TensorDict({k: lat[k][torch.arange(B * S, device=dev), idx][:, None] for k in ("stoch", "deter")},
                          batch_size=(B * S, 1))
        imag = (render(last)[:, 0] * 255).round().to(torch.uint8).cpu().numpy()
        r_imag = reader.read(features(imag)).reshape(B, S, 4)
        r_real = reader.read(features(real))
        for i, d in enumerate(info):
            t = d.pop("truth")
            ok = r_imag[i] == t
            d.update(truth="".join(map(str, t)), drawer_acc=ok.all(1).mean(), slot_acc=ok.mean(),
                     unreadable=(r_imag[i] == UNREADABLE).mean(),
                     imagined=" ".join("".join(map(str, r)) for r in r_imag[i]), real_read="".join(map(str, r_real[i])),
                     ceil_drawer=float((r_real[i] == t).all()), ceil_slot=(r_real[i] == t).mean(),
                     empty_drawer=float((t == 0).all()), empty_slot=(t == 0).mean(),
                     prior_drawer=prior[tuple(t)] / n_tr,
                     prior_slot=np.mean([slot_prior[s][t[s]] / n_tr for s in range(4)]))
            rows.append(d)
        print(f"{b0 + B}/{len(eps)} eps, drawer acc {np.mean([r['drawer_acc'] for r in rows]):.3f}, "
              f"ceiling {np.mean([r['ceil_drawer'] for r in rows]):.3f}", flush=True)
        write(rows, out / (name + ".partial"))
    (out / (name + ".partial")).replace(out / name)
    print(f"wrote {out / name}; checkpoint step {state.get('step')}")


if __name__ == "__main__":
    main()
