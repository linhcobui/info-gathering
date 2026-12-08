"""Does the SMT memory z let the future head IMAGINE the opened cube-drawer? (user 2026-11-28; v3red, k5, dec_chunk K)

    pixi run python scripts/imagine_open_dc.py CKPT [CKPT ...] [--n 500] [--device cuda:0] [--tag a4k20]

Per training episode (n drawn from 0-4499, seed 0):
  t_he  = last k5 step at or before `hidden_end` (drawer closed, contents unseen for 50-400 raw frames)
  j0    = last k5 step at or before the pull onset (drawer still closed in every real frame up to j0)
  t_fo  = first k5 step at or after `first_open` (drawer fully out, gripper released)
  The future head reads z_{t_he} and the real frames / actions t_he .. j0 (causal, as in training); its token j0
  predicts the chunk x_{j0+1} .. x_{j0+K}, which contains t_fo when t_fo - j0 <= K (episodes where it does not are
  skipped and counted). That predicted latent -> SD3 VAE -> 64 px frame -> the v3red slot reader
  (figures/drawercube_slot_reader/reader_v3red.json; nearest class mean, empty / red) -> compared with the store's
  `content` at first_open.
Scores (per episode, then averaged): slot acc = share of the 4 slots read right; drawer exact = all 4 right (the recall
eval's "drawer contents exact"); unreadable = share of slots the reader's thresholds reject (blurred / ambiguous).
Rows: z = the episode's own memory; z swapped = another episode's memory (rolled by one), same frames; real = the real
first_open latent through the VAE (reader ceiling). Majority = predict every slot's training majority.
Appends to figures/drawercube_suff/imagine_open_<tag>.csv; contact sheet imagine_open_<run>_<step>.png (16 eps: real |
imagined with z | imagined with z swapped).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drawercube.slot_reader import UNREADABLE, SlotReader, features  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, load_vae  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--n", type=int, default=500)
p.add_argument("--episodes", default="0:4500")
p.add_argument("--device", default="cuda:0")
p.add_argument("--tag", default="a4k20")
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()

K5 = ROOT / "data/cache/drawercube_v3red_k5_sd3_64px.zarr"
STORE = ROOT / "data/drawercube_v3red_train.zarr"
g = zarr.open_group(K5, mode="r")
e5 = g["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]; RI = g["raw_index"][:]
st = zarr.open_group(STORE, mode="r"); er = st["episode_ends"][:]; sr = np.r_[0, er[:-1]]
E = [json.loads(l) for l in open(STORE / "episodes.jsonl")]
slide = st["drawer_slide"]
reader = SlotReader.load(ROOT / "figures/drawercube_slot_reader/reader_v3red.json")
pool = np.arange(*(int(v) for v in a.episodes.split(":")))
eps = np.sort(np.random.default_rng(0).choice(pool, min(a.n, len(pool)), replace=False))
rows = []
for i in eps:
    mk = E[i]["marks"]; raw = RI[s5[i]:e5[i]] - sr[i]
    sl = slide[sr[i] + mk["hidden_end"]:sr[i] + mk["first_open"] + 1, 0]
    onset = mk["hidden_end"] + int(np.argmax(sl < sl[0] - 0.002)) - 1                  # last closed raw frame
    t_he = int(np.searchsorted(raw, mk["hidden_end"], side="right") - 1)
    j0 = int(np.searchsorted(raw, onset, side="right") - 1)
    t_fo = int(np.searchsorted(raw, mk["first_open"], side="left"))
    truth = (st["content"][sr[i] + mk["first_open"], 0] >= 0).astype(int)                   # 0 empty, 1 red
    rows.append((i, t_he, j0, t_fo, truth))
dev = torch.device(a.device)
vae = load_vae(g.attrs.get("vae") or zarr.open_group(ROOT / "data/cache/drawercube_v3red_train_sd3_64px.zarr", mode="r").attrs["vae"],
               str(dev), g.attrs.get("vae_revision"))
truth_all = np.stack([r[4] for r in rows])
maj = (truth_all.mean(0) >= 0.5).astype(int)


def score(frames, truth):
    lab, _, _ = reader.scores(features(frames))
    rd = reader.read(features(frames))
    return (lab == truth).mean(1), (lab == truth).all(1), (rd == UNREADABLE).mean(1)


out = ROOT / f"figures/drawercube_suff/imagine_open_{a.tag}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
if not out.exists():
    out.write_text("ckpt,train_step,n_eps,n_skipped,memory,slot_acc,drawer_exact,unreadable\n")
for ck_path in a.ckpts:
    m, ck = smt_from_checkpoint(ROOT / ck_path, map_location=dev)
    m.to(dev).eval()
    K = m.K
    use = [r for r in rows if 1 <= r[3] - r[2] <= K]
    res = {"z": [], "z swapped": [], "real": []}
    sheet = []
    for b0 in range(0, len(use), a.batch):
        bb = use[b0:b0 + a.batch]
        ee = np.array([r[0] for r in bb]); L = (e5[ee] - s5[ee]).astype(int); S = int(L.max())
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            x = torch.zeros(len(ee), S, m.D, device=dev); av = torch.zeros(len(ee), S, m.A, device=dev)
            for r, k in enumerate(ee):
                x[r, :L[r]] = m.norm_latent(torch.from_numpy(g["latents"][s5[k]:e5[k]]).to(dev))
                av[r, :L[r]] = m.norm_action(torch.from_numpy(g["action"][s5[k]:e5[k]].astype(np.float32)).to(dev))
            t = torch.tensor([r[1] for r in bb], device=dev); length = torch.from_numpy(L).to(dev).long()
            z = m.teacher_z(x, m.incoming(av), t[:, None], window=max(m.window, S))[:, 0]
            pos = torch.tensor([(r[2] - r[1]) * K + (r[3] - r[2] - 1) for r in bb], device=dev)
            preds = {}
            for name, zz in (("z", z), ("z swapped", z.roll(1, 0))):
                pr, _ = m.decode(zz, x, av, t, length)
                preds[name] = pr.float()[torch.arange(len(bb), device=dev), pos]
        un = lambda v: (v.view(-1, m.cfg["latent_channels"], 8, 8) * m.lat_std[:, None, None] + m.lat_mean[:, None, None])
        truth = np.stack([r[4] for r in bb])
        real_lat = torch.from_numpy(np.stack([g["latents"][s5[r[0]] + r[3]] for r in bb]).astype(np.float32)).to(dev)
        fr = {"real": decode_latents(vae, real_lat)}
        for name in ("z", "z swapped"):
            fr[name] = decode_latents(vae, un(preds[name]))
        for name in res:
            res[name].append(score(fr[name], truth))
        if len(sheet) < 16:
            sheet += [np.concatenate([fr["real"][q], fr["z"][q], fr["z swapped"][q]], 1) for q in range(len(bb))][:16 - len(sheet)]
    line = f"{ck_path} step {ck.get('step')}: {len(use)} eps ({len(rows) - len(use)} skipped: t_fo - j0 > K = {K})"
    print(line, flush=True)
    with out.open("a") as f:
        for name, v in res.items():
            sa, ex, ur = (np.concatenate([q[k] for q in v]) for k in range(3))
            print(f"  {name:10s}: slot acc {sa.mean():.3f}  drawer exact {ex.mean():.3f}  unreadable {ur.mean():.3f}", flush=True)
            f.write(f"{ck_path},{ck.get('step')},{len(use)},{len(rows) - len(use)},{name},{sa.mean():.4f},{ex.mean():.4f},{ur.mean():.4f}\n")
        tu = np.stack([r[4] for r in use])
        print(f"  majority  : slot acc {(tu == maj).mean():.3f}  drawer exact {(tu == maj).all(1).mean():.3f}", flush=True)
        f.write(f"{ck_path},{ck.get('step')},{len(use)},{len(rows) - len(use)},majority,{(tu == maj).mean():.4f},"
                f"{(tu == maj).all(1).mean():.4f},\n")
    big = [np.kron(s, np.ones((3, 3, 1), np.uint8)) for s in sheet]
    W_, H_ = big[0].shape[1], big[0].shape[0]
    img = Image.new("RGB", (W_ * 4, (H_ + 14) * 4 + 16), "white"); dr = ImageDraw.Draw(img)
    dr.text((4, 2), f"{Path(ck_path).parent.name} step {ck.get('step')}: each tile = real first_open | imagined (z) | "
                    "imagined (z swapped)", fill="black")
    for q, s in enumerate(big):
        X0, Y0 = (q % 4) * W_, 16 + (q // 4) * (H_ + 14)
        img.paste(Image.fromarray(s), (X0, Y0 + 14))
        dr.text((X0 + 2, Y0), f"ep {use[q][0]} truth {''.join(map(str, use[q][4]))}", fill="black")
    img.save(out.parent / f"imagine_open_{Path(ck_path).parent.name}_{ck.get('step')}.png")
    del m
    torch.cuda.empty_cache()
