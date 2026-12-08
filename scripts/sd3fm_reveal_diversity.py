"""How varied are the world model's guesses of the drawer contents at the reveal? (drawercube v3, SD3-FM run)

    pixi run python scripts/sd3fm_reveal_diversity.py --episode 4504 --context-end 508 --samples 200

1. Slot reader: each of the 4 drawer slots is projected into the 64 px image (v3 camera, fovy 45); the mean colour of a
   3x3 patch at the slot centre, taken from the SD3-VAE *reconstruction* of the real frame at `first_open` (drawer open,
   arm lifted), is classified by nearest class mean (empty / red / yellow / purple / green). Fit on held-out episodes
   4500-4749, tested on 4750-4999 against the store's `content` labels.
2. Sampling: --samples rollouts from the same 8 real context frames (ending at --context-end), imagined with the real
   actions up to `first_open`; the slot reader is applied to every imagined first_open frame.
Writes <out>/diversity_ep<E><tag>.png (a grid of imagined first_open frames) and prints the distribution of imagined contents.

Sampler: --eta 0 is the training repo's deterministic Euler ODE sampler (exactly). --eta > 0 makes it stochastic (an SDE-like,
DDIM-eta style sampler): at every denoising step the model's clean guess x_hat and implied noise eps_hat = (x - tau x_hat)/(1-tau)
are used to jump to the next noise level as  x' = tau' x_hat + (1-tau') (sqrt(1-eta^2) eps_hat + eta xi),  xi ~ N(0, I) fresh.
eta = 1 throws away the old noise completely at every step. --steps overrides the number of denoising steps.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import imageio, numpy as np, torch, zarr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402
from drawercube import env as te  # noqa: E402
import_adaptive_wm()
import flow_matching  # noqa: E402
from flow_matching import as_history, expand, linking_actions, rollout  # noqa: E402

ETA = 0.0


def generate_chunk_sde(model, z, q, actions, prediction_type="x", denoising_steps=16, schedule="staggered",
                       generator=None, n_history=1, history_actions=None, future_noise=None):
    """flow_matching.generate_chunk (x-pred, staggered) with ETA fresh noise per step; ETA=0 is the same Euler sampler."""
    assert prediction_type == "x" and future_noise is None
    z, q = as_history(z, q, n_history)
    b, h = actions.shape[:2]
    window_a = torch.cat([linking_actions(actions, n_history, history_actions), actions], 1)
    rn = lambda shape: torch.randn(shape, device=z.device, dtype=z.dtype, generator=generator)
    fz, fq = rn((b, h, *z.shape[2:])), rn((b, h, q.shape[-1]))
    incoming = torch.cat([torch.zeros_like(window_a[:, :1]), window_a], 1)
    delays = torch.arange(h, device=z.device) if schedule == "staggered" else torch.zeros(h, device=z.device)
    for step in range(denoising_steps + (h - 1 if schedule == "staggered" else 0)):
        tau = ((step - delays) / denoising_steps).clamp(0, 1)
        nt = ((step + 1 - delays) / denoising_steps).clamp(0, 1)
        times = torch.cat([torch.ones(b, n_history, device=z.device), tau[None].expand(b, -1)], 1)
        pz, pq = model(torch.cat([z, fz], 1), torch.cat([q, fq], 1), incoming, times)
        act = (nt > tau)[None].expand(b, -1)                                   # frames that move this step
        new = []
        for x, xh in ((fz, pz[:, n_history:].float()), (fq, pq[:, n_history:].float())):
            T, NT = expand(tau[None].expand(b, -1), x), expand(nt[None].expand(b, -1), x)
            eps = (x - T * xh) / (1 - T).clamp_min(1e-6)
            eps = (1 - ETA ** 2) ** 0.5 * eps + ETA * rn(x.shape)
            new.append(torch.where(expand(act, x), NT * xh + (1 - NT) * eps, x))
        fz, fq = new
    return fz, fq
from model import WorldModel, model_config_from_checkpoint  # noqa: E402

NAMES = ["empty", "red", "yellow", "purple", "green"]


def slot_pixels(res=64):
    cam = te.CAMERAS["v3"]; pos = np.array(cam["pos"]); x = np.array(cam["xyaxes"][:3]); y = np.array(cam["xyaxes"][3:])
    z = np.cross(x, y); f = 1 / np.tan(np.radians(45 / 2)); out = []
    for s in range(4):
        ox, oy = [(-te.SLOT_X, -te.SLOT_Y), (te.SLOT_X, -te.SLOT_Y), (-te.SLOT_X, te.SLOT_Y), (te.SLOT_X, te.SLOT_Y)][s]
        p = np.array([te.TRAY_XS_BY_VERSION["v3"][0] + ox, te.TRAY_Y_OPEN + te.OPEN_SLIDE["v3"] + oy, te.FLOOR_TOP + 0.03])
        d = p - pos; zc = -d @ z
        out.append((int(round(res / 2 - (d @ y) / zc * f * res / 2)), int(round(res / 2 + (d @ x) / zc * f * res / 2))))
    return out


def read_slots(img, px):
    return np.stack([img[r - 1:r + 2, c - 1:c + 2].reshape(-1, 3).mean(0) for r, c in px])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="logdir/sd3fm/dcv3_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--episode", type=int, default=4504)
    p.add_argument("--context-end", type=int, default=508)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination")
    p.add_argument("--eta", type=float, default=0.0, help="fresh noise per denoising step (0 = deterministic ODE)")
    p.add_argument("--steps", type=int, default=0, help="denoising steps (0 = the run's own, 16)")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    global ETA
    ETA = a.eta
    flow_matching.generate_chunk = generate_chunk_sde
    dev = torch.device("cuda:0")
    ck = torch.load(Path(a.run) / "final_ema.pt", map_location=dev, weights_only=False); cfg = ck["config"]
    model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval(); model.load_state_dict(ck["ema"])
    K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
    mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
    cache = zarr.open_group(cfg["data"]["cache"], mode="r"); g = zarr.open_group(a.store, mode="r")
    vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
    ends = g["episode_ends"][:]; starts = np.r_[0, ends[:-1]]
    L = [json.loads(l) for l in open(Path(a.store) / "episodes.jsonl")]
    px = slot_pixels()
    # 1. slot reader on VAE reconstructions of real first_open frames
    eps = list(range(4500, 5000)); t = [int(starts[i]) + L[i]["marks"]["first_open"] for i in eps]
    lat = torch.from_numpy(np.stack([cache["latents"][j] for j in t]).astype(np.float32)).to(dev)
    rec = np.concatenate([decode_latents(vae, lat[k:k + 100]) for k in range(0, len(lat), 100)])
    X = np.stack([read_slots(r.astype(float), px) for r in rec])                 # (E, 4, 3)
    Y = np.stack([g["content"][j, 0] for j in t]) + 1                            # 0 empty, 1.. colour id + 1
    fit, test = np.arange(250), np.arange(250, 500)
    cent = np.stack([X[fit][Y[fit] == c].mean(0) for c in range(5)])
    classify = lambda F: np.argmin(((F[..., None, :] - cent) ** 2).sum(-1), -1)
    acc = (classify(X[test]) == Y[test]).mean()
    print(f"slot pixels {px}; slot reader accuracy on 250 held-out reveal frames x 4 slots: {acc:.3f}")
    # 2. many rollouts from the same context
    ep, h = a.episode, a.context_end; s0 = int(starts[ep]); fo = L[ep]["marks"]["first_open"]
    act = (g["action"][s0:s0 + fo].astype(np.float32) - mean) / std
    z = torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32)).to(dev)
    gen = torch.Generator(dev).manual_seed(0); frames = []
    for b in range(0, a.samples, 50):
        S = min(50, a.samples - b)
        with torch.no_grad():
            pred, _ = rollout(model, z[None, :, None].repeat(S, 1, 1, 1, 1, 1), torch.zeros(S, K, 1, device=dev),
                              torch.from_numpy(act[h:fo]).to(dev)[None].repeat(S, 1, 1), cfg["flow"]["prediction_type"],
                              a.steps or cfg["arguments"]["denoising_steps"], prediction_horizon=H, schedule="staggered", generator=gen,
                              n_history=K, history_actions=torch.from_numpy(act[h - K + 1:h]).to(dev)[None].repeat(S, 1, 1))
        frames.append(decode_latents(vae, pred[:, -1, 0]))                       # imagined frame at first_open
    frames = np.concatenate(frames)
    lab = classify(np.stack([read_slots(f.astype(float), px) for f in frames]))  # (S, 4)
    truth = g["content"][s0 + fo, 0] + 1
    real_rec = decode_latents(vae, torch.from_numpy(cache["latents"][s0 + fo:s0 + fo + 1].astype(np.float32)).to(dev))[0]
    print(f"ep {ep}: truth per slot {[NAMES[c] for c in truth]}; slot reader on the real (VAE) frame: "
          f"{[NAMES[c] for c in classify(read_slots(real_rec.astype(float), px)[None])[0]]}")
    combos = Counter(tuple(sorted(NAMES[c] for c in row if c)) or ("empty drawer",) for row in lab)
    print(f"{a.samples} imagined reveals, contents as read by the slot reader (multiset of colours):")
    for k, v in combos.most_common(15): print(f"  {v:4d}  {' + '.join(k)}")
    pr = np.array(list(combos.values())) / a.samples
    print(f"ENTROPY eta={a.eta} steps={a.steps or cfg['arguments']['denoising_steps']}: {-(pr * np.log2(pr)).sum():.2f} bits "
          f"over {len(combos)} distinct contents; P(empty drawer) {combos.get(('empty drawer',), 0) / a.samples:.2f}")
    print("per-slot class counts:", [dict(Counter(NAMES[c] for c in lab[:, s])) for s in range(4)])
    print("pixel std across samples, drawer area mean: %.2f levels (whole frame %.2f)" % (
        frames[:, min(r for r, _ in px) - 3:max(r for r, _ in px) + 4, min(c for _, c in px) - 3:max(c for _, c in px) + 4].std(0).mean(),
        frames.std(0).mean()))
    up = lambda im: np.kron(im, np.ones((3, 3, 1), np.uint8))
    tiles = [up(real_rec)] + [up(f) for f in frames[:47]]
    rows = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, 48, 8)]
    imageio.imwrite(Path(a.out) / f"diversity_ep{ep}{a.tag}.png", np.concatenate(rows, 0))


if __name__ == "__main__":
    main()
