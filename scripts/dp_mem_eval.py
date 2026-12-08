"""Closed-loop RMBench press_button eval of the Diffusion Policy runs (scripts/dp_mem_train.py), official protocol
(scripts/pb_eval.py run_eval: expert-checked seeds from 100000, step limit 1500, success = check_success).

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/dp_mem_eval.py \
        --dp dp_imprint_s0 --n 30 --out ../../outputs/pb_dp/dp_imprint_s0/eval.json

Policy step, as XPolicyLab DP's deploy (DPRunner): keep the last 3 observations, predict 8 actions with 100 DDPM
steps, execute the 6 from the current step on, observing after each. Observation: head camera 240x320 (JPEG
round-tripped exactly as the demos were stored), agent_pos = joint state, and for the memory arms mem_t:
    imprint   the EMA memory encoder over the history (DINO pooled patches of the 4 cameras + joint state + past
              actions, as in training; the last t_max = 640 frames)
    carried   b_t of the frozen DMT updater, one GRU step per frame
    --mem-frozen  (carried only) b_0 for the whole episode: memoryless control
"""
import argparse
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RMB = Path(os.getcwd())
ROOT = RMB.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pb_eval import HUB, MEAN, STD, run_eval  # noqa: E402  (sets the rmbench paths)
from decode_image_bit import decode_image_bit, encode_image_bit  # noqa: E402
from dp_mem_train import build_policy  # noqa: E402
from rmbench_mem.pb_model import GRUUpdater, PBMemory  # noqa: E402


class DPPolicy:
    def __init__(self, a, dev):
        ck = torch.load(ROOT / "outputs/pb_dp" / a.dp / a.ckpt, map_location=dev, weights_only=False)
        self.arm, self.dev, self.frozen = ck["arm"], dev, a.mem_frozen
        self.policy = build_policy(ck["mem_dim"]).to(dev).eval()
        self.policy.load_state_dict(ck["policy"])
        self.policy.normalizer.to(dev)
        st = torch.load(ROOT / "outputs/pb_mem" / ck["run"] / f"stage_{ck['stage']}.pt", map_location=dev,
                        weights_only=False)
        stats = st["stats"]
        self.p_mu, self.p_sd = stats["p_mu"].float().to(dev)[:, None], stats["p_sd"].float().to(dev)[:, None]
        self.a_mu = torch.as_tensor(stats["a_mu"]).float().to(dev)
        self.a_sd = torch.as_tensor(stats["a_sd"]).float().to(dev)
        if a.updater:                                                     # carried GRU memory in place of the encoder
            self.arm = "carried"
            u = torch.load(ROOT / a.updater, map_location=dev, weights_only=False)
            self.upd = GRUUpdater(u["d_mem"]).to(dev).eval()
            self.upd.load_state_dict(u["updater"])
        elif self.arm == "imprint":
            self.enc = PBMemory(**ck["encoder_cfg"]).to(dev).eval()
            self.enc.load_state_dict(ck["encoder"])
            self.t_max = ck["encoder_cfg"].get("t_max", 640)
        elif self.arm == "carried":
            u = torch.load(ROOT / "outputs/pb_mem" / ck["run"] / f"dmt_{ck['stage']}" / "updater.pt",
                           map_location=dev, weights_only=False)
            self.upd = GRUUpdater(u["d_mem"]).to(dev).eval()
            self.upd.load_state_dict(u["updater"])
        if self.arm != "none":
            self.dino = torch.hub.load(str(HUB), "dinov2_vits14", source="local").to(dev).eval()

    def reset(self):
        self.hist = deque(maxlen=3)
        self.chunk, self.k = None, 0
        self.X, self.Q, self.A = [], [], []
        self.e_hist, self.b, self.b0 = [], None, None
        self.a_prev = torch.zeros(14, device=self.dev)

    @torch.no_grad()
    def dino_obs(self, imgs, qpos):
        x = torch.from_numpy(np.stack(imgs)).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        tok = self.dino.forward_features((x - MEAN.to(self.dev)) / STD.to(self.dev))["x_norm_patchtokens"]
        tok = tok.half().float()
        p = F.avg_pool2d(tok.reshape(4, 16, 16, 384).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
        return ((p - self.p_mu) / self.p_sd).to(torch.bfloat16), (qpos - self.a_mu) / self.a_sd

    @torch.no_grad()
    def memory(self, o, qpos):
        imgs = [o["observation"]["head_camera"]["rgb"], o["third_view_rgb"], o["observation"]["left_camera"]["rgb"],
                o["observation"]["right_camera"]["rgb"]]
        imgs = [decode_image_bit(encode_image_bit(np.ascontiguousarray(im))) for im in imgs]
        x, q = self.dino_obs(imgs, qpos)
        with torch.autocast("cuda", torch.bfloat16):
            if self.arm == "imprint":
                self.X.append(x); self.Q.append(q); self.A.append(self.a_prev)
                X, Q = torch.stack(self.X[-self.t_max:])[None], torch.stack(self.Q[-self.t_max:])[None]
                A = torch.stack(self.A[-self.t_max:][1:] + [torch.zeros(14, device=self.dev)])[None]
                mu, _ = self.enc.memory(X, Q, A, torch.tensor([X.shape[1]], device=self.dev))
                return mu[0, -1].float()
            e = self.upd.g(x[None], q[None])[0]
            self.e_hist = (self.e_hist + [e])[-3:]
            win = [self.e_hist[max(len(self.e_hist) - 1 - k, 0)] for k in (2, 1, 0)]
            b = self.upd.b_init(1)[0] if self.b is None else self.b
            self.b = self.upd.step(b[None], torch.cat([*win, self.a_prev])[None])[0]
            if self.b0 is None:
                self.b0 = self.b.clone()
            return (self.b0 if self.frozen else self.b).float()

    @torch.no_grad()
    def act(self, o):
        head = decode_image_bit(encode_image_bit(np.ascontiguousarray(o["observation"]["head_camera"]["rgb"])))
        qpos = torch.as_tensor(np.asarray(o["joint_action"]["vector"], dtype=np.float32), device=self.dev)
        ob = dict(head_cam=torch.from_numpy(np.moveaxis(head, -1, 0).copy()).to(self.dev).float() / 255.0,
                  agent_pos=qpos)
        if self.arm != "none":
            ob["mem"] = self.memory(o, qpos)
        self.hist.append(ob)
        if self.chunk is None or self.k >= len(self.chunk):
            h = list(self.hist)
            h = [h[0]] * (3 - len(h)) + h                                  # DPRunner pads with the first obs
            obs = {k: torch.stack([x[k] for x in h])[None] for k in ob}
            self.chunk, self.k = self.policy.predict_action(obs)["action"][0], 0
        a = self.chunk[self.k]
        self.k += 1
        self.a_prev = (a - self.a_mu) / self.a_sd
        return a.cpu().numpy().astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dp", required=True, help="run name under outputs/pb_dp")
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--mem-frozen", action="store_true")
    p.add_argument("--updater", default=None, help="DMT updater.pt (path from the repo root): feed the DP its carried "
                   "b_t instead of the run's own memory (e.g. an imprint DP + DMT on its frozen fine-tuned encoder)")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--video", default=None)
    p.add_argument("--smoke", type=int, default=0)
    a = p.parse_args()
    pol = DPPolicy(a, "cuda:0")
    a.arm = pol.arm + ("_frozen" if a.mem_frozen else "") + ("_dmt" if a.updater else "")
    run_eval(pol, a)


if __name__ == "__main__":
    main()
