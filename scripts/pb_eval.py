"""Closed-loop RMBench press_button eval of the memory policy (docs/PRESS_BUTTON.md), official protocol.

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/pb_eval.py \
        --run pb_kl_s0 --stage 06 --arm dmt --n 50 --out ../../outputs/pb_mem/pb_kl_s0/eval_dmt_06.json

Protocol as scripts/eval_policy.py: seeds from 100000 * (1 + seed); a seed counts only if the scripted expert solves it
(play_once + check_success); then the scene is rebuilt with that seed in eval mode and the policy acts until success or
the task's step limit (press_button: 1500 take_action calls). Success = check_success (exact n1 / n2 presses + confirm).

Policy = decoder slot 0, p(a_{t:t+H} | m_t, o_t), H = 16; the first --exec actions of a chunk are executed, then it
re-plans. Observation per step: the 4 cameras JPEG round-tripped exactly as the demos were stored (encode_image_bit /
decode_image_bit), DINOv2 ViT-S/14 at 224 px, 2x2-pooled, standardised with the training statistics; proprio = joint
state. Memory arms:
    dmt       m_t = carried b_t (GRU updater, one step per frame)
    frozen    m_t = b_0 (the updater's state after the first frame: sees the cards, never counts) - memoryless control
    teacher   m_t = the stage teacher's mu_t over the whole history (transformer, <= t_max frames)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

RMB = Path(os.getcwd())
ROOT = RMB.parents[1]
sys.path.insert(0, str(RMB)); sys.path.insert(0, str(RMB / "scripts")); sys.path.insert(0, str(RMB / "data"))
sys.path.insert(0, str(ROOT / "src"))
from envs import CONFIGS_PATH  # noqa: E402
from collect_data import get_embodiment_config  # noqa: E402
from decode_image_bit import decode_image_bit, encode_image_bit  # noqa: E402
from rmbench_mem.pb_model import GRUUpdater, PBMemory  # noqa: E402

TASK = "press_button"
HUB = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def env_args():
    args = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "demo_clean.yml")))
    emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")))
    f = emb["aloha-agilex"]["file_path"]
    args.update(task_name=TASK, left_robot_file=f, right_robot_file=f, dual_arm_embodied=True,
                left_embodiment_config=get_embodiment_config(f), right_embodiment_config=get_embodiment_config(f),
                embodiment_name="aloha-agilex", task_config="demo_clean", collect_data=False, render_freq=0,
                save_path="/tmp/pb_eval_tmp", eval_mode=True, eval_video_log=False)
    return args


class Policy:
    def __init__(self, a, dev):
        name = "final.pt" if a.stage == "final" else (f"{a.stage}.pt" if a.stage.startswith("ckpt") else f"stage_{a.stage}.pt")
        ck = torch.load(ROOT / "outputs/pb_mem" / a.run / name, map_location=dev, weights_only=False)
        self.model = PBMemory(**ck["cfg"]).to(dev).eval()
        self.model.load_state_dict(ck["model"])
        st = ck["stats"]
        self.p_mu, self.p_sd = st["p_mu"].float().to(dev)[:, None], st["p_sd"].float().to(dev)[:, None]
        self.a_mu = torch.as_tensor(st["a_mu"]).float().to(dev)
        self.a_sd = torch.as_tensor(st["a_sd"]).float().to(dev)
        self.arm, self.dev, self.exec = a.arm, dev, a.exec
        if a.arm in ("dmt", "frozen"):
            u = torch.load(ROOT / "outputs/pb_mem" / a.run / f"dmt_{a.stage}" / "updater.pt", map_location=dev,
                           weights_only=False)
            self.upd = GRUUpdater(u["d_mem"]).to(dev).eval()
            self.upd.load_state_dict(u["updater"])
        self.dino = torch.hub.load(str(HUB), "dinov2_vits14", source="local").to(dev).eval()
        self.t_max = ck["cfg"].get("t_max", 640)

    def reset(self):
        self.t, self.chunk, self.k = 0, None, 0
        self.e_hist, self.b, self.b0, self.a_prev = [], None, None, torch.zeros(14, device=self.dev)
        self.X, self.Q, self.A = [], [], []

    @torch.no_grad()
    def obs(self, o):
        imgs = [o["observation"]["head_camera"]["rgb"], o["third_view_rgb"], o["observation"]["left_camera"]["rgb"],
                o["observation"]["right_camera"]["rgb"]]
        imgs = np.stack([decode_image_bit(encode_image_bit(np.ascontiguousarray(im))) for im in imgs])
        x = torch.from_numpy(imgs).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        tok = self.dino.forward_features((x - MEAN.to(self.dev)) / STD.to(self.dev))["x_norm_patchtokens"]
        tok = tok.half().float()                                              # the cache stores fp16
        p = F.avg_pool2d(tok.reshape(4, 16, 16, 384).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)  # (4,64,384)
        p = ((p - self.p_mu) / self.p_sd).to(torch.bfloat16)
        q = torch.as_tensor(np.asarray(o["joint_action"]["vector"], dtype=np.float32), device=self.dev)
        return p, (q - self.a_mu) / self.a_sd

    @torch.no_grad()
    def act(self, o):
        x, q = self.obs(o)
        with torch.autocast("cuda", torch.bfloat16):
            if self.arm in ("dmt", "frozen"):
                e = self.upd.g(x[None], q[None])[0]
                self.e_hist = (self.e_hist + [e])[-3:]
                win = [self.e_hist[max(len(self.e_hist) - 1 - k, 0)] for k in (2, 1, 0)]
                b = self.upd.b_init(1)[0] if self.b is None else self.b
                self.b = self.upd.step(b[None], torch.cat([*win, self.a_prev])[None])[0]
                if self.b0 is None:
                    self.b0 = self.b.clone()
            else:
                self.X.append(x); self.Q.append(q); self.A.append(self.a_prev)
            if self.chunk is None or self.k >= self.exec:
                if self.arm == "dmt":
                    m = self.b
                elif self.arm == "frozen":
                    m = self.b0
                else:
                    X, Q = torch.stack(self.X[-self.t_max:])[None], torch.stack(self.Q[-self.t_max:])[None]
                    A = torch.stack(self.A[-self.t_max:][1:] + [torch.zeros(14, device=self.dev)])[None]  # a_{t'} at t'
                    mu, _ = self.model.memory(X, Q, A, torch.tensor([X.shape[1]], device=self.dev))
                    m = mu[0, -1]
                m = self.model.read(m.float()[None])
                e_dec = self.model.dec.view(x[None], q[None])[0]                  # (1, d)
                pred = self.model.dec(m, e_dec[:, None], torch.tensor([1], device=self.dev))[0, 0].float()  # (H, 14)
                self.chunk, self.k = pred * self.a_sd + self.a_mu, 0
        a = self.chunk[self.k]
        self.k += 1
        self.a_prev = (a - self.a_mu) / self.a_sd
        self.t += 1
        return a.cpu().numpy().astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--arm", choices=["dmt", "frozen", "teacher"], default="dmt")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exec", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--video", default=None, help="write a ~12 s mp4 per episode (head | third view, every 4th "
                   "step) into this directory")
    p.add_argument("--smoke", type=int, default=0, help="pipeline test only: no expert check, stop after this many "
                   "steps, write nothing")
    a = p.parse_args()
    run_eval(Policy(a, "cuda:0"), a)


def run_eval(pol, a):
    """official protocol loop; pol has reset() and act(obs) -> one action (numpy, 14); a: n, seed, out, video,
    smoke, arm."""
    import importlib
    Task = getattr(importlib.import_module(f"envs.{TASK}"), TASK)
    args = env_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else []
    seed = 100000 * (1 + a.seed) + (max([r["seed"] for r in res]) + 1 - 100000 * (1 + a.seed) if res else 0)
    while len(res) < a.n:
        env = Task()
        if a.smoke:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            pol.reset(); t0 = time.time()
            while env.take_action_cnt < a.smoke:
                env.take_action(pol.act(env.get_obs()))
            print(f"smoke ok: {env.take_action_cnt} steps in {time.time() - t0:.0f} s")
            env.close_env()
            return
        try:                                                              # expert check, as the official eval
            env.setup_demo(now_ep_num=len(res), seed=seed, is_test=True, **args)
            env.play_once()
            ok = env.plan_success and env.check_success()
        except Exception:
            ok = False
        env.close_env()
        if not ok:
            seed += 1
            continue
        env = Task()
        env.setup_demo(now_ep_num=len(res), seed=seed, is_test=True, **args)
        n1, n2 = int(env.card_id_1), int(env.card_id_2)
        pol.reset()
        t0 = time.time()
        frames = []
        while env.take_action_cnt < env.step_lim:
            o = env.get_obs()
            if a.video and env.take_action_cnt % 4 == 0:
                frames.append(np.concatenate([o["observation"]["head_camera"]["rgb"], o["third_view_rgb"]], 1))
            env.take_action(pol.act(o))
            if env.eval_success:
                break
        if a.video:
            import cv2
            os.makedirs(a.video, exist_ok=True)
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(os.path.join(a.video, f"{a.arm}_seed{seed}_n{n1}-{n2}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            for f in frames:
                vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
            vw.release()
        r = dict(seed=seed, n1=n1, n2=n2, success=bool(env.eval_success), steps=int(env.take_action_cnt),
                 presses=[int(env.press_cnt_1), int(env.press_cnt_2), int(env.press_cnt_check_button)],
                 sec=round(time.time() - t0))
        env.close_env()
        res.append(r)
        json.dump(res, open(a.out, "w"), indent=1)
        print("\n" + json.dumps(r), f"| success {sum(x['success'] for x in res)}/{len(res)}", flush=True)
        seed += 1


if __name__ == "__main__":
    main()
