"""Bar tilt as it appears in the OGBar v4 side camera, and a small CNN that reads it from a 64 px frame.

Image tilt (degrees): project the bar's two ends (centre +- half_length along its long axis) into the `side_pixels`
camera (MuJoCo fovy 45, no lens distortion) and take the angle of the line from the image-left end to the image-right
end: positive = the right end is higher in the image, 0 = level, +-90 = vertical. This is what a frame shows; the bar
looks the same end to end, so the tilt in the bar's own frame (`bar_tilt`) cannot be read from pixels, but this can.

A line's angle is only defined modulo 180 degrees (+90 and -90 are the same vertical bar), so the reader predicts
(cos 2a, sin 2a) and every error is taken with `angle_diff` (wrapped to [-90, 90)).

TiltReader: 64 px RGB uint8 -> image tilt in degrees (4 stride-2 convs, 2 linear layers), fitted on SD3-VAE decoded
real frames against `image_tilt` (scripts/ogbar_tilt_reader.py), so it reads imagined frames in the same domain.
"""
import json

import numpy as np
import torch
from torch import nn

# side_pixels (src/ogbar/envs/bar_env.py): pos, xyaxes; fovy is MuJoCo's default 45 degrees
CAM_POS = np.array([0.425, 0.6557, 0.3680])
CAM_X = np.array([-1.0, 0.0, 0.0])
CAM_Y = np.array([0.0, -0.4695, 0.8829])
CAM_Y = CAM_Y / np.linalg.norm(CAM_Y)
CAM_Z = np.cross(CAM_X, CAM_Y)                    # camera looks along -z
FOVY = 45.0
HALF_LENGTH = 0.20


def angle_diff(a, b):
    """a - b for line angles in degrees (modulo 180), in [-90, 90)."""
    return (np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0


def angle_mean(a, axis=-1):
    """Mean of line angles (degrees, modulo 180) along `axis`, via the doubled-angle unit vectors."""
    r = np.radians(2 * np.asarray(a))
    return np.degrees(np.arctan2(np.sin(r).mean(axis), np.cos(r).mean(axis))) / 2


def quat_axis_x(q):
    """(N, 4) MuJoCo quaternions (w, x, y, z) -> (N, 3) world direction of the body's local +x axis."""
    w, x, y, z = (q[:, i] for i in range(4))
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)


def project(p, res=64):
    """(N, 3) world points -> (N, 2) image (u right, v down) in pixels of a res x res side_pixels frame."""
    d = p - CAM_POS
    zc = -(d @ CAM_Z)
    f = 0.5 * res / np.tan(np.radians(FOVY) / 2)
    return np.stack([res / 2 + f * (d @ CAM_X) / zc, res / 2 - f * (d @ CAM_Y) / zc], 1)


def image_tilt(bar_pos, bar_quat):
    """(N, 3), (N, 4) -> (N,) image tilt in degrees (positive: image-right end higher)."""
    bar_pos, bar_quat = np.asarray(bar_pos, np.float64), np.asarray(bar_quat, np.float64)
    ax = quat_axis_x(bar_quat)
    a, b = project(bar_pos + HALF_LENGTH * ax), project(bar_pos - HALF_LENGTH * ax)
    swap = a[:, 0] > b[:, 0]
    left, right = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    return np.degrees(np.arctan2(-(right[:, 1] - left[:, 1]), right[:, 0] - left[:, 0]))


class TiltReader(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        c = [3, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(c[i], c[i + 1], 3, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c[-1] * 16, 256), nn.SiLU(), nn.Linear(256, 2))
        self.width = width

    def vec(self, x):
        """x (N, 64, 64, 3) uint8 tensor -> (N, 2) unnormalised (cos 2a, sin 2a)."""
        return self.head(self.conv(x.permute(0, 3, 1, 2).float() / 127.5 - 1))

    def forward(self, x):
        """x (N, 64, 64, 3) uint8 tensor -> (N,) degrees in [-90, 90]."""
        v = self.vec(x)
        return torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])) / 2

    @torch.no_grad()
    def read(self, frames, device="cpu", batch=1024):
        """(N, 64, 64, 3) uint8 numpy -> (N,) degrees (numpy)."""
        self.eval().to(device)
        out = [self(torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(device)).cpu()
               for i in range(0, len(frames), batch)]
        return torch.cat(out).numpy()

    def save(self, path, meta=None):
        torch.save(dict(state=self.state_dict(), width=self.width, meta=meta or {}), path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        m = cls(ck["width"])
        m.load_state_dict(ck["state"])
        m.meta = ck.get("meta", {})
        return m.eval().to(device)


def probe_events(g, ep, starts, stage_names, seg_names):
    """Probes of episode `ep` that reached a hold: list of dicts with episode-local frames lift_start (first 'lift'
    frame), hold_start, hold_end (last 'hold' frame), segment_idx. Reads only per-frame labels (privileged), for
    building the evaluation, never as model input."""
    s0, s1 = int(starts[ep]), int(starts[ep + 1]) if ep + 1 < len(starts) else int(g["episode_ends"][-1])
    stage = g["probe_stage"][s0:s1]
    seg_t = g["segment_type"][s0:s1]
    seg_i = g["segment_idx"][s0:s1]
    LIFT, HOLD, PROBE = stage_names.index("lift"), stage_names.index("hold"), seg_names.index("probe")
    out = []
    for k in np.unique(seg_i[seg_t == PROBE]):
        m = (seg_i == k) & (seg_t == PROBE)
        lift, hold = np.where(m & (stage == LIFT))[0], np.where(m & (stage == HOLD))[0]
        if len(lift) and len(hold):
            out.append(dict(segment_idx=int(k), lift_start=int(lift[0]), hold_start=int(hold[0]), hold_end=int(hold[-1])))
    return out


def save_json(path, d):
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
