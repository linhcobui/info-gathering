"""Read the colour of each of the 4 drawer slots from a 64 px drawercube v3 frame with the drawer open.

Each slot centre is projected into the image (v3 camera, fovy 45). The feature of a slot is the mean RGB of a 3x3
pixel patch at that centre. A slot is assigned the nearest class mean (empty / red / yellow / purple / green), fitted on
labelled frames. A read is UNREADABLE when it is ambiguous or unlike every class:

* margin = (distance to the 2nd-nearest class mean) - (distance to the nearest), in 0-255 colour levels, below
  `min_margin`, or
* distance to the nearest class mean above `max_dist`.

Labels: 0 empty, 1 red, 2 yellow, 3 purple, 4 green (= store `content` + 1), 5 unreadable.
"""
import json

import numpy as np

from drawercube import env as te

NAMES = ["empty", "red", "yellow", "purple", "green", "unreadable"]
UNREADABLE = 5


def slot_pixels(res=64):
    """(row, col) of the 4 slot centres (3 cm above the tray floor) in a res x res v3 frame, drawer fully open."""
    cam = te.CAMERAS["v3"]
    pos, x, y = np.array(cam["pos"]), np.array(cam["xyaxes"][:3]), np.array(cam["xyaxes"][3:])
    z, f, out = np.cross(x, y), 1 / np.tan(np.radians(45 / 2)), []
    for s in range(4):
        ox, oy = [(-te.SLOT_X, -te.SLOT_Y), (te.SLOT_X, -te.SLOT_Y), (-te.SLOT_X, te.SLOT_Y), (te.SLOT_X, te.SLOT_Y)][s]
        p = np.array([te.TRAY_XS_BY_VERSION["v3"][0] + ox, te.TRAY_Y_OPEN + te.OPEN_SLIDE["v3"] + oy, te.FLOOR_TOP + 0.03])
        d = p - pos
        zc = -d @ z
        out.append((int(round(res / 2 - (d @ y) / zc * f * res / 2)), int(round(res / 2 + (d @ x) / zc * f * res / 2))))
    return out


PIXELS = slot_pixels()


def features(frames):
    """(N, 64, 64, 3) uint8 -> (N, 4, 3) mean RGB of the 3x3 patch at each slot centre."""
    f = np.asarray(frames, np.float64)
    return np.stack([f[:, r - 1:r + 2, c - 1:c + 2].reshape(len(f), -1, 3).mean(1) for r, c in PIXELS], 1)


class SlotReader:
    def __init__(self, classes, means, min_margin=0.0, max_dist=np.inf):
        self.classes, self.means = np.asarray(classes), np.asarray(means, np.float64)
        self.min_margin, self.max_dist = float(min_margin), float(max_dist)

    @classmethod
    def fit(cls, X, Y):
        """X (N, 4, 3) features, Y (N, 4) labels 0-4. Class means only; thresholds are set separately."""
        classes = [c for c in range(5) if (Y == c).any()]
        return cls(classes, [X[Y == c].mean(0) for c in classes])

    def scores(self, X):
        """Nearest-mean label (no rejection), nearest distance, margin; each (N, 4)."""
        d = np.sqrt(((X[..., None, :] - self.means) ** 2).sum(-1))
        ds = np.sort(d, -1)
        return self.classes[d.argmin(-1)], ds[..., 0], ds[..., 1] - ds[..., 0]

    def read(self, X):
        lab, dist, margin = self.scores(X)
        return np.where((margin < self.min_margin) | (dist > self.max_dist), UNREADABLE, lab)

    def save(self, path):
        json.dump({"classes": self.classes.tolist(), "means": self.means.tolist(), "min_margin": self.min_margin,
                   "max_dist": self.max_dist, "pixels": PIXELS}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["classes"], d["means"], d["min_margin"], d["max_dist"])
