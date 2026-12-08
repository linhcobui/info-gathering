"""Drawercube episodes as streams for sequential truncated BPTT (DreamerV3 world model with a carried state).

EpisodeStreams yields one whole batch per item (DataLoader(batch_size=None)). Batch row i is stream i: its own
shuffled list of training episodes, read end to end, `window` frames at a time, so row i of each batch continues
row i of the previous batch exactly. When an episode ends inside a window the stream goes straight on with its next
episode, with is_first at that step (the RSSM resets its state there). Every pass over its list a stream reshuffles
it (seed, stream, pass).

    image        (B, T, 64, 64, 3) uint8
    prev_action  (B, T, A) float32   the action leading into each step: action[t - 1], zeros at is_first
    is_first     (B, T) bool         True at the first frame of an episode
    mask         (B, T) bool         all True (no padding: streams never run dry)

Alignment (docs/DRAWERCUBE_DATA.md): rgb[t] is observed before action[t], so action[t - 1] leads into frame t.
Frameskip 1. Training reads rgb and action only.

HoldoutWindows: fixed windows of held-out episodes for a monitoring loss, each starting from the zero state
(is_first at its first step), map-style, `window` frames each.
"""
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset, IterableDataset


def split(n_episodes, holdout_last):
    ids = np.arange(n_episodes)
    return ids[:n_episodes - holdout_last], ids[n_episodes - holdout_last:]


class _Store:
    def __init__(self, zarr_path):
        g = zarr.open_group(str(zarr_path), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"{zarr_path} is not complete (attrs['complete'] is not true)")
        self.rgb, self.action = g["rgb"], g["action"]
        self.ends = g["episode_ends"][:].astype(np.int64)
        self.starts = np.concatenate([[0], self.ends[:-1]])

    def read(self, ep, a, b):
        """Frames a..b-1 of episode ep (local indices): rgb, prev_action, is_first."""
        s = self.starts[ep]
        rgb = self.rgb[s + a:s + b]
        lo = max(s + a - 1, s)
        act = self.action[lo:s + b - 1].astype(np.float32)
        prev = np.zeros((b - a, self.action.shape[1]), np.float32)
        prev[(1 if a == 0 else 0):] = act
        first = np.zeros(b - a, bool)
        first[0] = a == 0
        return rgb, prev, first


class EpisodeStreams(IterableDataset):
    def __init__(self, zarr_path, batch_size=16, window=256, holdout_last=500, seed=0):
        self.zarr_path, self.B, self.T, self.seed = str(zarr_path), int(batch_size), int(window), int(seed)
        store = _Store(zarr_path)
        self.train_episodes, self.holdout_episodes = split(len(store.ends), holdout_last)
        self.action_dim = int(store.action.shape[1])
        self.window = self.T
        self._frames = int((store.ends - store.starts)[self.train_episodes].sum())

    def __len__(self):
        """Windows per pass over the training frames (all streams together)."""
        return self._frames // self.T

    def _order(self, stream, rnd):
        rng = np.random.default_rng([self.seed, stream, rnd])
        return self.train_episodes[rng.permutation(len(self.train_episodes))]

    def __iter__(self):
        store = _Store(self.zarr_path)
        lengths = store.ends - store.starts
        # every stream starts on a different episode, at its first frame
        state = []
        for i in range(self.B):
            state.append(dict(rnd=0, order=self._order(i, 0), pos=0, t=0))
            state[i]["pos"] = (i * len(self.train_episodes)) // self.B
        A = self.action_dim
        while True:
            image = np.empty((self.B, self.T, 64, 64, 3), np.uint8)
            prev = np.empty((self.B, self.T, A), np.float32)
            first = np.empty((self.B, self.T), bool)
            for i, st in enumerate(state):
                filled = 0
                while filled < self.T:
                    ep = int(st["order"][st["pos"]])
                    take = min(self.T - filled, int(lengths[ep]) - st["t"])
                    r, p, f = store.read(ep, st["t"], st["t"] + take)
                    image[i, filled:filled + take], prev[i, filled:filled + take] = r, p
                    first[i, filled:filled + take] = f
                    filled += take
                    st["t"] += take
                    if st["t"] == lengths[ep]:
                        st["t"], st["pos"] = 0, st["pos"] + 1
                        if st["pos"] == len(st["order"]):
                            st["rnd"] += 1
                            st["order"], st["pos"] = self._order(i, st["rnd"]), 0
            yield dict(image=torch.from_numpy(image), prev_action=torch.from_numpy(prev),
                       is_first=torch.from_numpy(first), mask=torch.ones(self.B, self.T, dtype=torch.bool))


class HoldoutWindows(Dataset):
    """`n_episodes` held-out episodes (evenly spaced over the holdout split) cut into consecutive `window`-frame
    windows (the incomplete tail dropped), each starting from the zero state."""

    def __init__(self, zarr_path, window=256, holdout_last=500, n_episodes=32):
        store = _Store(zarr_path)
        _, hold = split(len(store.ends), holdout_last)
        eps = hold[np.linspace(0, len(hold) - 1, min(n_episodes, len(hold))).astype(int)]
        lengths = store.ends - store.starts
        self.items = [(int(e), a) for e in eps for a in range(0, int(lengths[e]) - window + 1, window)]
        self.zarr_path, self.T, self._store = str(zarr_path), int(window), None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self._store is None:
            self._store = _Store(self.zarr_path)
        ep, a = self.items[i]
        rgb, prev, first = self._store.read(ep, a, a + self.T)
        first[0] = True                          # zero state at the window's start: no stale previous action
        prev[0] = 0
        return dict(image=torch.from_numpy(np.ascontiguousarray(rgb)), prev_action=torch.from_numpy(prev),
                    is_first=torch.from_numpy(first), mask=torch.ones(self.T, dtype=torch.bool))


def drawercube_streams(zarr_path, batch_size=16, window=256, holdout_last=500, seed=0, holdout_episodes=32):
    """(train stream, holdout windows) for configs: the train set already batches itself."""
    return (EpisodeStreams(zarr_path, batch_size, window, holdout_last, seed),
            HoldoutWindows(zarr_path, window, holdout_last, holdout_episodes))
