"""Training windows over an SD3 latent cache (scripts/cache_sd3_latents.py), held entirely in RAM.

A window is n_history clean context frames followed by H future frames, all inside one episode, frameskip 1:
    latents  (T, 1, 16, 8, 8)  frames s .. s+T-1 (T = n_history + H; the 1 is the camera axis the model expects)
    actions  (T-1, A)          action[s .. s+T-2]; action[t] is taken at frame t and produces frame t+1, which is
                               the submodule's "incoming action" convention (training_loss prepends a zero)
Every start s with s + T <= episode end is one window; an epoch visits each window once.

Actions: binary stores (the shell game's lift bits) are used as they are; continuous ones (drawercube) are
standardised with the training episodes' mean and std, as the submodule does for its continuous action channels.
"""
from dataclasses import dataclass

import numpy as np
import torch
import zarr


def episode_bounds(episode_ends):
    ends = np.asarray(episode_ends, dtype=np.int64)
    return np.concatenate([[0], ends[:-1]]), ends


def split_episodes(n_episodes, holdout_last):
    """Train = the first n - holdout_last episodes, validation = the last holdout_last (each has its own seed)."""
    if not 0 <= holdout_last < n_episodes:
        raise ValueError(f"holdout_last must be in [0, {n_episodes})")
    ids = np.arange(n_episodes)
    return ids[:n_episodes - holdout_last], ids[n_episodes - holdout_last:]


def window_starts(episode_ends, episodes, length):
    """Global frame index of every window start of `length` frames inside the given episodes."""
    starts, ends = episode_bounds(episode_ends)
    out = [np.arange(starts[e], ends[e] - length + 1) for e in episodes]
    out = np.concatenate(out) if out else np.zeros(0, np.int64)
    return out.astype(np.int64)


@dataclass
class ActionNorm:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, action, episode_ends, episodes):
        """Identity for binary actions; otherwise mean/std over the frames of `episodes`."""
        a = np.asarray(action)
        if np.isin(a, (0, 1)).all():
            return cls(np.zeros(a.shape[1], np.float32), np.ones(a.shape[1], np.float32))
        starts, ends = episode_bounds(episode_ends)
        rows = np.concatenate([np.arange(starts[e], ends[e]) for e in episodes])
        sel = a[rows].astype(np.float64)
        return cls(sel.mean(0).astype(np.float32), np.maximum(sel.std(0), 1e-6).astype(np.float32))

    def to_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist())


class LatentWindows:
    """All latents and actions of one cache in RAM; batches are gathered by index (no DataLoader workers needed)."""

    def __init__(self, cache, n_history, horizon, holdout_last=0, load_chunk=1 << 20):
        g = zarr.open_group(str(cache), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"{cache} is not complete (attrs['complete'] is not true)")
        self.cache, self.attrs = str(cache), dict(g.attrs)
        self.n_history, self.horizon = int(n_history), int(horizon)
        self.length = self.n_history + self.horizon
        self.episode_ends = g["episode_ends"][:].astype(np.int64)
        n = int(self.episode_ends[-1])
        lat = g["latents"]
        self.latents = torch.empty(lat.shape, dtype=torch.float16)
        for s in range(0, n, load_chunk):
            self.latents[s:s + load_chunk] = torch.from_numpy(lat[s:s + load_chunk])
        action = g["action"][:]
        self.train_episodes, self.val_episodes = split_episodes(len(self.episode_ends), holdout_last)
        self.norm = ActionNorm.fit(action, self.episode_ends, self.train_episodes)
        self.actions = torch.from_numpy(((action.astype(np.float32) - self.norm.mean) / self.norm.std).astype(np.float32))
        self.action_dim = self.actions.shape[1]
        self.latent_shape = tuple(self.latents.shape[1:])
        self.train_starts = window_starts(self.episode_ends, self.train_episodes, self.length)
        self.val_starts = window_starts(self.episode_ends, self.val_episodes, self.length)

    def gather(self, starts):
        """starts (B,) global frame indices -> latents (B, T, 1, C, h, w) float32, actions (B, T-1, A) float32."""
        starts = torch.as_tensor(np.asarray(starts), dtype=torch.long)
        idx = starts[:, None] + torch.arange(self.length)
        z = self.latents[idx].float().unsqueeze(2)
        a = self.actions[idx[:, :-1]]
        return z, a

    def metadata(self):
        return dict(cache=self.cache, source=self.attrs.get("source"), vae=self.attrs.get("vae"),
                    vae_revision=self.attrs.get("vae_revision"), n_episodes=len(self.episode_ends),
                    train_episodes=[int(self.train_episodes[0]), int(self.train_episodes[-1])],
                    val_episodes=([int(self.val_episodes[0]), int(self.val_episodes[-1])] if len(self.val_episodes) else []),
                    train_windows=len(self.train_starts), val_windows=len(self.val_starts),
                    action_norm=self.norm.to_dict(), latent_shape=list(self.latent_shape))
