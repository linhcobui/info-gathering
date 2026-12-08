"""Anchors for P_SMT stage 1: one item = (episode, t), uniform over 0 <= t <= length - 2 of the chosen episodes.

The whole SD3 cache (latents fp16 + raw actions) is held in RAM; a batch gathers each anchor's episode into a row of
`window` frames (frame 0 at index 0; frames past the episode end repeat its last frame and are masked by the model).
Statistics for the model (per-channel latent mean / std, action mean / std; binary actions untouched) come from the
training episodes only.
"""
import numpy as np
import torch
import zarr

from world_model.models.sd3fm.data import ActionNorm, episode_bounds, split_episodes


def parse_range(spec, n):
    """'6700:7200' -> np.arange(6700, 7200); '' / None -> empty."""
    if not spec:
        return np.zeros(0, np.int64)
    a, b = (int(v) for v in spec.split(":"))
    return np.arange(a, min(b, n))


class EpisodeAnchors:
    def __init__(self, cache, holdout_last=0, load_chunk=1 << 20, weight_key=None, action_key="action", reward_key="reward"):
        g = zarr.open_group(str(cache), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"{cache} is not complete")
        self.cache, self.attrs = str(cache), dict(g.attrs)
        self.ends = g["episode_ends"][:].astype(np.int64)
        self.starts, _ = episode_bounds(self.ends)
        self.lengths = self.ends - self.starts
        lat = g["latents"]
        self.latents = torch.empty(lat.shape, dtype=torch.float16)
        for s in range(0, lat.shape[0], load_chunk):
            self.latents[s:s + load_chunk] = torch.from_numpy(lat[s:s + load_chunk])
        self.action = torch.from_numpy(g[action_key][:].astype(np.float32))
        self.reward = torch.from_numpy(g[reward_key][:].astype(np.float32)) if reward_key in g else None   # e.g. reward_tilt (OGBar)
        # optional per-frame decoder-loss weight (e.g. privileged "hidden state matters here" frames, OGBar 2026-11-22)
        self.weight = torch.from_numpy(g[weight_key][:].astype(np.float32)) if weight_key else None
        self.train_episodes, self.val_episodes = split_episodes(len(self.ends), holdout_last)
        # whole longest episode, held-out ones included (cube-drawer k5: train max 357, held-out max 377; 2026-11-24)
        self.window = int(self.lengths.max())
        self.action_dim = self.action.shape[1]

    def stats(self, max_frames=2_000_000, seed=0):
        """Per-channel latent mean / std and action normalisation over the training episodes."""
        rows = np.concatenate([np.arange(self.starts[e], self.ends[e]) for e in self.train_episodes])
        if len(rows) > max_frames:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_frames, replace=False))
        lat = self.latents[torch.from_numpy(rows)].float()                     # (N, C, h, w)
        C = lat.shape[1]
        flat = lat.transpose(0, 1).reshape(C, -1)
        norm = ActionNorm.fit(self.action.numpy(), self.ends, self.train_episodes)
        return dict(lat_mean=flat.mean(1).tolist(), lat_std=flat.std(1).clamp(min=1e-6).tolist(),
                    act_mean=norm.mean.tolist(), act_std=norm.std.tolist())

    def anchors(self, episodes):
        """(episode, t) of every anchor in `episodes`: t = 0 .. length - 2."""
        ep = np.concatenate([np.full(self.lengths[e] - 1, e) for e in episodes])
        t = np.concatenate([np.arange(self.lengths[e] - 1) for e in episodes])
        return ep.astype(np.int64), t.astype(np.int64)

    def gather(self, ep, t, window=None):
        """-> dict(latents (B, W, C, h, w) fp16, action (B, W, A), length (B,), t (B,)[, reward (B, W)]) on CPU."""
        W = int(window or self.window)
        ep = np.asarray(ep, np.int64)
        L = self.lengths[ep]
        if (L > W).any():
            raise ValueError(f"episode longer than the window {W}")
        idx = self.starts[ep][:, None] + np.minimum(np.arange(W)[None], (L - 1)[:, None])
        idx = torch.from_numpy(idx)
        out = dict(latents=self.latents[idx], action=self.action[idx], length=torch.from_numpy(L),
                   t=torch.as_tensor(np.asarray(t, np.int64)))
        if self.reward is not None:
            out["reward"] = self.reward[idx]                                     # (B, W) per-frame ball reward
        if self.weight is not None:
            out["weight"] = self.weight[idx]                                     # (B, W) decoder-loss weight per frame
        return out

    def metadata(self):
        return dict(cache=self.cache, source=self.attrs.get("source"), n_episodes=len(self.ends),
                    train_episodes=[int(self.train_episodes[0]), int(self.train_episodes[-1])],
                    val_episodes=([int(self.val_episodes[0]), int(self.val_episodes[-1])]
                                  if len(self.val_episodes) else []),
                    window=self.window, max_length=int(self.lengths.max()), action_dim=self.action_dim)


class PhaseAnchors(EpisodeAnchors):
    """Frameskip k over ALL raw frames (user 2026-12-07: "you must get t=1, t=6 too and t=2, t=7"). Built from the
    full-frame SD3 cache (every raw frame): real episode e read at phase p in 0..k-1 is the pseudo-episode q = k*e + p
    with model steps j = raw frames p, p+k, p+2k, .. and step j's action = raw actions p+kj .. p+kj+k-1 concatenated
    (zeros past the episode end), reward = per-frame `success` of raw frame p+kj (from `store`). Phase 0 reproduces the
    k5 cache exactly (checked: latents, actions incl. zero-padded tails, reward). Holding out the last `holdout_last`
    REAL episodes holds out all of their phases; ranges given in real episodes map with `expand`.
    The raw latents (fp16) and actions sit in RAM (~10 GB for OGBar v5)."""

    def __init__(self, full_cache, k=5, holdout_last=0, store=None, reward_key="success", load_chunk=1 << 20):
        g = zarr.open_group(str(full_cache), mode="r")
        self.cache, self.attrs, self.k = str(full_cache), dict(g.attrs), int(k)
        re_ = g["episode_ends"][:].astype(np.int64)
        self.raw_starts, _ = episode_bounds(re_)
        self.raw_lengths = re_ - self.raw_starts
        self.n_real = len(re_)
        lat = g["latents"]
        self.latents = torch.empty(lat.shape, dtype=torch.float16)
        for s in range(0, lat.shape[0], load_chunk):
            self.latents[s:s + load_chunk] = torch.from_numpy(lat[s:s + load_chunk])
        self.raw_action = torch.from_numpy(g["action"][:].astype(np.float32))
        self.raw_action = torch.cat([self.raw_action, torch.zeros(1, self.raw_action.shape[1])])   # row N = zero pad
        self.raw_reward = None
        if store is not None:
            st = zarr.open_group(str(store), mode="r")
            if reward_key in st:
                self.raw_reward = torch.from_numpy(st[reward_key][:].astype(np.float32))
        q = np.arange(self.n_real * k); self.q_ep, self.q_phase = q // k, q % k
        self.lengths = -(-(self.raw_lengths[self.q_ep] - self.q_phase) // k)                      # ceil((L - p) / k)
        self.ends = np.cumsum(self.lengths); self.starts = self.ends - self.lengths
        self.weight = None
        tr, va = split_episodes(self.n_real, holdout_last)
        self.train_episodes, self.val_episodes = self.expand(tr), self.expand(va)
        self.window = int(self.lengths.max())
        self.action_dim = self.raw_action.shape[1] * k
        self.reward = self.raw_reward                     # not None <=> rewards available (trainer check)

    def expand(self, real_eps):
        """Real episode ids -> all their pseudo-episodes (every phase)."""
        real_eps = np.asarray(real_eps, np.int64)
        return (real_eps[:, None] * self.k + np.arange(self.k)[None]).ravel()

    def raw_index(self, q, j):
        """Raw frame index of step j of pseudo-episode q (arrays), clipped to the episode's last raw frame."""
        e, p = self.q_ep[q], self.q_phase[q]
        return self.raw_starts[e] + np.minimum(p + self.k * j, self.raw_lengths[e] - 1)

    def gather(self, ep, t, window=None):
        W = int(window or self.window)
        q = np.asarray(ep, np.int64); L = self.lengths[q]
        if (L > W).any():
            raise ValueError(f"episode longer than the window {W}")
        j = np.minimum(np.arange(W)[None], (L - 1)[:, None])                                    # (B, W) step index
        e, p = self.q_ep[q][:, None], self.q_phase[q][:, None]
        fr = torch.from_numpy(self.raw_starts[e] + p + self.k * j)
        ra = (p + self.k * j)[..., None] + np.arange(self.k)[None, None]                       # (B, W, k) in-episode
        ra = np.where(ra < self.raw_lengths[e][..., None], self.raw_starts[e][..., None] + ra, len(self.raw_action) - 1)
        out = dict(latents=self.latents[fr], action=self.raw_action[torch.from_numpy(ra)].reshape(len(q), W, -1),
                   length=torch.from_numpy(L), t=torch.as_tensor(np.asarray(t, np.int64)))
        if self.raw_reward is not None:
            out["reward"] = self.raw_reward[fr]
        return out

    def stats(self, max_frames=2_000_000, seed=0):
        """Latent mean / std over the training episodes' raw frames; action normalisation over their k-step actions
        (the per-dimension statistics of the concatenated action are the raw action's, tiled k times)."""
        real = np.unique(self.q_ep[self.train_episodes])
        rows = np.concatenate([np.arange(self.raw_starts[e], self.raw_starts[e] + self.raw_lengths[e]) for e in real])
        if len(rows) > max_frames:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_frames, replace=False))
        lat = self.latents[torch.from_numpy(rows)].float(); C = lat.shape[1]
        flat = lat.transpose(0, 1).reshape(C, -1)
        ends = self.raw_starts + self.raw_lengths
        norm = ActionNorm.fit(self.raw_action[:-1].numpy(), ends, real)
        return dict(lat_mean=flat.mean(1).tolist(), lat_std=flat.std(1).clamp(min=1e-6).tolist(),
                    act_mean=np.tile(norm.mean, self.k).tolist(), act_std=np.tile(norm.std, self.k).tolist())

    def metadata(self):
        return dict(cache=self.cache, frameskip=self.k, phases="all", n_real_episodes=self.n_real,
                    n_episodes=len(self.lengths), train_episodes=[int(self.train_episodes[0]), int(self.train_episodes[-1])],
                    val_episodes=([int(self.val_episodes[0]), int(self.val_episodes[-1])] if len(self.val_episodes) else []),
                    window=self.window, max_length=int(self.lengths.max()), action_dim=self.action_dim)
