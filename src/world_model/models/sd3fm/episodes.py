"""Whole-episode batches for the full-context SD3 world model (full_context.FullContextWM).

A training step takes chunks until they hold chunks_per_step x chunk target frames (128 x 16 = 2,048, the same as the
8-frame runs' 128 windows x 16 targets; an episode's last chunk can be shorter, so a step may hold a few more chunks). Each episode drawn gets a random grid offset o in 1..chunk, so its chunks
start at o, o + chunk, ... (the last one may be shorter); frame 0 is never a target, so every chunk has at least one
real frame before it. Chunks are drawn without replacement from the pooled chunks of
    episodes_per_step > 0: that many episodes, more only if they hold fewer than 2,048 frames (drawercube: 4 ->
                           4 episodes x ~32 chunks), or
    episodes_per_step = 0: as many episodes as it takes to reach chunks_per_step (3-cup: ~36 short episodes).
An episode with selected chunks becomes one segment: its clean frames 0 .. (last selected start - 1), then the noisy
copies of its selected chunks. Segments are packed first-fit into rows of `cap` slots (cap = the smallest multiple of
`bucket` that holds the longest segment, at least `min_cap`), rows into micro-batches of rows_per_mb = max(1,
slots_per_mb // cap) rows (empty rows padded), so shapes come from a short list and torch.compile reuses them.
"""
import numpy as np
import torch
import zarr

from .data import ActionNorm, split_episodes
from .full_context import CLEAN, NOISY, PAD


class EpisodeStore:
    """An SD3 latent cache (scripts/cache_sd3_latents.py) in RAM, with standardised actions."""

    def __init__(self, cache, holdout_last=0, load_chunk=1 << 20):
        g = zarr.open_group(str(cache), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"{cache} is not complete")
        self.cache, self.attrs = str(cache), dict(g.attrs)
        self.ends = g["episode_ends"][:].astype(np.int64)
        self.starts = np.concatenate([[0], self.ends[:-1]])
        self.lengths = self.ends - self.starts
        lat = g["latents"]
        self.latents = torch.empty(lat.shape, dtype=torch.float16)
        for s in range(0, lat.shape[0], load_chunk):
            self.latents[s:s + load_chunk] = torch.from_numpy(lat[s:s + load_chunk])
        action = g["action"][:]
        self.train_episodes, self.val_episodes = split_episodes(len(self.ends), holdout_last)
        self.norm = ActionNorm.fit(action, self.ends, self.train_episodes)
        a = torch.from_numpy(((action.astype(np.float32) - self.norm.mean) / self.norm.std).astype(np.float32))
        # incoming action of frame t = action[t - 1]; zero at each episode's first frame
        self.incoming = torch.zeros_like(a)
        self.incoming[1:] = a[:-1]
        self.incoming[torch.from_numpy(self.starts)] = 0
        self.action_dim = a.shape[1]
        self.latent_shape = tuple(self.latents.shape[1:])

    def metadata(self):
        return dict(cache=self.cache, source=self.attrs.get("source"), vae=self.attrs.get("vae"),
                    vae_revision=self.attrs.get("vae_revision"), n_episodes=len(self.ends),
                    train_episodes=[int(self.train_episodes[0]), int(self.train_episodes[-1])],
                    val_episodes=([int(self.val_episodes[0]), int(self.val_episodes[-1])]
                                  if len(self.val_episodes) else []),
                    max_episode_length=int(self.lengths.max()), action_norm=self.norm.to_dict(),
                    latent_shape=list(self.latent_shape))


def segment(store, ep, chunk_starts, chunk):
    """Slots of one episode segment: (global frame index, kind, pos, chunk start)."""
    L = int(store.lengths[ep])
    starts = sorted(int(s) for s in chunk_starts)
    n_clean = starts[-1]
    pos = [np.arange(n_clean)]
    kind = [np.full(n_clean, CLEAN)]
    st = [np.full(n_clean, -1)]
    for s in starts:
        f = np.arange(s, min(s + chunk, L))
        pos.append(f)
        kind.append(np.full(len(f), NOISY))
        st.append(np.full(len(f), s))
    pos = np.concatenate(pos)
    return dict(frame=store.starts[ep] + pos, kind=np.concatenate(kind), pos=pos, start=np.concatenate(st))


def pack(store, segments, bucket=512, min_cap=512, slots_per_mb=4096):
    """First-fit pack segments into rows, rows into micro-batches. Returns a list of micro-batch dicts (CPU)."""
    longest = max(len(s["pos"]) for s in segments)
    cap = max(min_cap, -(-longest // bucket) * bucket)
    rows = []                                                                    # list of (used, [segments])
    for sg in sorted(segments, key=lambda s: -len(s["pos"])):
        for row in rows:
            if row[0] + len(sg["pos"]) <= cap:
                row[1].append(sg)
                row[0] += len(sg["pos"])
                break
        else:
            rows.append([len(sg["pos"]), [sg]])
    per_mb = max(1, slots_per_mb // cap)
    mbs = []
    for i in range(0, len(rows), per_mb):
        group = rows[i:i + per_mb]
        R = per_mb
        frame = np.zeros((R, cap), np.int64)
        kind = np.full((R, cap), PAD, np.int64)
        pos = np.zeros((R, cap), np.int64)
        start = np.full((R, cap), -1, np.int64)
        seg = np.full((R, cap), -1, np.int64)
        for r, (_, sgs) in enumerate(group):
            o = 0
            for j, sg in enumerate(sgs):
                n = len(sg["pos"])
                frame[r, o:o + n], kind[r, o:o + n] = sg["frame"], sg["kind"]
                pos[r, o:o + n], start[r, o:o + n], seg[r, o:o + n] = sg["pos"], sg["start"], j
                o += n
        ft = torch.from_numpy(frame)
        valid = torch.from_numpy(kind != PAD)
        lat = store.latents[ft].float() * valid[..., None, None, None]
        act = store.incoming[ft] * valid[..., None]
        mbs.append(dict(latents=lat, actions=act, kind=torch.from_numpy(kind), pos=torch.from_numpy(pos),
                        start=torch.from_numpy(start), seg=torch.from_numpy(seg)))
    return mbs


class ChunkSampler:
    """Draws training steps: lists of segments with chunks_per_step target chunks in all."""

    def __init__(self, store, episodes, chunk=16, chunks_per_step=128, episodes_per_step=0, seed=0):
        self.store, self.episodes, self.chunk = store, np.asarray(episodes), int(chunk)
        self.n_chunks, self.n_eps = int(chunks_per_step), int(episodes_per_step)
        self.rng = np.random.default_rng(seed)
        self._order, self._i = self.rng.permutation(self.episodes), 0

    def _next_episode(self):
        if self._i == len(self._order):
            self._order, self._i = self.rng.permutation(self.episodes), 0
        self._i += 1
        return int(self._order[self._i - 1])

    def step(self):
        """Chunks adding up to chunks_per_step x chunk target frames (the last chunk of an episode can be shorter,
        so the count of chunks varies a little; the target frames per step do not: 2,048 to 2,048 + chunk - 1)."""
        target = self.n_chunks * self.chunk
        pool, eps, frames = [], 0, 0
        while True:
            ep = self._next_episode()
            L = int(self.store.lengths[ep])
            o = int(self.rng.integers(1, self.chunk + 1))
            new = [(ep, s, min(self.chunk, L - s)) for s in range(o, L, self.chunk)]
            pool += new
            eps += 1
            frames += sum(n for _, _, n in new)
            if (self.n_eps and eps >= self.n_eps and frames >= target) or (not self.n_eps and frames >= target):
                break
        by_ep, got = {}, 0
        for i in self.rng.permutation(len(pool)):
            e, s, n = pool[i]
            by_ep.setdefault(e, []).append(s)
            got += n
            if got >= target:
                break
        return [segment(self.store, e, ss, self.chunk) for e, ss in by_ep.items()]
