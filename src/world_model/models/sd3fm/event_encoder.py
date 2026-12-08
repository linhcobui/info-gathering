"""P_txt memory for the SD3 flow world model: a bidirectional encoder f_z over the ordered event log, whose output
token conditions the WM through AdaLN (docs/ABLATIONS.md §3a; user design 2026-11-12).

    events e_1..e_N  (class ids 1..K of the frozen schema, in write order; 0 = padding)
    u_i   = W_e onehot(e_i)                      one learned 512-d embedding per class
    seq   = [q, u_1, ..., u_N]                   q = learned output token
    2 x pre-RMSNorm transformer blocks, no causal mask, padded events masked out of the keys,
        width 512, 4 heads (dim 128), QK-RMSNorm then RoPE on EVENT ORDER (event i -> position i-1; q unrotated),
        MLP ratio 2 (GELU), dropout 0.1 on attention weights and on each residual branch
    z_hat = RMSNorm(seq_out[0])  in R^512        -> MemoryAdaLNWM(memory_dim=512)

No timestamps reach the encoder: only which events were written and in what order. An empty log leaves only q, so
z_hat is a learned constant. The caller must pass only events written at or before the last context frame.

P_key-frames (key_frames=True, user 2026-11-13): token i = u_i + FrameEnc(x_{tau_i}), where x_{tau_i} is the SD3 latent
(16 x 8 x 8) of the frame at which event i was written (strictly the firing frame), and FrameEnc is a small CNN:
    Conv 3x3 s2 (16 -> 64, 8x8 -> 4x4), SiLU, Conv 3x3 s2 (64 -> 128, 4x4 -> 2x2), SiLU, flatten (512), Linear 512 -> 512
Everything else (sequence, RoPE on order, encoder, AdaLN) is identical to P_txt. frames=None gives P_txt exactly.
"""
import torch
from torch import nn
from torch.nn import functional as F

from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM


def rope(x, pos, base=10000.0):
    """x (B, H, L, D) rotated by integer positions pos (L,) in fp32; pairs (i, i + D/2)."""
    d = x.shape[-1] // 2
    freq = base ** (-torch.arange(d, device=x.device, dtype=torch.float32) / d)
    ang = pos.float()[:, None] * freq[None]                                   # (L, d)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x.float()[..., :d], x.float()[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, width, heads, mlp_ratio, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.qn, self.kn = nn.RMSNorm(width // heads), nn.RMSNorm(width // heads)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pos, key_mask):
        b, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, l, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rope(self.qn(q), pos), rope(self.kn(k), pos)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, l, d)))
        return x + self.drop(self.mlp(self.n2(x)))


class FrameEnc(nn.Module):
    """SD3 latent (C, 8, 8) -> width; coarse (2 x 2) but keeps where things are."""

    def __init__(self, channels=16, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, 64, 3, 2, 1), nn.SiLU(), nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(128 * 2 * 2, width))

    def forward(self, x):
        """x (..., C, 8, 8) -> (..., width)."""
        lead = x.shape[:-3]
        return self.net(x.reshape(-1, *x.shape[-3:])).reshape(*lead, -1)


class EventLogEncoder(nn.Module):
    def __init__(self, n_classes, width=512, depth=2, heads=4, mlp_ratio=2, dropout=0.1, key_frames=False,
                 latent_channels=16):
        super().__init__()
        self.embed = nn.Embedding(n_classes + 1, width, padding_idx=0)       # row c = W_e onehot(c); 0 = pad
        self.frame_enc = FrameEnc(latent_channels, width) if key_frames else None
        self.out_token = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = nn.ModuleList([Block(width, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.width = width

    def forward(self, events, mask, frames=None):
        """events (B, N) long class ids (0 = pad), mask (B, N) bool (True = real event), frames (B, N, C, 8, 8) the
        latent at each event's write frame (key-frames only; padded entries are ignored) -> z_hat (B, width)."""
        b, n = events.shape
        tok = self.embed(events)
        if frames is not None:
            if self.frame_enc is None:
                raise ValueError("frames given but the encoder was built without key_frames")
            tok = tok + self.frame_enc(frames.to(tok.dtype)) * mask[..., None]
        x = torch.cat([self.out_token.expand(b, 1, -1), tok], 1)
        pos = torch.cat([torch.zeros(1, device=events.device, dtype=torch.long),
                         torch.arange(n, device=events.device)])               # q: 0 (unrotated); event i: i-1
        key_mask = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=events.device), mask], 1)
        for blk in self.blocks:
            x = blk(x, pos, key_mask)
        return self.norm(x[:, 0])


class EventLogAdaLNWM(nn.Module):
    """MemoryAdaLNWM + EventLogEncoder, trained together. forward(latents, states, actions, noise_levels,
    events=None, mask=None); with events None the WM runs without memory (= WorldModel)."""

    def __init__(self, config, n_classes, memory_dim=512, **encoder_kw):
        super().__init__()
        self.encoder = EventLogEncoder(n_classes, width=memory_dim, latent_channels=config.latent_channels, **encoder_kw)
        self.wm = MemoryAdaLNWM(config, memory_dim)

    def forward(self, latents, states, incoming_actions, noise_levels, events=None, mask=None, frames=None):
        memory = None if events is None else self.encoder(events, mask, frames)
        return self.wm(latents, states, incoming_actions, noise_levels, memory=memory)


class EventLogs:
    """Premade event lists (e.g. a student's `events_all.npz`: frame, cls, ep_ptr) aligned to a latent cache.

    gather(starts, n_history) gives, for each training window, every event written at or before the window's LAST
    CONTEXT FRAME (start + n_history - 1), in write order, padded to n_max: (events (B, n_max) long, mask (B, n_max)
    bool). Events written at a target frame or later are never included (no leak)."""

    def __init__(self, path, episode_ends, n_max=None):
        import numpy as np
        d = np.load(path)
        frame, cls, ptr = d["frame"].astype(np.int64), d["cls"].astype(np.int64), d["ep_ptr"].astype(np.int64)
        ends = np.asarray(episode_ends, np.int64)
        starts = np.concatenate([[0], ends[:-1]])
        if len(ptr) != len(ends) + 1:
            raise ValueError(f"{path}: {len(ptr) - 1} episodes, cache has {len(ends)}")
        lengths = np.diff(ptr)
        self.n_max = int(n_max or lengths.max())
        if lengths.max() > self.n_max:
            raise ValueError(f"an episode has {lengths.max()} events > n_max {self.n_max}")
        self.n_classes = int(cls.max()) if len(cls) else 0
        table = np.zeros((len(ends), self.n_max), np.int64)
        gframe = np.zeros((len(ends), self.n_max), np.int64)                 # global frame index of each event
        count = np.zeros(int(ends[-1]), np.int16)
        ep_of = np.zeros(int(ends[-1]), np.int32)
        for e in range(len(ends)):
            f, c = frame[ptr[e]:ptr[e + 1]], cls[ptr[e]:ptr[e + 1]]
            if len(f) and (np.any(np.diff(f) < 0) or f[-1] >= ends[e] - starts[e]):
                raise ValueError(f"episode {e}: event frames must be sorted and inside the episode")
            table[e, :len(c)] = c
            gframe[e, :len(f)] = starts[e] + f
            count[starts[e]:ends[e]] = np.searchsorted(f, np.arange(ends[e] - starts[e]), side="right")
            ep_of[starts[e]:ends[e]] = e
        self.table, self.count, self.ep_of = torch.from_numpy(table), torch.from_numpy(count), torch.from_numpy(ep_of)
        self.gframe = torch.from_numpy(gframe)
        self.lengths = lengths
        self.latents = None                                                    # set by attach_latents (key frames)

    def attach_latents(self, latents):
        """Key frames: latents (N_frames, C, h, w) of the same cache (global frame index), e.g. LatentWindows.latents.
        gather() then also returns each event's latent at its write frame."""
        self.latents = latents

    def rows(self, starts, n_history):
        """Recurrent student: global event rows (index into the npz's events) of each window's log, padded rows = 0
        -> rows (B, n_max) long, mask (B, n_max) bool."""
        import numpy as np
        last = torch.as_tensor(np.asarray(starts), dtype=torch.long) + (n_history - 1)
        n = self.count[last].long()
        mask = torch.arange(self.n_max)[None] < n[:, None]
        ptr = torch.from_numpy(np.r_[0, np.cumsum(self.lengths)]).long()
        return (ptr[self.ep_of[last].long()][:, None] + torch.arange(self.n_max)[None]) * mask, mask

    def gather(self, starts, n_history):
        """-> events (B, n_max), mask (B, n_max)[, frames (B, n_max, C, h, w) float32 if latents are attached]."""
        import numpy as np
        last = torch.as_tensor(np.asarray(starts), dtype=torch.long) + (n_history - 1)
        n = self.count[last].long()
        mask = torch.arange(self.n_max)[None] < n[:, None]
        ep = self.ep_of[last].long()
        if self.latents is None:
            return self.table[ep] * mask, mask
        g = self.gframe[ep] * mask                                             # padded -> frame 0 (masked anyway)
        assert bool((g[mask] <= last.repeat_interleave(mask.sum(1))).all()), "key frame after the last context frame"
        return self.table[ep] * mask, mask, self.latents[g].float() * mask[..., None, None, None]
