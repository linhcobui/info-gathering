"""SD3-latent flow world model that reads a variable-length event log through spatial attention.

The network is the submodule's `model.WorldModel` (adaptive_wm IsaacLab_wm, temporal RoPE), weights used as they are.
Only the spatial attention changes: in every block, each frame's 17 tokens (16 patches + the state token) attend to
themselves **and** to N memory tokens. Memory tokens are keys/values only: no query, no output is read from them,
and they take no part in temporal attention.

Memory of one window = the event log as of the last context frame (every event written at or before it). Nothing
is written inside the 16 target frames, so one memory set serves the whole window. Event i becomes one token

    m_i = E_type(c_i) + sum_k E_k(arg_ik) + E_order(i)                      (i = 0, 1, ... in write order)

No time embedding: the order of the log is the only temporal information (user, 2026-11-11). Logs are padded to the
longest in the batch and masked. A window with an empty log still attends to its own 17 tokens, so nothing breaks.
`n_registers > 0` adds that many learned always-visible tokens (arm R uses registers only, so every arm gets extra
spatial tokens).

Batch format of `memory`: dict(type (B, N) long, args (B, N, A) long, mask (B, N) bool, True = a real event).
Argument value 0 means "argument absent"; real values are 1..size.
"""
import torch
from torch import nn
from torch.nn import functional as F

from world_model.encoders.sd3_vae import import_adaptive_wm

import_adaptive_wm()
from model import ModelConfig, WorldModel, sinusoidal  # noqa: E402


class EventMemoryWM(nn.Module):
    def __init__(self, config: ModelConfig, n_types=0, arg_sizes=(), max_events=64, n_registers=0):
        super().__init__()
        if not config.temporal_rope:
            raise ValueError("EventMemoryWM uses temporal RoPE (default for new runs since 2026-11-11)")
        if config.cameras != 1 or config.condition != "additive" or config.spatial_rope:
            raise ValueError("EventMemoryWM supports one camera, additive conditioning, no spatial RoPE")
        self.wm = WorldModel(config)
        self.config = config
        d = config.width
        self.type_emb = nn.Embedding(n_types, d) if n_types else None
        self.arg_emb = nn.ModuleList([nn.Embedding(s + 1, d) for s in arg_sizes])
        self.order_emb = nn.Embedding(max_events, d) if n_types else None
        self.max_events = max_events
        self.registers = nn.Parameter(torch.randn(n_registers, d) * 0.02) if n_registers else None
        for e in [self.type_emb, self.order_emb, *self.arg_emb]:
            if e is not None:
                nn.init.normal_(e.weight, std=0.02)

    def memory_tokens(self, memory, batch, device, dtype):
        """-> tokens (B, M, d), visible (B, M) bool; M = registers + events (0 if neither)."""
        toks, vis = [], []
        if self.registers is not None:
            toks.append(self.registers[None].expand(batch, -1, -1).to(dtype))
            vis.append(torch.ones(batch, self.registers.shape[0], dtype=torch.bool, device=device))
        if memory is not None and memory["type"].shape[1] > 0:
            ty, mask = memory["type"], memory["mask"]
            n = ty.shape[1]
            if n > self.max_events:
                raise ValueError(f"log of {n} events exceeds max_events {self.max_events}")
            m = self.type_emb(ty) + self.order_emb(torch.arange(n, device=device))[None]
            for k, emb in enumerate(self.arg_emb):
                m = m + emb(memory["args"][..., k])
            toks.append(m.to(dtype))
            vis.append(mask.bool())
        if not toks:
            return None, None
        return torch.cat(toks, 1), torch.cat(vis, 1)

    def _spatial(self, att, y, mem, vis):
        """att: the block's spatial Attention; y (b*t, n, d) normed frame tokens; mem (b*t, M, d) normed memory."""
        B, n, d = y.shape
        H = att.heads
        if mem is None:
            return att(y)
        z = torch.cat([y, mem], 1)
        q, k, v = att.qkv(z).reshape(B, z.shape[1], 3, H, d // H).permute(2, 0, 3, 1, 4).unbind(0)
        q = q[:, :, :n]                                                     # memory tokens are keys/values only
        allowed = torch.cat([torch.ones(B, n, dtype=torch.bool, device=y.device), vis], 1)[:, None, None, :]
        o = F.scaled_dot_product_attention(att.qnorm(q), att.knorm(k), v, attn_mask=allowed)
        return att.proj(o.transpose(1, 2).reshape(B, n, d))

    def forward(self, latents, states, incoming_actions, noise_levels, memory=None):
        """Same inputs/outputs as WorldModel.forward ([B,T,1,C,H,W], [B,T,Q], [B,T,A], [B,T] -> x or v, state),
        plus `memory` (see module docstring). With no memory and no registers it equals WorldModel exactly."""
        wm = self.wm
        b, t = latents.shape[:2]
        patches = wm.patchify(latents)
        x = wm.image_in[0](patches[:, :, 0]) + wm.view_embedding[0] + wm.position
        state = wm.state_in(states).unsqueeze(2)
        cond = wm.action_in(incoming_actions) + wm.noise_in(sinusoidal(noise_levels * 1000, wm.config.width))
        x = torch.cat([x, state], dim=2) + cond.unsqueeze(2)
        mem, vis = self.memory_tokens(memory, b, x.device, x.dtype)
        for blk in wm.blocks:
            _, _, n, d = x.shape
            if mem is not None:
                m = blk.norms[0](mem)                                      # the block's own pre-norm
                m = m[:, None].expand(b, t, -1, -1).reshape(b * t, -1, d)
                v = vis[:, None].expand(b, t, -1).reshape(b * t, -1)
            else:
                m = v = None
            x = x + self._spatial(blk.spatial, blk.norms[0](x).reshape(b * t, n, d), m, v).reshape(b, t, n, d)
            y = blk.norms[1](x).transpose(1, 2).reshape(b * n, t, d)
            x = x + blk.temporal(y, causal=True).reshape(b, n, t, d).transpose(1, 2)
            a, gate = blk.ff_in(blk.norms[2](x)).chunk(2, -1)
            x = x + blk.ff_out(a * F.silu(gate))
        x = wm.norm(x)
        images = wm.image_out[0](x[:, :, :wm.patches]).unsqueeze(2)
        return wm.unpatchify(images), wm.state_out(x[:, :, -1])
