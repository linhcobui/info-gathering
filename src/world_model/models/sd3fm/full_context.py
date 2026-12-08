"""Full-context SD3-latent flow world model: every target chunk sees its episode's whole real past.

The network is the submodule's `model.WorldModel` (adaptive_wm IsaacLab_wm) with **temporal RoPE**, weights used as
they are; only its temporal attention is run here with a block mask (PyTorch flex attention) so that one sequence can
hold an episode's clean frames and the noisy copies of several target chunks at once.

Slots. A packed row holds one or more episode *segments*; each slot is one frame:
    clean slot (kind 1)  real latent, noise level tau = 1, frame index pos
    noisy slot (kind 2)  a target frame of a chunk starting at frame `start`; latent noised to its own tau
    pad slot   (kind 0)  nothing
Temporal attention (per token position, as in WorldModel) may look from query q to key k iff they are in the same
episode segment and
    clean q -> clean k with pos_k <= pos_q                     (ordinary causal over the real frames)
    noisy q -> clean k with pos_k <  start_q                   (the chunk's whole real past)
    noisy q -> noisy k of the same chunk with pos_k <= pos_q    (diffusion forcing inside the chunk)
    pad q   -> itself                                           (keeps every row non-empty)
So each chunk computes exactly what a separate window [real frames 0 .. start-1 | its 16 noisy frames] would: clean
slots only ever attend to earlier clean slots.

Positions. `norm_before_rope=True` (default for new runs): per-head QK RMS-norm first, then RoPE in fp32, so the
attention logit q_i . k_j depends on the frame indices only through i - j; the frame index counted from the start of
the recorded episode carries no information (tests: shifting every pos by a constant leaves the output unchanged).
`norm_before_rope=False` is the submodule WorldModel's order (RoPE, then the RMS-norm with its learned per-dimension
gain), which lets the absolute frame index leak into the logits; kept only to load sg3_sd3fm_full_s0.
Spatial attention, the action / noise-level conditioning and the output head are WorldModel's own.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from world_model.encoders.sd3_vae import import_adaptive_wm

import_adaptive_wm()
from model import ModelConfig, WorldModel, rope_1d, rope_mix, sinusoidal  # noqa: E402

PAD, CLEAN, NOISY = 0, 1, 2
_flex = torch.compile(flex_attention, dynamic=False)


def block_mask_for(kind, pos, start, seg, n_tokens):
    """BlockMask over (rows * n_tokens) temporal sequences of length S; row r's token streams share its slots."""
    R, S = kind.shape

    def mask_mod(b, h, q, k):
        r = b // n_tokens
        kq, kk = kind[r, q], kind[r, k]
        same = seg[r, q] == seg[r, k]
        pq, pk = pos[r, q], pos[r, k]
        clean_clean = (kq == CLEAN) & (kk == CLEAN) & (pk <= pq)
        noisy_clean = (kq == NOISY) & (kk == CLEAN) & (pk < start[r, q])
        noisy_noisy = (kq == NOISY) & (kk == NOISY) & (start[r, k] == start[r, q]) & (pk <= pq)
        return (same & (clean_clean | noisy_clean | noisy_noisy)) | ((kq == PAD) & (q == k))

    return create_block_mask(mask_mod, B=R * n_tokens, H=None, Q_LEN=S, KV_LEN=S, device=kind.device,
                             _compile=True)


class FullContextWM(nn.Module):
    def __init__(self, config: ModelConfig, max_pos=4096, norm_before_rope=True):
        super().__init__()
        self.norm_before_rope = bool(norm_before_rope)
        if not config.temporal_rope:
            raise ValueError("FullContextWM needs temporal_rope=True (relative frame positions)")
        if config.cameras != 1 or config.condition != "additive" or config.spatial_rope:
            raise ValueError("FullContextWM supports one camera, additive conditioning, no spatial RoPE")
        self.wm = WorldModel(config)
        self.config = config
        cos, sin = rope_1d(max_pos, config.width // config.heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.n_tokens = self.wm.patches + 1                                   # image patches + the state token

    def _temporal(self, att, y, pos, block_mask):
        B, T, d = y.shape
        H = att.heads
        q, k, v = att.qkv(y).reshape(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4).unbind(0)
        p = pos.repeat_interleave(self.n_tokens, 0)                          # (R * n_tokens, S)
        cos, sin = self.rope_cos[p][:, None], self.rope_sin[p][:, None]
        if self.norm_before_rope:                                            # relative only: QK norm, then RoPE (fp32)
            q, k = (rope_mix(n(x).float(), cos, sin).to(v.dtype) for n, x in ((att.qnorm, q), (att.knorm, k)))
        else:                                                                # as WorldModel: RoPE, then QK norm
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            q, k = rope_mix(q, cos, sin), rope_mix(k, cos, sin)
            q, k = att.qnorm(q).to(v.dtype), att.knorm(k).to(v.dtype)
        o = _flex(q, k, v, block_mask=block_mask)
        return att.proj(o.transpose(1, 2).reshape(B, T, d))

    def forward(self, latents, actions, tau, pos, block_mask):
        """latents (R, S, C, h, w) (noisy slots already noised), actions (R, S, A) incoming, tau (R, S),
        pos (R, S) frame index -> x-prediction (R, S, C, h, w) for every slot."""
        wm = self.wm
        R, S = latents.shape[:2]
        patches = wm.patchify(latents[:, :, None])                            # (R, S, 1, P, p*p*C)
        x = wm.image_in[0](patches[:, :, 0]) + wm.view_embedding[0] + wm.position
        state = wm.state_in(latents.new_zeros(R, S, wm.config.state_dim)).unsqueeze(2)
        cond = wm.action_in(actions) + wm.noise_in(sinusoidal(tau * 1000, wm.config.width))
        x = torch.cat([x, state], dim=2) + cond.unsqueeze(2)
        for blk in wm.blocks:
            b, t, n, d = x.shape
            x = x + blk.spatial(blk.norms[0](x).reshape(b * t, n, d)).reshape(b, t, n, d)
            y = blk.norms[1](x).transpose(1, 2).reshape(b * n, t, d)
            x = x + self._temporal(blk.temporal, y, pos, block_mask).reshape(b, n, t, d).transpose(1, 2)
            a, gate = blk.ff_in(blk.norms[2](x)).chunk(2, -1)
            x = x + blk.ff_out(a * F.silu(gate))
        x = wm.norm(x)
        out = wm.image_out[0](x[:, :, :wm.patches])
        return wm.unpatchify(out[:, :, None])[:, :, 0]
