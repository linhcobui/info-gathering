"""SD3-latent flow world model with a memory vector injected by AdaLN-Zero in every block.

The network is the submodule's `model.WorldModel` (adaptive_wm IsaacLab_wm), weights used as they are. Action and
noise level stay additive at the input, exactly as in WorldModel. Memory is new: one vector per frame,
m_j in R^memory_dim (memory_dim is a hyperparameter; what fills it is the caller's business, e.g. a belief state).

    c_j = MLP(m_j)                                  Linear(memory_dim -> width), SiLU, Linear(width -> width)
    per block: [b_s, g_s, a_s, b_t, g_t, a_t, b_f, g_f, a_f] = Linear(SiLU(c_j)) -> 9 x width   (zero-initialised)
    for each sub-layer f in (spatial attention, temporal attention, MLP), with its own (b, g, a):
        h = RMSNorm(x) * (1 + g) + b
        x = x + (1 + a) * f(h)

Every token of frame j gets frame j's (b, g, a). The modulation layer starts at zero, so b = g = a = 0 and the model
is exactly WorldModel (warm-start from any trained SD3-FM checkpoint with `load_world_model`). The gate is 1 + a,
not DiT's a, so a zero start keeps the pretrained blocks on instead of switching them off.

memory=None skips the modulation: the output is WorldModel's, bit for bit. Memory of shape (B, D) is broadcast to
all frames; (B, T, D) gives each frame its own. Causality is unchanged (temporal attention stays causal), but the
caller must build m_j only from frames before the target chunk, or the memory can carry the answer.

flow_matching.training_loss / rollout call model(latents, states, actions, noise_levels); bind the memory with
functools.partial(model, memory=m).
"""
import torch
from torch import nn
from torch.nn import functional as F

from world_model.encoders.sd3_vae import import_adaptive_wm

import_adaptive_wm()
from model import ModelConfig, WorldModel, sinusoidal  # noqa: E402

N_MOD = 9                                                                   # (shift, scale, gate) x 3 sub-layers


class MemoryAdaLNWM(nn.Module):
    def __init__(self, config: ModelConfig, memory_dim: int):
        super().__init__()
        if config.cameras != 1 or config.condition != "additive":
            raise ValueError("MemoryAdaLNWM supports one camera and additive action / noise conditioning")
        if memory_dim < 1:
            raise ValueError("memory_dim must be positive")
        self.wm = WorldModel(config)
        self.config = config
        self.memory_dim = int(memory_dim)
        d = config.width
        self.memory_in = nn.Sequential(nn.Linear(memory_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.modulation = nn.ModuleList([nn.Linear(d, N_MOD * d) for _ in range(config.depth)])
        for m in self.modulation:                                          # adaLN-Zero: start as WorldModel
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def load_world_model(self, state_dict, strict=True):
        """Load a plain WorldModel state dict (e.g. final_ema.pt['ema']); memory layers keep their init."""
        sd = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
        return self.wm.load_state_dict(sd, strict=strict)

    def _modulation(self, memory, b, t):
        """-> list over blocks of 9 tensors (b, t, 1, width), or None."""
        if memory is None:
            return None
        if memory.shape[-1] != self.memory_dim:
            raise ValueError(f"memory last dim {memory.shape[-1]} != memory_dim {self.memory_dim}")
        if memory.dim() == 2:
            memory = memory[:, None].expand(b, t, -1)
        if memory.shape[:2] != (b, t):
            raise ValueError(f"memory must be (B, D) or (B, T, D) with B, T = {b}, {t}; got {tuple(memory.shape)}")
        c = F.silu(self.memory_in(memory))
        return [m(c).unsqueeze(2).chunk(N_MOD, -1) for m in self.modulation]

    def forward(self, latents, states, incoming_actions, noise_levels, memory=None):
        """Same inputs/outputs as WorldModel.forward ([B,T,1,C,H,W], [B,T,Q], [B,T,A], [B,T] -> x or v, state),
        plus memory (B, memory_dim) or (B, T, memory_dim)."""
        wm, cfg = self.wm, self.config
        b, t = latents.shape[:2]
        x = wm.image_in[0](wm.patchify(latents)[:, :, 0]) + wm.view_embedding[0]
        if not cfg.spatial_rope:
            x = x + wm.position
        state = wm.state_in(states).unsqueeze(2)
        cond = wm.action_in(incoming_actions) + wm.noise_in(sinusoidal(noise_levels * 1000, cfg.width))
        x = torch.cat([x, state], dim=2) + cond.unsqueeze(2)
        if not cfg.temporal_rope:
            x = x + sinusoidal(torch.arange(t, device=x.device), cfg.width)[None, :, None]
        mods = self._modulation(memory, b, t)
        for i, blk in enumerate(wm.blocks):
            _, _, n, d = x.shape
            if mods is None:
                x = blk(x)
                continue
            bs, gs, as_, bt, gt, at, bf, gf, af = mods[i]
            h = blk.norms[0](x) * (1 + gs) + bs
            x = x + (1 + as_) * blk.spatial(h.reshape(b * t, n, d)).reshape(b, t, n, d)
            h = (blk.norms[1](x) * (1 + gt) + bt).transpose(1, 2).reshape(b * n, t, d)
            x = x + (1 + at) * blk.temporal(h, causal=True).reshape(b, n, t, d).transpose(1, 2)
            a, gate = blk.ff_in(blk.norms[2](x) * (1 + gf) + bf).chunk(2, -1)
            x = x + (1 + af) * blk.ff_out(a * F.silu(gate))
        x = wm.norm(x)
        images = wm.image_out[0](x[:, :, :wm.patches]).unsqueeze(2)
        return wm.unpatchify(images), wm.state_out(x[:, :, -1])


class EpisodeCodeWM(nn.Module):
    """Auto-decoder memory (OGBar fit test, 2026-11-23): one free learned vector per episode, read by MemoryAdaLNWM.

    codes = nn.Embedding(n_episodes, code_dim), init N(0, init_std^2) (not zero: zero codes and zero-init modulation
    would give each other zero gradient). Trained only by the WM flow loss, label-free. No encoder, so it says nothing
    about unseen episodes; it measures whether the flow loss alone can store the episode's hidden quantity (the CoM).
    forward(..., ep) = MemoryAdaLNWM(..., memory=codes[ep]) with ep (B,) episode indices.
    """

    def __init__(self, config: ModelConfig, n_episodes: int, code_dim: int, init_std: float = 0.1):
        super().__init__()
        self.wm = MemoryAdaLNWM(config, memory_dim=code_dim)
        self.codes = nn.Embedding(n_episodes, code_dim)
        nn.init.normal_(self.codes.weight, std=init_std)

    def forward(self, latents, states, incoming_actions, noise_levels, ep):
        return self.wm(latents, states, incoming_actions, noise_levels, memory=self.codes(ep))
