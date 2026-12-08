"""SMT memory fine-tuned with the flow-matching WM (user, 2026-11-18; IMPRINT-style stage 2, docs/ABLATIONS.md §11).

The SMT teacher (= IMPRINT's memory encoder) is no longer frozen: it trains together with a new MemoryAdaLNWM on the
flow loss. For a WM window whose last context frame is t+1 (episode-relative):

  mode "posterior"  memory = f_post(z_t, x_{t+1}, a_t), z_t = teacher over frames 0..t.
                    The window's last context frame x_{t+1} and its incoming action a_t are exactly the posterior's
                    inputs, so the memory holds frames 0..t+1 and actions 0..t; targets start at t+2 (no leak).
                    Extra losses: post = MSE(f_post(...), z_{t+1}^teacher), BOTH sides live (pull both ways; the flow
                    loss enters through f_post, i.e. it reaches z_t and the teacher), uniformity on z_t.
  mode "teacher"    memory = z_{t+1}^teacher directly (no posterior); extra loss: uniformity on z_{t+1}.

All raw inputs (latents, actions) are normalised by the SMT's own statistics, as in stage 1.

b head (b_head=..., user 2026-11-21, docs/CARRIED_B.md stage 1.5): the memory is the 8-d bottleneck b instead of z.
  b_t = mu(h(z_t)) with h from the stage-1 bottleneck (scripts/ball_bottleneck_smtdec_sg.py), trained on here;
  mode "posterior": memory = f_b(b_t, x_{t+1}, a_t) = b_t + MLP([b_t, x_{t+1}, a_t]); post = MSE(that, b_{t+1}) both live;
  uniformity on the unit-normalised b_t. The WM (AdaLN) reads the 8-d memory.
"""
import numpy as np
import torch
from torch import nn

from ..smt_prelim.blocks import uniformity_loss


class SmtFinetuneWM(nn.Module):
    def __init__(self, wm_config, smt, mode="posterior", b_dim=0, b_init=None):
        super().__init__()
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        if mode not in ("posterior", "teacher"):
            raise ValueError("mode must be 'posterior' or 'teacher'")
        self.smt, self.mode, self.b_dim = smt, mode, int(b_dim)
        d = smt.cfg["d_model"]
        if self.b_dim:
            self.h = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 2 * self.b_dim))
            if b_init is not None:                                      # stage-1 bottleneck net.pt ("h.*" keys)
                sd = torch.load(b_init, map_location="cpu")
                self.h.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith("h.")})
            D = smt.D if hasattr(smt, "D") else None
            self.fb = nn.Sequential(nn.Linear(self.b_dim + int(D) + smt.A, 512), nn.GELU(), nn.Linear(512, 512),
                                    nn.GELU(), nn.Linear(512, self.b_dim))
        self.wm = MemoryAdaLNWM(wm_config, memory_dim=self.b_dim or d)

    def b_of(self, z):
        """mu(h(z)) RMS-normalised to |b| = sqrt(b_dim) (no learned scale), like the SMT's own z: without it the
        both-live posterior loss shrinks b towards 0 and the WM stops using it (first stage-1.5 run, 2026-11-21)."""
        m = self.h(z.float()).chunk(2, -1)[0]
        return m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + 1e-6)

    def memory(self, lat_rows, act_rows, t_last):
        """lat_rows (B, W, C, h, w) raw SD3 latents of each window's episode from frame 0 (frames after t_last repeat
        frame t_last; never read), act_rows (B, W, A) raw actions taken at each frame, t_last (B,) episode-relative
        last context frame (>= 1). -> memory (B, d), dict(post, unif) (post = 0 in teacher mode)."""
        s = self.smt
        x = s.norm_latent(lat_rows)
        a = s.norm_action(act_rows)
        prev = s.incoming(a)
        ar = torch.arange(len(t_last), device=x.device)
        if self.b_dim:
            if self.mode != "posterior":
                raise ValueError("the b head is implemented for mode posterior only")
            zz = s.teacher_z(x, prev, torch.stack([t_last - 1, t_last], 1))
            b_prev, b_tgt = self.b_of(zz[:, 0]), self.b_of(zz[:, 1])
            xin = x[ar, t_last].reshape(len(t_last), -1).float()
            m = b_prev + self.fb(torch.cat([b_prev, xin, a[ar, t_last - 1].float()], -1))
            post = (m - b_tgt).pow(2).mean()                                         # both sides live
            unif = uniformity_loss(nn.functional.normalize(b_prev, dim=-1), sample=int(s.cfg["unif_sample"]))
            return m, dict(post=post, unif=unif)
        if self.mode == "posterior":
            zz = s.teacher_z(x, prev, torch.stack([t_last - 1, t_last], 1))
            z_prev, z_tgt = zz[:, 0], zz[:, 1]
            m = s.posterior(z_prev, x[ar, t_last], a[ar, t_last - 1])
            post = (m.float() - z_tgt.float()).pow(2).mean()                       # both sides live
            unif = uniformity_loss(z_prev, sample=int(s.cfg["unif_sample"]))
        else:
            m = s.teacher_z(x, prev, t_last[:, None])[:, 0]
            post = m.sum() * 0.0
            unif = uniformity_loss(m, sample=int(s.cfg["unif_sample"]))
        return m, dict(post=post, unif=unif)

    def forward(self, latents, states, incoming_actions, noise_levels, memory=None):
        return self.wm(latents, states, incoming_actions, noise_levels, memory=memory)


def episode_rows(latents, actions, ep_start, t_last, window):
    """Gather each window's episode prefix as a row of `window` frames from the episode start: frames 0..t_last, then
    frame t_last repeated (masked / never read by the teacher). latents (N, C, h, w), actions (N, A) global (CPU);
    ep_start, t_last (B,) numpy. -> lat (B, W, C, h, w), act (B, W, A)."""
    if (t_last >= window).any():
        raise ValueError(f"prefix longer than the SMT window {window}")
    idx = torch.from_numpy(ep_start[:, None] + np.minimum(np.arange(window)[None], t_last[:, None]))
    return latents[idx], actions[idx]
