"""Memory for RMBench press_button (docs/PRESS_BUTTON.md).

Observation o_t = 2x2-pooled DINOv2 patch grids (8x8 = 64 tokens x 384) of 4 cameras + proprio q_t (14).
PatchMLP: every patch -> 16 numbers (shared linear), the 4 x 64 x 16 grid flattened in place (positions kept, no
    pooling) + proprio -> MLP -> d. The digits on the cards and the arm's position survive.
Teacher: causal transformer over [f(o_0), a_0, f(o_1), a_1, ...]; r_t sees frames <= t and actions < t.
    mu_t = g * rms_norm(r_t); Gaussian: log sigma_t^2 = V(r_t).
ActDec (F = future actions given the observations in between): tokens [m_t, e(o_t), e(o_{t+1}), ..., e(o_{t+J-1})],
    e = PatchMLP (dec_obs "patch") or proprio only with training noise (dec_obs "prop": the decoder cannot read the
    cards or fingerprint an episode, so the numbers and the count must come from m_t),
    causal, position = j (time since t, never absolute time); output at e(o_{t+j}) -> a_{t+j} .. a_{t+j+H-1}.
    Slot j sees m_t and o_t .. o_{t+j} only. Slot 0 = the policy p(a_{t:t+H} | m_t, o_t).
GRUUpdater (DMT): b_t = s * GRUCell([g(o_{t-2}), g(o_{t-1}), g(o_t), a_{t-1}], b_{t-1} / s), |b / s| < 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_CAM, N_POOL, D_DINO, D_ACT = 4, 64, 384, 14


def block(d, heads, depth):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                       norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class PatchMLP(nn.Module):
    """(..., 4, 64, 384) pooled patches + (..., 14) proprio -> (..., d)."""

    def __init__(self, d, p=16, hidden=512):
        super().__init__()
        self.proj = nn.Linear(D_DINO, p)
        self.mlp = nn.Sequential(nn.Linear(N_CAM * N_POOL * p + D_ACT, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, d), nn.LayerNorm(d))

    def forward(self, patches, prop, chunk=2048):
        lead = patches.shape[:-3]
        x, q = patches.reshape(-1, N_CAM, N_POOL, D_DINO), prop.reshape(-1, D_ACT)
        outs = []
        for s in range(0, x.shape[0], chunk):
            if self.training and torch.is_grad_enabled():
                outs.append(checkpoint(self._f, x[s:s + chunk], q[s:s + chunk], use_reentrant=False))
            else:
                outs.append(self._f(x[s:s + chunk], q[s:s + chunk]))
        return torch.cat(outs).reshape(*lead, -1)

    def _f(self, x, q):
        return self.mlp(torch.cat([self.proj(x).flatten(1), q], -1))


class NoisyPatchMLP(nn.Module):
    """Decoder observation = all 4 cameras + proprio (PatchMLP), with Gaussian noise on the standardised patches and
    the proprio while training: the large features (arm pose, cards, press motion) survive, the small per-episode
    differences a decoder could memorise 50 episodes by do not."""

    def __init__(self, d, img_noise=0.5, prop_noise=0.05):
        super().__init__()
        self.enc = PatchMLP(d)
        self.img_noise, self.prop_noise = img_noise, prop_noise

    def forward(self, patches, prop):
        if self.training:
            patches = patches + self.img_noise * torch.randn_like(patches)
            prop = prop + self.prop_noise * torch.randn_like(prop)
        return self.enc(patches, prop)


class PropEnc(nn.Module):
    """Decoder observation = proprio only (images ignored), with Gaussian noise while training so the joint-angle
    micro-differences between episodes (planner jitter, ~1e-3 rad) cannot fingerprint an episode."""

    def __init__(self, d, noise=0.05, hidden=256):
        super().__init__()
        self.noise = noise
        self.mlp = nn.Sequential(nn.Linear(D_ACT, hidden), nn.GELU(), nn.Linear(hidden, d), nn.LayerNorm(d))

    def forward(self, patches, prop):
        if self.training and self.noise > 0:
            prop = prop + self.noise * torch.randn_like(prop)
        return self.mlp(prop)


class Teacher(nn.Module):
    def __init__(self, d, d_mem, heads, depth, t_max, use_time=True):
        super().__init__()
        self.use_time = use_time                          # False: no clock, position only through the causal order
        self.enc = PatchMLP(d)
        self.act = nn.Linear(D_ACT, d)
        self.time = nn.Parameter(torch.randn(t_max, d) * 0.02)
        self.typ = nn.Parameter(torch.randn(2, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.ln = nn.LayerNorm(d)
        self.r = nn.Linear(d, d_mem)

    def forward(self, patches, prop, act, length, codes=None):
        """codes (B, T, d): precomputed frame codes in place of the own encoder (shared rate-limited view)."""
        B, T = prop.shape[:2]
        tm = self.time[:T] if self.use_time else 0.0
        f = (self.enc(patches, prop) if codes is None else codes) + self.typ[0] + tm
        a = self.act(act) + self.typ[1] + tm
        seq = torch.stack([f, a], 2).reshape(B, 2 * T, -1)
        causal = torch.triu(torch.ones(2 * T, 2 * T, dtype=torch.bool, device=seq.device), 1)
        pad = (torch.arange(T, device=seq.device)[None] >= length[:, None]).repeat_interleave(2, 1)
        h = self.tf(seq, mask=causal, src_key_padding_mask=pad)
        return self.r(self.ln(h[:, 0::2]))


class ActDec(nn.Module):
    def __init__(self, d, d_mem, heads, depth, j_max, horizon, obs="patch", noise=0.05, img_noise=0.5, bottleneck=0):
        super().__init__()
        self.bottleneck = bottleneck
        if bottleneck:                                    # rate-limited view: e ~ N(mu_e(o), sigma_e(o)^2), KL to N(0,I)
            self.vb = nn.Linear(d, 2 * bottleneck)
            self.vup = nn.Sequential(nn.Linear(bottleneck, d), nn.LayerNorm(d))
        self.enc = {"patch": lambda: PatchMLP(d), "prop": lambda: PropEnc(d, noise),
                    "patch_noise": lambda: NoisyPatchMLP(d, img_noise, noise)}[obs]()
        self.m = nn.Linear(d_mem, d)
        self.step = nn.Parameter(torch.randn(j_max + 1, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, horizon * D_ACT)
        self.H = horizon

    def view(self, patches, prop):
        """decoder's view of the observations -> codes (..., d), KL per frame (...) (0 without a bottleneck)."""
        h = self.enc(patches, prop)
        if not self.bottleneck:
            return h, torch.zeros(h.shape[:-1], device=h.device)
        mu, lv = self.vb(h).float().chunk(2, -1)
        lv = lv.clamp(-14, 4)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu) if self.training else mu
        kl = 0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv).sum(-1)
        return self.vup(z), kl

    def forward(self, m, e_seq, n_valid):
        """m (A, d_mem); e_seq (A, J, d) frame codes of o_t .. o_{t+J-1} (padded); n_valid (A,) -> (A, J, H, 14)."""
        A, J = e_seq.shape[:2]
        seq = torch.cat([self.m(m).unsqueeze(1), e_seq], 1) + self.step[:J + 1]
        dev = seq.device
        causal = torch.triu(torch.ones(J + 1, J + 1, dtype=torch.bool, device=dev), 1)
        pad = torch.cat([torch.zeros(A, 1, dtype=torch.bool, device=dev),
                         torch.arange(J, device=dev)[None] >= n_valid[:, None]], 1)
        h = self.ln(self.tf(seq, mask=causal, src_key_padding_mask=pad))
        return self.out(h[:, 1:]).reshape(A, J, self.H, D_ACT)


class ZAdapter(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        return z + torch.tanh(self.gate) * self.net(z)


class PBMemory(nn.Module):
    def __init__(self, d=128, d_mem=128, heads=4, depth=2, d_dec=128, depth_dec=2, t_max=640, horizon=16,
                 gauss=False, logvar_init=-1.386, adapter=False, dec_obs="patch", dec_noise=0.05,
                 dec_img_noise=0.5, dec_bottleneck=0, teacher_time=True, shared_view=False):
        super().__init__()
        self.teacher = Teacher(d, d_mem, heads, depth, t_max, teacher_time)
        self.shared_view = shared_view                    # teacher reads the decoder's rate-limited frame codes
        assert not shared_view or (dec_bottleneck and d == d_dec)
        self.dec = ActDec(d_dec, d_mem, heads, depth_dec, t_max, horizon, dec_obs, dec_noise, dec_img_noise,
                          dec_bottleneck)
        self.gain = nn.Parameter(torch.ones(d_mem))
        self.gauss = gauss
        if gauss:
            self.logvar_head = nn.Sequential(nn.Linear(d_mem, d_mem), nn.GELU(), nn.Linear(d_mem, d_mem))
            nn.init.zeros_(self.logvar_head[2].weight)
            nn.init.constant_(self.logvar_head[2].bias, logvar_init)
        self.adapter = ZAdapter(d_mem) if adapter else None

    def memory(self, patches, prop, act, length):
        codes = self.dec.view(patches, prop)[0] if self.shared_view else None
        r = self.teacher(patches, prop, act, length, codes).float()
        mu = self.gain * F.rms_norm(r, r.shape[-1:])
        lv = self.logvar_head(r).clamp(-14, 4) if self.gauss else None
        return mu, lv

    def read(self, m):
        return self.adapter(m) if self.adapter is not None else m


class GRUUpdater(nn.Module):
    """Carried memory for DMT. s = fixed per-dim bound (1.5 x max |target|), set from the targets before training."""

    def __init__(self, d_mem, d=128):
        super().__init__()
        self.g = PatchMLP(d)
        self.gru = nn.GRUCell(3 * d + D_ACT, d_mem)
        self.register_buffer("s", torch.ones(d_mem))
        self.h0 = nn.Parameter(torch.zeros(d_mem))

    def b_init(self, n):
        return (self.s * torch.tanh(self.h0)).expand(n, -1)

    def step(self, b, x):
        with torch.autocast("cuda", enabled=False):
            h = (b.float() / self.s).clamp(-0.999, 0.999)
            return self.s * self.gru(x.float(), h)

    def run(self, patches, prop, act, first):
        """(B, T, 4, 64, 384), (B, T, 14), (B, T, 14), first (B, T) bool = an episode starts at t (stitched
        sequences: frame window restarts, previous action zero; the state is carried across the join, as in the
        carried-belief recipe, so the updater learns to overwrite an old episode) -> b (B, T, d_mem)."""
        e = self.g(patches, prop)
        B, T = e.shape[:2]
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1) * (~first)[..., None]
        tt = torch.arange(T, device=e.device).expand(B, T)
        st = torch.cummax(torch.where(first, tt, torch.zeros_like(tt)), 1).values
        bi = torch.arange(B, device=e.device)
        b, out = self.b_init(B), []
        for t in range(T):
            win = [e[bi, torch.maximum(tt[:, t] - k, st[:, t])] for k in (2, 1, 0)]
            b = self.step(b, torch.cat([*win, ap[:, t]], -1))
            out.append(b)
        return torch.stack(out, 1)
