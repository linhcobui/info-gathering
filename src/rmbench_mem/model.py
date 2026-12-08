"""Memory teacher + two future heads for RMBench observe_and_pickup (docs/RMBENCH_OBSERVE_METHOD.md §3–4).

Observation x_t = DINOv2 patch tokens of 4 cameras (standardised per channel) + proprio q_t (14, standardised).
Teacher: causal transformer over the whole padded episode [f(x_0), a_0, f(x_1), a_1, ...] -> r_t at frame tokens,
    mu_t = g * rms_norm(r_t) (SMT normalize_mem), Gaussian option: log sigma_t^2 = V(r_t).
Head 1 (ObsHead): [m_t, x_t (4 x 64 pooled patches + proprio), a_t .. a_{T-2}], block-causal (context sees context,
    action k sees context + actions <= k); output at a_{t+k} -> x_{t+k+1}: proprio for every k, pooled patches of all 4
    cameras for S sampled k (patch queries cross-attend the decoder outputs visible to token k).
Head 2 (ActHead): [m_t, f'(x_t), .., f'(x_{T-1})], causal; output at x_{t+j} -> a_{t+j} .. a_{t+j+7}.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_CAM, N_PATCH, N_POOL, D_DINO, D_ACT, CHUNK = 4, 256, 64, 384, 14, 8
D_SD3 = 16 * 4 * 4          # head-camera SD3 latent (16 x 8 x 8 at 64 px), 2 x 2 average-pooled, flattened


def block(d, heads, depth):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                       norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class ZAdapter(nn.Module):
    """m -> m + tanh(gamma) A(m); identity at gamma = 0 (as smt_sd3)."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        return z + torch.tanh(self.gate) * self.net(z)


class FrameEnc(nn.Module):
    """(..., 4, 256, 384) patches + (..., 14) proprio -> (..., d): per camera 4 learned queries attend its patches,
    then one layer over the 17 tokens and a learned query pools them."""

    def __init__(self, d, heads=4, n_q=4, n_patch=N_PATCH):
        super().__init__()
        self.n_patch = n_patch
        self.inp = nn.Linear(D_DINO, d)
        self.pos = nn.Parameter(torch.randn(n_patch, d) * 0.02)
        self.cam = nn.Parameter(torch.randn(N_CAM, 1, d) * 0.02)
        self.q = nn.Parameter(torch.randn(N_CAM, n_q, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.prop = nn.Linear(D_ACT, d)
        self.mix = block(d, heads, 1)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.LayerNorm(d)
        self.n_q = n_q

    def forward(self, patches, prop, chunk=128):
        """Frames in chunks of `chunk`, each checkpointed when training (the patch activations dominate memory)."""
        lead = patches.shape[:-3]
        p, pr = patches.reshape(-1, N_CAM, self.n_patch, D_DINO), prop.reshape(-1, D_ACT)
        outs = []
        for s in range(0, p.shape[0], chunk):
            if self.training and torch.is_grad_enabled():
                outs.append(checkpoint(self._enc, p[s:s + chunk], pr[s:s + chunk], use_reentrant=False))
            else:
                outs.append(self._enc(p[s:s + chunk], pr[s:s + chunk]))
        return torch.cat(outs).reshape(*lead, -1)

    def _enc(self, p, prop):
        n = p.shape[0]
        kv = self.ln(self.inp(p) + self.pos + self.cam).reshape(n * N_CAM, self.n_patch, -1)
        q = self.q.unsqueeze(0).expand(n, -1, -1, -1).reshape(n * N_CAM, self.n_q, -1)
        tok = self.attn(q, kv, kv, need_weights=False)[0].reshape(n, N_CAM * self.n_q, -1)
        tok = torch.cat([tok, self.prop(prop.reshape(n, D_ACT)).unsqueeze(1)], 1)
        tok = self.mix(tok)
        f = self.pool(self.pool_q.expand(n, -1, -1), tok, tok, need_weights=False)[0][:, 0]
        return self.out(f)


class Teacher(nn.Module):
    def __init__(self, d, d_mem, heads, depth, t_max):
        super().__init__()
        self.enc = FrameEnc(d, heads)
        self.act = nn.Linear(D_ACT, d)
        self.time = nn.Parameter(torch.randn(t_max, d) * 0.02)
        self.typ = nn.Parameter(torch.randn(2, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.ln = nn.LayerNorm(d)
        self.r = nn.Linear(d, d_mem)

    def forward(self, patches, prop, act, length):
        """(B, T, 4, 256, 384), (B, T, 14), (B, T, 14), (B,) -> r (B, T, d_mem): r_t sees frames <= t, actions < t."""
        B, T = prop.shape[:2]
        f = self.enc(patches, prop) + self.typ[0] + self.time[:T]
        a = self.act(act) + self.typ[1] + self.time[:T]
        seq = torch.stack([f, a], 2).reshape(B, 2 * T, -1)
        causal = torch.triu(torch.ones(2 * T, 2 * T, dtype=torch.bool, device=seq.device), 1)
        pad = (torch.arange(T, device=seq.device)[None] >= length[:, None]).repeat_interleave(2, 1)
        h = self.tf(seq, mask=causal, src_key_padding_mask=pad)
        return self.r(self.ln(h[:, 0::2]))


class SD3Tok(nn.Module):
    """Decoder frame input: the pooled head-camera SD3 latent (256 numbers, standardised) -> one token. No proprio."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_SD3, d), nn.LayerNorm(d))

    def forward(self, s):
        return self.net(s)


class ObsHead(nn.Module):
    """[m_t, s(x_t), a_t .. a_{T-2}], block-causal; at a_{t+k} -> DINO of x_{t+k+1} (4 cameras x 64 pooled patches),
    decoded by 256 patch queries that cross-attend the decoder outputs visible to that token."""

    def __init__(self, d, d_mem, heads, depth, t_max):
        super().__init__()
        self.m = nn.Linear(d_mem, d)
        self.s = SD3Tok(d)
        self.act = nn.Linear(D_ACT, d)
        self.step = nn.Parameter(torch.randn(t_max, d) * 0.02)
        self.typ = nn.Parameter(torch.randn(3, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.ln = nn.LayerNorm(d)
        self.qpos = nn.Parameter(torch.randn(N_CAM * N_POOL, d) * 0.02)
        self.qh = nn.Linear(d, d)
        self.heads = heads
        self.qn, self.kn = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d) for _ in range(4))
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.patch_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, D_DINO))

    def forward(self, m, s_t, acts, n_valid, ks):
        """m (A, d_mem); s_t (A, 256) pooled SD3 of the head camera at t; acts (A, K, 14) = a_t .. (padded);
        n_valid (A,) real future steps; ks (A, S) step indices (< n_valid) -> patch_pred (A, S, 4*64, 384)."""
        A, K = acts.shape[:2]
        ctx = torch.stack([self.m(m) + self.typ[0], self.s(s_t) + self.typ[1]], 1)
        C = 2
        seq = torch.cat([ctx, self.act(acts) + self.step[:K] + self.typ[2]], 1)
        L = C + K
        dev = seq.device
        mask = torch.zeros(L, L, dtype=torch.bool, device=dev)
        mask[:C, C:] = True                                                    # context never sees actions
        mask[C:, C:] = torch.triu(torch.ones(K, K, dtype=torch.bool, device=dev), 1)
        pad = torch.cat([torch.zeros(A, C, dtype=torch.bool, device=dev),
                         torch.arange(K, device=dev)[None] >= n_valid[:, None]], 1)
        h = self.ln(self.tf(seq, mask=mask, src_key_padding_mask=pad))
        S = ks.shape[1]
        hk = torch.gather(h[:, C:], 1, ks[..., None].expand(-1, -1, h.shape[-1]))          # (A, S, d)
        q = self.qpos[None, None] + self.qh(hk)[:, :, None]                                  # (A, S, 256, d)
        allow = torch.cat([torch.ones(A, S, C, dtype=torch.bool, device=dev),
                           torch.arange(K, device=dev)[None, None] <= ks[..., None]], 2)    # (A, S, L)
        nh, dh = self.heads, h.shape[-1] // self.heads
        kv = self.kn(h)
        k = self.wk(kv).reshape(A, 1, L, nh, dh).transpose(2, 3)
        v = self.wv(kv).reshape(A, 1, L, nh, dh).transpose(2, 3)
        qq = self.wq(self.qn(q)).reshape(A, S, -1, nh, dh).transpose(2, 3)
        k, v = k.expand(-1, S, -1, -1, -1), v.expand(-1, S, -1, -1, -1)
        o = F.scaled_dot_product_attention(qq.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                           attn_mask=allow.flatten(0, 1)[:, None, None])
        o = q + self.wo(o.transpose(1, 2).reshape(A, S, -1, nh * dh))
        o = o + self.mlp(o)
        return self.patch_out(o)


class ActHead(nn.Module):
    """[m_t, s(x_t), s(x_{t+1}), .., s(x_{T-1})], causal; at s(x_{t+j}) -> a_{t+j} .. a_{t+j+7}. s = pooled head SD3."""

    def __init__(self, d, d_mem, heads, depth, t_max):
        super().__init__()
        self.s = SD3Tok(d)
        self.m = nn.Linear(d_mem, d)
        self.step = nn.Parameter(torch.randn(t_max + 1, d) * 0.02)
        self.tf = block(d, heads, depth)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, CHUNK * D_ACT)

    def forward(self, m, s_seq, n_valid):
        """m (A, d_mem); s_seq (A, J, 256) pooled SD3 of x_t .. x_{t+J-1} (padded); n_valid (A,) -> (A, J, 8, 14)."""
        A, J = s_seq.shape[:2]
        seq = torch.cat([self.m(m).unsqueeze(1), self.s(s_seq)], 1) + self.step[:J + 1]
        dev = seq.device
        causal = torch.triu(torch.ones(J + 1, J + 1, dtype=torch.bool, device=dev), 1)
        pad = torch.cat([torch.zeros(A, 1, dtype=torch.bool, device=dev),
                         torch.arange(J, device=dev)[None] >= n_valid[:, None]], 1)
        h = self.ln(self.tf(seq, mask=causal, src_key_padding_mask=pad))
        return self.out(h[:, 1:]).reshape(A, J, CHUNK, D_ACT)


class MemoryModel(nn.Module):
    def __init__(self, d=128, d_mem=128, heads=4, depth=2, d_dec=64, depth_dec=2, t_max=160, gauss=False,
                 logvar_init=-1.386, adapter=False):
        super().__init__()
        self.teacher = Teacher(d, d_mem, heads, depth, t_max)
        self.obs_head = ObsHead(d_dec, d_mem, heads, depth_dec, t_max)
        self.act_head = ActHead(d_dec, d_mem, heads, depth_dec, t_max)
        self.gain = nn.Parameter(torch.ones(d_mem))
        self.gauss = gauss
        if gauss:
            self.logvar_head = nn.Sequential(nn.Linear(d_mem, d_mem), nn.GELU(), nn.Linear(d_mem, d_mem))
            nn.init.zeros_(self.logvar_head[2].weight)
            nn.init.constant_(self.logvar_head[2].bias, logvar_init)
        self.adapter = ZAdapter(d_mem) if adapter else None

    def memory(self, patches, prop, act, length):
        """-> mu (B, T, d_mem), logvar (B, T, d_mem) or None."""
        r = self.teacher(patches, prop, act, length).float()
        mu = self.gain * F.rms_norm(r, r.shape[-1:])
        lv = self.logvar_head(r).clamp(-14, 4) if self.gauss else None
        return mu, lv

    def read(self, m):
        return self.adapter(m) if self.adapter is not None else m

    def decoder_modules(self):
        return [self.obs_head, self.act_head]


class Updater(nn.Module):
    """Carried memory (§5): b_t = b_{t-1} + MLP(b_{t-1}, g(x_{t-2}), g(x_{t-1}), g(x_t), a_{t-1}); g = attention pool
    over the 2 x 2-pooled DINO patches of the 4 cameras (64 each) + proprio. b_{-1} learned; x_{-1}, x_{-2} := x_0,
    a_{-1} := 0."""

    def __init__(self, d_mem=256, d=128, hidden=512):
        super().__init__()
        self.g = FrameEnc(d, heads=4, n_q=4, n_patch=64)
        self.b0 = nn.Parameter(torch.zeros(d_mem))
        self.mlp = nn.Sequential(nn.Linear(d_mem + 3 * d + D_ACT, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, d_mem))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def encode(self, pooled, prop):
        """(..., 4*64, 384), (..., 14) -> (..., d)"""
        return self.g(pooled.reshape(*pooled.shape[:-2], N_CAM, 64, D_DINO), prop)

    def step(self, b, e3, a_prev):
        return b + self.mlp(torch.cat([b, *e3, a_prev], -1))

    def unroll(self, e, act):
        """e (B, T, d) frame codes, act (B, T, 14) -> b (B, T, d_mem)."""
        B, T = e.shape[:2]
        b = self.b0.expand(B, -1)
        out = []
        for t in range(T):
            e3 = [e[:, max(t - 2, 0)], e[:, max(t - 1, 0)], e[:, t]]
            ap = act[:, t - 1] if t > 0 else torch.zeros_like(act[:, 0])
            b = self.step(b, e3, ap)
            out.append(b)
        return torch.stack(out, 1)
