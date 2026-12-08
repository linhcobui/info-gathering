"""P_SMT stage 1 (H4, docs/ABLATIONS.md section 11): SMT pretraining of a one-token memory on SD3-VAE latents.

The ALL3 Naive SMT recipe (docs/ALL3_RESULTS.md; no alignment term) with these changes (user, 2026-11-17): inputs are
SD3 latents, the encoder and decoder windows hold a whole episode, the memory is ONE 512-d token, the target head
predicts every future latent (paired layout, docs/WINDOW60.md / docs/OGBAR_SMT.md), no prior. Uniformity: first run
(sg04s_smt_s0, coef 0) collapsed to one z for every anchor, so it is back at Naive's 1e-3 (user, 2026-11-17).

    x_s     SD3 latent of frame s (16 x 8 x 8 -> 1,024), standardised per channel with training statistics
    a_s     action taken AT frame s (produces frame s+1), standardised (binary actions are used as they are)
    W       window = the longest episode of the training store
    z_t     memory after frame t, one token of d = 512, rms-normalised (SMT's normalize_mem)

Teacher (bidirectional x_transformers Encoder, rotary, RMSNorm): tokens of frames 0..t, token_s = embed_in(x_s) +
    act_in(a_{s-1}) (each frame with the action that PRODUCED it, a_{-1} = 0), left-padded to W and masked, plus one
    learned register at the end (never masked) -> z_t = normalize_mem(register output).
Target head (causal Decoder): [z_t ; u_0 .. u_{W-1}], u_j = MLP([x_{t+j} ; a_{t+j}]); the output at u_j -> Linear ->
    x^_{t+j+1}. The prediction of x_{t+j+1} has seen z_t and (x, a) of t..t+j only. Targets past the episode end are
    masked (the decoder is causal, so the padding after them cannot reach a scored position).
Posterior: Encoder over [z_t ; Linear([x_{t+1} ; a_t])] -> token 0 -> normalize_mem = z_{t+1} prediction.
Losses: decoder = MSE(x^, x) per latent number, mean over an anchor's valid future frames, then over anchors
    (-> teacher, decoder); post = MSE(posterior, teacher z_{t+1}) with the target LIVE (-> posterior, teacher);
    unif = SMT's Gaussian-potential uniformity log mean exp(-2 |u_i - u_j|^2) over the unit-normalised z_t of up to
    512 anchors of the batch (smt_prelim/blocks.py uniformity_loss; -> teacher only), weight coef_unif (1e-3).
Position: rotary only; no QK-norm, so attention logits depend only on token offsets (shift invariant).

target="history" (P_z->history, user 2026-11-17): the target head is a pure autoencoder of the past. A bidirectional
    Encoder over [z_t ; q_0 .. q_{W-1}], q_k = a learned query for "k frames back"; the output at q_k -> Linear -> x^_{t-k},
    for k = 0..t (queries with k > t are masked out of the keys and not scored). The head sees NOTHING but z_t: no
    frames, no actions. Everything else (teacher, posterior, uniformity, losses) is unchanged.
target="both" (user 2026-11-17): the same z_t trains BOTH heads, the future head (causal, future frames fed) and the
    history head (z only, own output Linear `hist_out`); decoder loss = future loss + history loss (weight 1 each).
reward_loss="mse" (OGBar, user 2026-11-28): the same head regresses a real-valued reward (cache key `reward_tilt`:
    +5 when the bar is seated, minus |tilt| / 30 deg) with squared error; metrics reward_r2 and reward_memory_gain
    (squared-error rise when z is swapped for another anchor's).
coef_reward > 0 (P_z->future+reward, user 2026-11-18; future head only): a second read-out of the SAME future-head
    output, Linear(d -> 1) = logit of r_{t+j+1}, the per-frame ball reward of the cache (`reward`, 1 iff the ball is
    visible under a lifted cup; scripts/add_shellgame_reward.py). Loss = binary cross-entropy, mean over an anchor's
    valid future frames, then over anchors, weight coef_reward. The reward of frame o+1 after a lift action at o is
    read at token (x_o, a_o) with the cup still down, so it can only come from z_t.
    reward_loss="focal" (user 2026-11-19): BCE weighted by w = (1 - p_right)^gamma (Lin et al. 2017), normalised by the
    sum of the (detached) weights over the batch's valid frames, so the frames the head already gets right (no lift,
    ball already visible in its input) fade out and the uncertain ones (lift onsets) carry the loss, with no rule
    saying which frames those are. With plain BCE (mean over ~30 future frames) the lift frame got ~1/30 of the loss
    and the head stayed at the base rate there (sg04s_smt_reward_unif0p1_s0). It made things worse: half the training
    lifts follow a hidden start and are a coin toss, and focal upweights exactly those (sg04s_smt_rewardfocal_*).
    reward_trunk="separate" (user 2026-11-19): the reward gets its OWN causal transformer (own step embedding, same
    shape as the observation trunk) over the same tokens [z_t ; (x_{t+j}, a_{t+j})], so the reward loss shapes a trunk
    of its own instead of competing with the 1,024-number frame loss; only z (and the inputs) are shared.
coef_nce > 0 (sufficiency term, user 2026-11-28; OGBar first): a contrastive ("which episode?") read-out of the SAME
    future head. Rows come in groups of G = nce_group that share one anchor time t (different episodes; the trainer's
    grouped sampler keeps every row's (episode, t) distribution = the usual uniform-over-anchors one). For row i and
    each candidate memory z_j of its group, the future head predicts row i's future from z_j and row i's OWN frames and
    actions (fed causally as always). Per future token (frame position) the score is -err(i, j) / tau, err = squared
    error averaged over the chunk's valid frames and the 1,024 latent numbers, tau learned (init nce_tau). Loss =
    -log softmax_j(score)[j = i], mean over row i's valid tokens, then over rows; log G - loss is a lower bound (in nats)
    on I(z_t ; x_s | frames and actions in between), summed over frames = I(z_t ; future). Tokens where every
    candidate predicts the same (nothing hidden matters there) give a flat softmax and no gradient, so no window or
    event labels are needed. The head's weights are DETACHED in this term (the head is trained only by its usual MSE,
    so it never learns to be a mismatch detector); gradients reach the teacher through every candidate z_j.

Rate annealing (docs/RATE_ANNEALING.md, docs/RATE_ANNEALING_GAUSSIAN.md; 2026-12-01). All defaults reproduce the
    runs above exactly.
    memory="gauss": the memory is a Gaussian. r_t = the teacher's RMS-normalised register output (= the old z_t),
        mu_t = g * r_t with a per-dimension gain g (init 1), log sigma_t^2 = MLP(r_t) clamped to
        [logvar_min, logvar_max] (last layer zero-init, bias logvar_init, so sigma starts constant), and the decoder
        reads ONE sample z_t = mu_t + sigma_t * eps. The posterior takes the belief (mu_t, log sigma_t^2) and predicts
        (r_{t+1}, log sigma_{t+1}^2): post = MSE on each (live targets, as before). Uniformity acts on mu_t.
    adapter=True: the decoder (and the shared reward read-out) reads z~ = z + tanh(gamma) A(z), A = Linear-GELU-Linear,
        gamma init 0 (exact identity at the start); adapter_sn=True puts spectral norm on both Linear layers, so the
        read-out of z can become at most ~2x more sensitive than the frozen decoder's own.
    rate in {"none", "det", "mc", "kl"} (rate.py), weight coef_rate (normally set per step by the trainer):
        det = I_sigma on z_t at resolution rate_sigma; mc = leave-one-out Monte Carlo I(h; z) on the Gaussian sample;
        kl = KL to N(0, I) (VIB upper bound). The rate reaches the teacher (and the Gaussian heads) only.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.checkpoint import checkpoint
from x_transformers import Decoder, Encoder

from ..smt_prelim.blocks import normalize_mem, uniformity_loss
from ..smt_prelim.teacher import TeacherEncoder
from .rate import channel_info, rate_det, rate_kl, rate_mc

DEFAULTS = dict(latent_channels=16, latent_hw=64, d_model=512, n_heads=8, encoder_depth=8, decoder_depth=4,
                posterior_depth=8, checkpoint_activations=False, coef_decoder=1.0, coef_post=1.0, coef_unif=1e-3,
                unif_sample=512, target="future", coef_reward=0.0,
                reward_loss="bce", focal_gamma=2.0, reward_trunk="shared", dec_frame="full",
                dec_horizon=0, teacher_pool=False, dec_chunk=1, dec_d=0, dec_mem=1,
                coef_nce=0.0, nce_group=16, nce_tau=0.01,
                memory="det", logvar_init=-8.0, logvar_min=-14.0, logvar_max=4.0,
                adapter=False, adapter_sn=False,
                rate="none", rate_sigma=0.5, coef_rate=0.0, rate_log_sigmas=(0.35, 0.5, 0.7),
                coef_club_t=0.0, club_t_bins=40)


class ZAdapter(nn.Module):
    """z -> z + tanh(gamma) * A(z): exact identity at gamma = 0. sn=True: both Linear layers spectrally normalised
    (Lipschitz(A) <= ~1.13 with GELU), so Lipschitz(z -> z~) <= ~2.13."""

    def __init__(self, d, sn=False):
        super().__init__()
        l1, l2 = nn.Linear(d, d), nn.Linear(d, d)
        if sn:
            l1, l2 = spectral_norm(l1), spectral_norm(l2)
        self.net = nn.Sequential(l1, nn.GELU(), l2)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        return z + torch.tanh(self.gate).to(z.dtype) * self.net(z).to(z.dtype)


def _var_head(d, init):
    head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
    nn.init.zeros_(head[2].weight)
    nn.init.constant_(head[2].bias, float(init))
    return head


class SmtSD3(nn.Module):
    def __init__(self, action_dim, window, stats=None, **cfg):
        super().__init__()
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown smt_sd3 options {sorted(unknown)}")
        self.cfg = c = {**DEFAULTS, **cfg}
        self.window, self.A = int(window), int(action_dim)
        # dec_horizon > 0 (OGBar 2026-11-22): the future head predicts only x_{t+1} .. x_{t+H} (default H = window, the
        # whole rest of the episode); the teacher still reads the whole past
        self.H = int(c["dec_horizon"]) or self.window
        # dec_chunk = K (OGBar 2026-11-24, matched to the flow-matching WM's horizon: 16 raw frames ~ K = 3 k5 steps):
        # token j = (x_{t+j}, a_{t+j} .. a_{t+j+K-1}) and its output predicts the whole chunk x_{t+j+1} .. x_{t+j+K}
        # (Linear(d -> K * D)); the decoder still sees real frames causally (up to x_{t+j}) but must imagine K steps.
        self.K = int(c["dec_chunk"])
        if self.K > 1 and c["target"] != "future":
            raise ValueError("dec_chunk > 1 needs target='future'")
        C, d = c["latent_channels"], c["d_model"]
        self.D = C * c["latent_hw"]
        enc = dict(dim=d, heads=c["n_heads"], rotary_pos_emb=True, use_rmsnorm=True, attn_flash=True)
        # dec_d / dec_mem (OGBar 2026-11-24, after Oct v3_400_gaussian's ~4 M decoder): the future head runs at its own
        # width dd = dec_d (0 = d_model) and reads z_t as M = dec_mem tokens, Linear(d -> M * dd)(z_t). Defaults (0, 1)
        # reproduce the old head exactly (z itself is the one memory token). Attention keeps n_heads x 64 per head.
        self.dd = dd = int(c["dec_d"]) or d
        self.M = int(c["dec_mem"])
        self.decoupled = dd != d or self.M != 1
        if self.decoupled and c["target"] != "future":
            raise ValueError("dec_d / dec_mem need target='future'")
        if self.decoupled and c["teacher_pool"] and dd != d:
            raise ValueError("teacher_pool shares the FramePool: needs dec_d == d_model")
        dec_enc = dict(enc, dim=dd)
        # dec_frame="framepool" (OGBar 2026-11-24, after the Oct v3_400_gaussian run): the decoder's frame input is ONE
        # d-dim token from FramePool (smt_ogbar): 8 heads, each a softmax-weighted average of the 64 latent cells
        # (16 channels each; scores = linear in the cell + a learned per-cell bias), then a per-head linear value map.
        # No encoder before the averaging and no position in the values. teacher_pool=True: the teacher reads the same
        # (shared) pool, as in the Oct run; False: the teacher keeps the full latent.
        self.hw = int(round(c["latent_hw"] ** 0.5))
        self.frame_pool = None
        if c["dec_frame"] == "framepool" or c["teacher_pool"]:
            from ..smt_ogbar.model import FramePool
            self.frame_pool = FramePool(n_patches=c["latent_hw"], patch_dim=C, d_model=dd, heads=8)
        if c["teacher_pool"] and c["dec_frame"] != "framepool":
            raise ValueError("teacher_pool shares the decoder's FramePool: needs dec_frame='framepool'")
        self.teacher = TeacherEncoder(embed_dim=d if c["teacher_pool"] else self.D, act_dim=self.A, d_model=d, depth=c["encoder_depth"],
                                      n_heads=c["n_heads"], n_registers=1, heads=False)
        self.teacher.encoder = Encoder(depth=c["encoder_depth"], **enc)        # flash path (SDPA), same stack
        if c["target"] not in ("future", "history", "both"):
            raise ValueError("target must be 'future', 'history' or 'both'")
        self.kinds = ["future", "history"] if c["target"] == "both" else [c["target"]]
        # dec_frame="pool<k>" (OGBar 2026-11-22): the future head's FRAME INPUTS are average-pooled to k x k per channel
        # (targets stay full), so a frame no longer fingerprints its episode as easily (the Oct OGBar-SMT decoder read
        # one attention-pooled token per frame).
        self.dec_k = None if c["dec_frame"] in ("full", "framepool") else int(c["dec_frame"].removeprefix("pool"))
        Din = dd if c["dec_frame"] == "framepool" else (self.D if self.dec_k is None else C * self.dec_k ** 2)
        if "future" in self.kinds:
            self.dec_step_in = nn.Sequential(nn.Linear(Din + self.K * self.A, dd), nn.SiLU(), nn.Linear(dd, dd))
            self.decoder = Decoder(depth=c["decoder_depth"], **dec_enc)
            if self.decoupled:
                self.z_in = nn.Linear(d, self.M * dd)
            if c["coef_reward"] > 0:
                self.to_reward = nn.Linear(dd, 1)
                if c["reward_trunk"] == "separate":
                    self.rew_step_in = nn.Sequential(nn.Linear(Din + self.K * self.A, dd), nn.SiLU(), nn.Linear(dd, dd))
                    self.rew_decoder = Decoder(depth=c["decoder_depth"], **dec_enc)
                elif c["reward_trunk"] != "shared":
                    raise ValueError("reward_trunk must be 'shared' or 'separate'")
        if c["reward_loss"] not in ("bce", "focal", "mse"):
            raise ValueError("reward_loss must be 'bce', 'focal' or 'mse'")
        elif c["coef_reward"] > 0 and "future" not in self.kinds:
            raise ValueError("the reward head reads the future head: coef_reward needs target future or both")
        if "history" in self.kinds:                                               # z_t alone -> x_t, x_{t-1}, ..., x_0
            self.hist_query = nn.Parameter(torch.randn(self.window, d) * 0.02)
            self.hist_dec = Encoder(depth=c["decoder_depth"], **enc)
            if c["target"] == "both":
                self.hist_out = nn.Linear(d, self.D)
        self.to_latent = nn.Linear(dd, self.K * self.D)
        if c["coef_nce"] > 0:
            if c["target"] != "future":
                raise ValueError("coef_nce reads the future head: needs target='future'")
            self.nce_log_tau = nn.Parameter(torch.tensor(math.log(float(c["nce_tau"]))))
        self.post_in = nn.Linear(self.D + self.A, d)
        self.post_trunk = Encoder(depth=c["posterior_depth"], **enc)
        if c["memory"] not in ("det", "gauss"):
            raise ValueError("memory must be 'det' or 'gauss'")
        if c["rate"] not in ("none", "det", "mc", "kl"):
            raise ValueError("rate must be 'none', 'det', 'mc' or 'kl'")
        if c["rate"] in ("mc", "kl") and c["memory"] != "gauss":
            raise ValueError(f"rate={c['rate']} needs memory='gauss'")
        self.gauss = c["memory"] == "gauss"
        if self.gauss:
            if "history" in self.kinds:      # decoupled future heads (dec_d / dec_mem, OGBar) are fine: the sample z_t
                raise ValueError("memory='gauss' is built for the future head")   # enters decode() before z_in

            self.mem_gain = nn.Parameter(torch.ones(d))                       # mu = g * r, g init 1
            self.logvar_head = _var_head(d, c["logvar_init"])                 # r_t -> log sigma_t^2
            self.post_logvar_head = _var_head(d, c["logvar_init"])            # posterior's log sigma_{t+1}^2
            self.post_lv_in = nn.Linear(d, d)                                 # log sigma_t^2 into the posterior
            nn.init.zeros_(self.post_lv_in.weight)
            nn.init.zeros_(self.post_lv_in.bias)
        self.adapter = ZAdapter(d, sn=bool(c["adapter_sn"])) if c["adapter"] else None
        if c["coef_club_t"] > 0:     # 2026-12-06 (user): kill elapsed time in the memory. q(t-bin | mu_t), the CLUB net
            self.club_t = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                        nn.Linear(512, int(c["club_t_bins"])))
        if self.adapter is not None and "history" in self.kinds:   # decode() applies it to z before z_in
            raise ValueError("adapter is built for the future head")
        st = stats or {}
        self.register_buffer("lat_mean", torch.as_tensor(st.get("lat_mean", [0.0] * C), dtype=torch.float32))
        self.register_buffer("lat_std", torch.as_tensor(st.get("lat_std", [1.0] * C), dtype=torch.float32))
        self.register_buffer("act_mean", torch.as_tensor(st.get("act_mean", [0.0] * self.A), dtype=torch.float32))
        self.register_buffer("act_std", torch.as_tensor(st.get("act_std", [1.0] * self.A), dtype=torch.float32))

    # ------------------------------------------------------------------ inputs
    def norm_latent(self, lat):
        """Raw SD3 latents (..., C, h, w) -> standardised, flattened (..., C*h*w) float32."""
        x = (lat.float() - self.lat_mean[:, None, None]) / self.lat_std[:, None, None]
        return x.flatten(-3)

    def norm_action(self, a):
        return (a.float() - self.act_mean) / self.act_std

    @staticmethod
    def incoming(action):
        """a_{s-1} per frame, 0 at frame 0. action (B, S, A) = action taken at each frame of an episode row."""
        return torch.cat([torch.zeros_like(action[:, :1]), action[:, :-1]], 1)

    # ------------------------------------------------------------------ parts
    def pool_frames(self, x):
        """(..., C*h*w) standardised latents -> (..., d) FramePool tokens (cells as patches, channels as features)."""
        C = self.cfg["latent_channels"]
        return self.frame_pool(x.reshape(*x.shape[:-1], C, -1).transpose(-1, -2))

    def teacher_z(self, x, prev, ends, window=None):
        """z_t for each t in ends (B, n): teacher over frames 0..t of each row, left-padded to `window` and masked.
        x (B, S, D) standardised latents of one episode per row (frame 0 at index 0), prev (B, S, A) incoming
        actions. -> (B, n, d). A larger window gives the same z (padding is masked; rotary is relative)."""
        B, S, _ = x.shape
        W = int(window or self.window)
        n = ends.shape[1]
        idx = ends.unsqueeze(-1) - (W - 1) + torch.arange(W, device=ends.device)          # (B, n, W)
        mask = idx >= 0
        idx = idx.clamp(min=0)
        g = lambda v: torch.gather(v, 1, idx.reshape(B, -1, 1).expand(-1, -1, v.shape[-1])).view(B * n, W, -1)
        xs = self.pool_frames(x) if self.cfg["teacher_pool"] else x
        z = self.teacher.tokens(g(xs), g(prev).to(x.dtype), mask.view(B * n, W))
        return z.view(B, n, -1)

    def future_index(self, t, S):
        """Target and copy-baseline frame indices of the future head, (B, H*K) each, ordered (j, k): target x_{t+j+k},
        k = 1..K; copy = x_{t+j} (the newest real frame the output has seen)."""
        j = t.unsqueeze(1) + torch.arange(self.H, device=t.device)                           # (B, H)
        k = torch.arange(1, self.K + 1, device=t.device)
        tgt = (j.unsqueeze(-1) + k).reshape(len(t), -1).clamp(max=S - 1)
        copy = j.unsqueeze(-1).expand(-1, -1, self.K).reshape(len(t), -1).clamp(max=S - 1)
        return tgt, copy

    def decode(self, z, x, action, t, length, with_reward=False):
        """Predictions of x_{t+1} .. x_{t+W}: (B, W, D), and valid (B, W) = the target frame exists.
        Token j = (x_{t+j}, a_{t+j}); the output at token j has seen z, x_t..x_{t+j}, a_t..a_{t+j}.
        with_reward: also the reward logits of frames t+1 .. t+W (B, W), read from the same outputs (or from the
        reward's own trunk over the same tokens, reward_trunk="separate")."""
        B, S, _ = x.shape
        idx = t.unsqueeze(1) + torch.arange(self.H, device=t.device)                      # (B, H) frame t+j
        valid = (idx.unsqueeze(-1) + torch.arange(1, self.K + 1, device=t.device) < length[:, None, None])
        valid = valid.reshape(B, -1)                                                        # (B, H*K)
        aidx = (idx.unsqueeze(-1) + torch.arange(self.K, device=t.device)).clamp(max=S - 1)  # actions a_{t+j..t+j+K-1}
        idx = idx.clamp(max=S - 1)
        e = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        if self.cfg["dec_frame"] == "framepool":
            e = self.pool_frames(e)
        elif self.dec_k is not None:                                                         # pooled frame input
            W_ = e.shape[1]
            e = F.adaptive_avg_pool2d(e.reshape(B * W_, -1, self.hw, self.hw), self.dec_k).reshape(B, W_, -1)
        a = torch.gather(action, 1, aidx.reshape(B, -1, 1).expand(-1, -1, action.shape[-1])).reshape(B, idx.shape[1], -1)
        tok = self.dec_step_in(torch.cat([e, a.to(e.dtype)], -1))
        if self.adapter is not None:                                   # the decoder's (and reward's) read-out of z
            z = self.adapter(z)
        zm = self.z_in(z).view(B, self.M, self.dd).to(tok.dtype) if self.decoupled else z.unsqueeze(1)
        out = self.decoder(torch.cat([zm, tok], 1))[:, self.M:]                           # (B, H, dd)
        if with_reward:
            if hasattr(self, "rew_decoder"):
                tok_r = self.rew_step_in(torch.cat([e, a.to(e.dtype)], -1))
                out_r = self.rew_decoder(torch.cat([zm, tok_r], 1))[:, self.M:]
            else:
                out_r = out
            return self.to_latent(out).reshape(B, -1, self.D), valid, self.to_reward(out_r).squeeze(-1)
        return self.to_latent(out).reshape(B, -1, self.D), valid

    def nce(self, z, x, action, t, length):
        """Contrastive sufficiency term (see the module doc). Rows in consecutive groups of G share t.
        -> (loss, accuracy of picking the own memory over valid tokens, mean tau)."""
        G = int(self.cfg["nce_group"])
        B, S, _ = x.shape
        if B % G or not bool((t.view(-1, G) == t.view(-1, G)[:, :1]).all()):
            raise ValueError("nce needs rows in groups of nce_group sharing one t (grouped sampler)")
        n, H, K, dd, M = B // G, self.H, self.K, self.dd, self.M
        det = lambda mod: {k: v.detach() for k, v in mod.named_parameters()}
        with torch.no_grad():                                                 # frame / action tokens: data only
            idx = t.unsqueeze(1) + torch.arange(H, device=t.device)
            valid = (idx.unsqueeze(-1) + torch.arange(1, K + 1, device=t.device) < length[:, None, None])  # (B, H, K)
            aidx = (idx.unsqueeze(-1) + torch.arange(K, device=t.device)).clamp(max=S - 1)
            idx = idx.clamp(max=S - 1)
            e = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            if self.cfg["dec_frame"] == "framepool":
                e = functional_call(self.frame_pool, det(self.frame_pool), (e.reshape(B, H, self.cfg["latent_channels"], -1).transpose(-1, -2),))
            elif self.dec_k is not None:
                e = F.adaptive_avg_pool2d(e.reshape(B * H, -1, self.hw, self.hw), self.dec_k).reshape(B, H, -1)
            a = torch.gather(action, 1, aidx.reshape(B, -1, 1).expand(-1, -1, action.shape[-1])).reshape(B, H, -1)
            tok = functional_call(self.dec_step_in, det(self.dec_step_in), (torch.cat([e, a.to(e.dtype)], -1),))
            tgt_i, _ = self.future_index(t, S)
            target = torch.gather(x, 1, tgt_i.unsqueeze(-1).expand(-1, -1, x.shape[-1])).view(n, G, 1, H, K, -1)
        zm = (functional_call(self.z_in, det(self.z_in), (z,)) if self.decoupled else z.unsqueeze(1)).view(n, 1, G, M, dd)
        tg = tok.view(n, G, 1, H, dd).to(zm.dtype)

        v_all = valid.view(n, G, 1, H, K).float()

        def run(zm, tg, tgt, v):        # rows (group, i = frames [chunk of Gi], j = memory) -> per-token error
            Gi = tg.shape[1]
            inp = torch.cat([zm.expand(n, Gi, G, M, dd), tg.expand(n, Gi, G, H, dd)], -2).reshape(n * Gi * G, M + H, dd)
            out = functional_call(self.decoder, det(self.decoder), (inp,))[:, M:]
            pred = functional_call(self.to_latent, det(self.to_latent), (out,)).view(n, Gi, G, H, K, -1)
            err = (pred.float() - tgt).pow(2).mean(-1)                                          # (n, Gi, G, H, K)
            return (err * v).sum(-1) / v.sum(-1).clamp(min=1)
        CH = 2                                                     # frame rows per checkpointed chunk (memory)
        parts = []
        for i0 in range(0, G, CH):
            args_ = (zm, tg[:, i0:i0 + CH], target[:, i0:i0 + CH], v_all[:, i0:i0 + CH])
            parts.append(checkpoint(run, *args_, use_reentrant=False) if self.training else run(*args_))
        err = torch.cat(parts, 1)                                                                # (n, G, G, H)
        tau = self.nce_log_tau.exp().clamp(min=1e-4)
        logp = torch.log_softmax(-err / tau, dim=2)                                              # over candidates j
        eye = torch.eye(G, dtype=torch.bool, device=x.device).view(1, G, G, 1)
        own = logp.masked_select(eye.expand_as(logp)).view(n, G, H)                              # log p(j = i)
        vt = valid.any(-1).view(n, G, H).float()
        nt = vt.sum(-1).clamp(min=1)
        loss = -((own * vt).sum(-1) / nt).mean()
        with torch.no_grad():
            pick = (err.argmin(2) == torch.arange(G, device=x.device).view(1, G, 1)).float()
            acc = ((pick * vt).sum(-1) / nt).mean()
        return loss, acc, tau.detach()

    def decode_history(self, z, t):
        """P_z->history: predictions of x_{t-k}, k = 0..W-1, from z alone: (B, W, D), and valid (B, W) = k <= t."""
        B = z.shape[0]
        k = torch.arange(self.window, device=t.device)
        valid = k[None] <= t[:, None]
        q = self.hist_query.unsqueeze(0).expand(B, -1, -1).to(z.dtype)
        mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=z.device), valid], 1)
        out = self.hist_dec(torch.cat([z.unsqueeze(1), q], 1), mask=mask)[:, 1:]
        return (self.hist_out if hasattr(self, "hist_out") else self.to_latent)(out), valid

    def posterior(self, z, x_next, a, logvar=None):
        """f_post(z_t, x_{t+1}, a_t) -> z_{t+1} prediction (B, d).
        Gaussian memory: z = mu_t and logvar = log sigma_t^2 (the belief); -> (prediction of r_{t+1}, of its
        log-variance). The belief update is deterministic: no sample enters it."""
        tok = self.post_in(torch.cat([x_next, a.to(x_next.dtype)], -1))
        if self.gauss:
            zin = z + self.post_lv_in(logvar.to(z.dtype)).to(z.dtype)
            r_next = normalize_mem(self.post_trunk(torch.stack([zin, tok.to(zin.dtype)], 1))[:, 0])
            lv = self.post_logvar_head(r_next).float().clamp(self.cfg["logvar_min"], self.cfg["logvar_max"])
            return r_next, lv
        return normalize_mem(self.post_trunk(torch.stack([z, tok], 1))[:, 0])

    def logvar(self, r):
        """Teacher's log sigma^2 from the normalised register output r (..., d), clamped, float32."""
        return self.logvar_head(r).float().clamp(self.cfg["logvar_min"], self.cfg["logvar_max"])

    def variance_params(self):
        """Parameters of the Gaussian memory's noise and gain (trained only while the rate weight is > 0)."""
        if not self.gauss:
            return []
        return [self.mem_gain, *self.logvar_head.parameters(), *self.post_logvar_head.parameters(),
                *self.post_lv_in.parameters()]

    def modules_by_term(self):
        head = []
        if "future" in self.kinds:
            head += [self.dec_step_in, self.decoder, self.to_latent]
            if hasattr(self, "z_in"):
                head.append(self.z_in)
            if self.frame_pool is not None and not self.cfg["teacher_pool"]:
                head.append(self.frame_pool)
            if hasattr(self, "to_reward"):
                head.append(self.to_reward)
            if hasattr(self, "rew_decoder"):
                head += [self.rew_step_in, self.rew_decoder]
        if "history" in self.kinds:
            head += [self.hist_query_holder(), self.hist_dec, getattr(self, "hist_out", self.to_latent)]
        out = dict(teacher=self.teacher, decoder=nn.ModuleList(head),
                   posterior=nn.ModuleList([self.post_in, self.post_trunk]))
        if self.adapter is not None:                       # not part of "decoder": it trains while the decoder is frozen
            out["adapter"] = self.adapter
        if self.gauss:
            out["memory_noise"] = nn.ModuleList([self.logvar_head, self.post_logvar_head, self.post_lv_in])
        return out

    def hist_query_holder(self):
        m = nn.Module()
        m.q = self.hist_query                                                     # registers the shared Parameter
        return m

    # ------------------------------------------------------------------ training
    def forward(self, batch, diagnostics=False, nce=False, weights=None):
        """batch: latents (B, S, C, h, w) raw, action (B, S, A) raw (taken at each frame), length (B,), t (B,)
        with 0 <= t <= length - 2. Rows hold one episode each, frame 0 at index 0, padded after `length`.
        weights: optional per-step overrides of the term weights {"unif": alpha, "rate": lambda} (trainer schedules)."""
        c = self.cfg
        w = dict(unif=float(c["coef_unif"]), rate=float(c["coef_rate"]), club_t=float(c["coef_club_t"]))
        w.update(weights or {})
        x = self.norm_latent(batch["latents"])
        action = self.norm_action(batch["action"])
        length, t = batch["length"], batch["t"]
        B = x.shape[0]
        ar = torch.arange(B, device=x.device)
        ck = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if (self.training and c["checkpoint_activations"]) \
            else (lambda f, *a: f(*a))
        zz = ck(self.teacher_z, x, self.incoming(action), torch.stack([t, t + 1], 1))
        z_t, z_next = zz[:, 0], zz[:, 1]                 # z_next = the posterior's target r_{t+1} in both memories
        if self.gauss:                                   # belief (mu_t, log sigma_t^2); the decoder reads one sample
            lv = self.logvar(zz)                                                          # (B, 2, d) float32
            lv_t, lv_next = lv[:, 0], lv[:, 1]
            mu_t = self.mem_gain * z_t.float()
            z_t = mu_t + torch.exp(0.5 * lv_t) * torch.randn_like(mu_t)
            mem_t = mu_t                                 # the belief's centre: uniformity, probes, geometry metrics
        else:
            mem_t = z_t

        heads = {}
        rew = hasattr(self, "to_reward")
        for kind in self.kinds:                    # per head: prediction, valid targets, target and copy indices
            if kind == "history":
                pred, valid = ck(self.decode_history, z_t, t)
                tgt_i = (t.unsqueeze(1) - torch.arange(self.window, device=t.device)).clamp(min=0)   # x_{t-k}
                copy_i = t.unsqueeze(1).expand_as(tgt_i)          # copy baseline: the current frame x_t everywhere
            else:
                if rew:
                    pred, valid, r_logit = ck(self.decode, z_t, x, action, t, length, True)
                else:
                    pred, valid = ck(self.decode, z_t, x, action, t, length)
                tgt_i, copy_i = self.future_index(t, x.shape[1])  # copy baseline: repeat x_{t+j}
            target = torch.gather(x, 1, tgt_i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            vf = valid.float()
            n_valid = vf.sum(1).clamp(min=1)
            err = (pred.float() - target).pow(2).mean(-1)                                  # (B, W)
            loss_k = ((err * vf).sum(1) / n_valid).mean()
            if kind != "history" and "weight" in batch:     # per-target-frame weight, normalised over the batch
                wt = torch.gather(batch["weight"].float(), 1, tgt_i) * vf
                loss_k = (err * wt).sum() / wt.sum().clamp(min=1e-8)
            heads[kind] = dict(loss=loss_k, err=err, vf=vf, n=n_valid, target=target, copy_i=copy_i)
        dec_loss = sum(h["loss"] for h in heads.values())
        terms_extra = {}
        if rew:                                                # reward of frame t+j+1, same targets as the future head
            hf = heads["future"]
            VR = ((t.unsqueeze(1) + torch.arange(self.H, device=t.device) + 1) < length.unsqueeze(1)).float()   # (B, H)
            NR = VR.sum(1).clamp(min=1)                                    # reward of x_{t+j+1}: the frame exists
            fi = (t.unsqueeze(1) + torch.arange(self.H, device=t.device) + 1).clamp(max=x.shape[1] - 1)
            r_tgt = torch.gather(batch["reward"].float(), 1, fi)
            if c["reward_loss"] == "mse":                                  # real-valued reward (OGBar reward_tilt)
                bce = (r_logit.float() - r_tgt).pow(2)
            else:
                bce = F.binary_cross_entropy_with_logits(r_logit.float(), r_tgt, reduction="none")
            if c["reward_loss"] == "focal":
                w = (1 - torch.exp(-bce)).pow(float(c["focal_gamma"])) * VR          # (1 - p_right)^gamma
                reward = (w * bce).sum() / w.detach().sum().clamp(min=1e-8)
            else:
                reward = ((bce * VR).sum(1) / NR).mean()
            terms_extra["reward"] = reward
            # reveal targets: frame t+j+1 right after a lift action begins at t+j (the cup is still down at t+j), so
            # the answer can only come from memory
            raw = batch["action"]
            lift = (raw.abs().sum(-1) > 0)
            onset = lift & ~torch.cat([torch.zeros_like(lift[:, :1]), lift[:, :-1]], 1)
            reveal = torch.gather(onset, 1, (fi - 1).clamp(min=0)) & VR.bool()

        gstats = {}
        if self.gauss:              # deterministic belief update: (mu_t, lv_t, x_{t+1}, a_t) -> (r_{t+1}, lv_{t+1})
            r_post, lv_post = self.posterior(mu_t, x[ar, t + 1], action[ar, t], logvar=lv_t)
            post_mu = (r_post.float() - z_next.float()).pow(2).mean()                      # live targets, as before
            post_lv = (lv_post - lv_next).pow(2).mean()
            post = post_mu + post_lv
            gstats = dict(post_mu=post_mu.detach(), post_lv=post_lv.detach())
        else:
            z_post = self.posterior(z_t, x[ar, t + 1], action[ar, t])
            post = (z_post.float() - z_next.float()).pow(2).mean()                         # live target
        unif = uniformity_loss(mem_t, sample=int(c["unif_sample"])) if (w["unif"] > 0 or diagnostics) \
            else mem_t.sum() * 0.0
        total = c["coef_decoder"] * dec_loss + c["coef_post"] * post + w["unif"] * unif
        if rew:
            total = total + c["coef_reward"] * reward
        if c["rate"] != "none":                         # the rate always gets logged; it is trained only if weighted
            with torch.set_grad_enabled(torch.is_grad_enabled() and w["rate"] > 0):
                if c["rate"] == "det":
                    rate = rate_det(z_t, c["rate_sigma"])
                elif c["rate"] == "mc":
                    rate = rate_mc(z_t, mu_t, lv_t)
                else:
                    rate = rate_kl(mu_t, lv_t)
            terms_extra["rate"] = rate
            if w["rate"] > 0:
                total = total + w["rate"] * rate
        if c["coef_club_t"] > 0:
            # CLUB (Cheng et al. 2020) upper bound on I(mu_t; t) with y = the elapsed-step bin, q(y | mu) categorical:
            # E[log q(t_i | mu_i)] - E_i E_{t ~ p(t)}[log q(t | mu_i)], p(t) = the batch's bin histogram. q is trained by
            # its own cross-entropy on detached mu; the bound's gradient reaches the memory only (q's weights detached).
            nb = int(c["club_t_bins"])
            tb = (t * nb // self.window).clamp(max=nb - 1)
            m = mem_t.float()
            q_ce = F.cross_entropy(self.club_t(m.detach()).float(), tb)
            logp = F.log_softmax(functional_call(self.club_t, {k: v.detach() for k, v in self.club_t.named_parameters()},
                                                 (m,)).float(), -1)
            pt = torch.bincount(tb, minlength=nb).float(); pt = pt / pt.sum()
            club_t = (logp.gather(1, tb[:, None])[:, 0] - (logp * pt).sum(-1)).mean()
            total = total + q_ce + w["club_t"] * club_t
            terms_extra["club_t"] = club_t; terms_extra["club_t_q_ce"] = q_ce
            gstats["club_t_q_acc"] = (logp.argmax(-1) == tb).float().mean().detach()
        if nce and c["coef_nce"] > 0:                           # grouped training batches only (validation skips it)
            nce_loss, nce_acc, nce_tau = self.nce(z_t, x, action, t, length)
            total = total + c["coef_nce"] * nce_loss
            terms_extra["nce"] = nce_loss

        with torch.no_grad():
            var = z_next.float().var(0).sum().clamp(min=1e-8) / z_next.shape[-1]
            post_fit = gstats["post_mu"] if self.gauss else post.detach()
            r_t = zz[:, 0]
            metrics = dict(post_r2=1 - post_fit / var,
                           teacher_step_change=(z_next.float() - r_t.float()).pow(2).mean() / var,
                           z_spread=mem_t.float().var(0).mean(), **gstats)  # 0 = the same memory for every anchor
            if self.gauss:
                sig = torch.exp(0.5 * lv_t)
                metrics["sigma_med"] = sig.median()
                metrics["gain_mean"] = self.mem_gain.detach().abs().mean()
            if self.adapter is not None:
                metrics["adapter_gate"] = torch.tanh(self.adapter.gate.detach())
            if diagnostics:                              # geometry and information of the batch's memories
                for s in c["rate_log_sigmas"]:
                    metrics[f"rate_det_s{float(s):.2f}"] = rate_det(mem_t, float(s))
                if self.gauss:
                    metrics["rate_mc"] = rate_mc(z_t, mu_t, lv_t)
                    metrics["rate_kl"] = rate_kl(mu_t, lv_t)
                    info = channel_info(mu_t, lv_t)
                    metrics["chan_info_sum"] = info.sum()
                    metrics["active_dims"] = (info > 0.01).float().sum()
                    metrics["active_dims_0p1"] = (info > 0.1).float().sum()
            for kind, h in heads.items():
                sfx = "" if len(heads) == 1 else f"_{kind}"
                copy = torch.gather(x, 1, h["copy_i"].unsqueeze(-1).expand(-1, -1, x.shape[-1]))
                copy_err = (copy - h["target"]).pow(2).mean(-1)
                metrics[f"decoder_copy_baseline{sfx}"] = ((copy_err * h["vf"]).sum(1) / h["n"]).mean()
                metrics[f"future_frames{sfx}"] = h["vf"].sum(1).mean()
                if len(heads) > 1:
                    metrics[f"decoder{sfx}"] = h["loss"].detach()
                if diagnostics:                                           # does the head use z? swap anchors' z
                    pred_o = (self.decode_history(z_t.roll(1, 0), t) if kind == "history"
                              else self.decode(z_t.roll(1, 0), x, action, t, length))[0]
                    err_o = (pred_o.float() - h["target"]).pow(2).mean(-1)
                    metrics[f"memory_gain{sfx}"] = (((err_o - h["err"]) * h["vf"]).sum(1) / h["n"]).mean()
                    if kind != "history" and "weight" in batch:          # the same on the up-weighted frames only
                        hw = (torch.gather(batch["weight"].float(), 1,
                                           self.future_index(t, x.shape[1])[0]) > 1).float() * h["vf"]
                        metrics[f"memory_gain_weighted{sfx}"] = ((err_o - h["err"]) * hw).sum() / hw.sum().clamp(min=1)
            if nce and c["coef_nce"] > 0:
                metrics["nce_acc"] = nce_acc
                metrics["nce_tau"] = nce_tau
                metrics["nce_bound_nats"] = math.log(int(c["nce_group"])) - nce_loss.detach()
            if rew and c["reward_loss"] == "mse":                      # regression: R^2 and the z-swap gain
                se = (r_logit.float() - r_tgt).pow(2)
                metrics["reward_r2"] = 1 - ((se * VR).sum() / VR.sum()) / r_tgt[VR.bool()].var().clamp(min=1e-8)
                if diagnostics:
                    r_o = self.decode(z_t.roll(1, 0), x, action, t, length, True)[2]
                    metrics["reward_memory_gain"] = (((r_o.float() - r_tgt).pow(2) - se) * VR).sum() / VR.sum()
            elif rew:
                hit = ((r_logit.float() > 0).float() == r_tgt).float()
                nr = reveal.float().sum().clamp(min=1)
                metrics["reward_acc"] = ((hit * VR).sum(1) / NR).mean()
                metrics["reward_reveal_acc"] = (hit * reveal).sum() / nr          # the memory-dependent frames
                metrics["reward_reveal_bce"] = (bce.detach() * reveal).sum() / nr  # loss on those frames (nats)
                metrics["reward_reveal_n"] = reveal.float().sum()
                metrics["reward_reveal_frac1"] = (r_tgt * reveal).sum() / nr
                if diagnostics:                                                   # the same with another anchor's z
                    r_o = self.decode(z_t.roll(1, 0), x, action, t, length, True)[2]
                    metrics["reward_reveal_acc_swapz"] = (((r_o.float() > 0).float() == r_tgt).float()
                                                          * reveal).sum() / nr
        return total, dict(decoder=dec_loss, post=post, unif=unif, **terms_extra), metrics

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def memory_all_frames(self, latents, action, window=None):
        """z_t for every frame t of ONE episode: latents (T, C, h, w) raw, action (T, A) raw -> (T, d).
        window defaults to max(self.window, T) so prefixes longer than training are encoded whole."""
        T = latents.shape[0]
        x = self.norm_latent(latents)[None]
        prev = self.incoming(self.norm_action(action)[None])
        ends = torch.arange(T, device=x.device)[None]
        r = self.teacher_z(x, prev, ends, window=max(self.window, T))[0]
        return self.mem_gain * r.float() if self.gauss else r              # Gaussian memory: the belief's centre mu_t

    @torch.no_grad()
    def belief_all_frames(self, latents, action, window=None):
        """Gaussian memory: (mu_t, log sigma_t^2) for every frame t of ONE episode, each (T, d) float32."""
        if not self.gauss:
            raise RuntimeError("belief_all_frames needs memory='gauss'")
        T = latents.shape[0]
        x = self.norm_latent(latents)[None]
        prev = self.incoming(self.norm_action(action)[None])
        ends = torch.arange(T, device=x.device)[None]
        r = self.teacher_z(x, prev, ends, window=max(self.window, T))[0]
        return self.mem_gain * r.float(), self.logvar(r)


def smt_from_checkpoint(path, map_location="cpu"):
    """SmtSD3 from a scripts/train_smt_sd3.py checkpoint (latest.pt / final.pt), weights loaded, eval mode."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = ck["config"]["model"]
    model = SmtSD3(m["action_dim"], m["window"], stats=m["stats"], **m["cfg"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    if ck.get("partial"):              # stage checkpoint with the teacher + memory heads only (rate annealing probes)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        model.partial = True           # only teacher_z / memory_all_frames / belief_all_frames are meaningful
    else:
        model.load_state_dict(sd)
    return model.eval(), ck
