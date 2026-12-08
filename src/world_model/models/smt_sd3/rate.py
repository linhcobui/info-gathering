"""Rate (information) terms for a one-token memory (docs/RATE_ANNEALING.md, docs/RATE_ANNEALING_GAUSSIAN.md).

Every estimate here is over ONE batch of B memories, one per history h_i (an (episode, t) anchor), in nats.
All of them run in float32 with autocast off: they are sums of many large terms (the Gaussian ones reach ~1e5 nats
at small noise), where bf16 would lose everything.

    rate_det(z, sigma)       deterministic code, read at resolution sigma on the unit sphere:
                             I_sigma = mean_i -log[ 1/(B-1) sum_{j != i} exp(-|u_i - u_j|^2 / (2 sigma^2)) ],  u = z/|z|.
                             With j = i included this would be Kolchinsky & Tracey's pairwise-KL upper bound on the
                             batch-level I(h; u + eps), eps ~ N(0, sigma^2 I) (arXiv v4 Eqs. 17-18); leaving j = i out
                             removes its log B cap, so this is a heuristic rate at resolution sigma, not their bound.
    rate_mc(z, mu, logvar)   Gaussian memory z_i ~ N(mu_i, diag exp(logvar_i)), one sample per history:
                             I = mean_i [ log q(z_i|h_i) - log 1/(B-1) sum_{j != i} q(z_i|h_j) ]
                             (the leave-one-out upper-bound form of Poole et al. 2019, Eq. 13; "L1Out" is Cheng et al. 2020's name; the batch's other posteriors stand in
                             for the marginal q(z), as the "mix" estimator did for b in docs/CARRIED_B.md).
    rate_kl(mu, logvar)      mean_i KL( N(mu_i, diag exp(logvar_i)) || N(0, I) ) = I(h; z) + KL(q(z) || N(0, I)):
                             the classical VIB upper bound (Alemi et al. 2017 give the inequality; the equality,
                             with I between the data index and z, is Hoffman & Johnson 2016, Eq. 12).
    channel_info(mu, logvar) per-dimension Gaussian-channel information 0.5 log(1 + Var_i(mu_iu) / mean_i sigma_iu^2):
                             the information dimension u could carry if its means were Gaussian; a dimension is
                             "active" when this exceeds a threshold (cf. Burda et al. 2016's active units, which use
                             Var_i(mu_iu) against a unit prior).
"""
import math

import torch
import torch.nn.functional as F


def _no_autocast(t):
    return torch.autocast(t.device.type, enabled=False)


def rate_det(z, sigma):
    """z (B, d) deterministic codes -> scalar I_sigma in nats (leave-one-out, unit-normalised codes)."""
    with _no_autocast(z):
        u = F.normalize(z.float(), dim=-1)
        B = u.shape[0]
        d2 = (u[:, None, :] - u[None, :, :]).pow(2).sum(-1)                    # exact squared distances (B, B)
        logk = -d2 / (2.0 * float(sigma) ** 2)
        eye = torch.eye(B, dtype=torch.bool, device=u.device)
        logk = logk.masked_fill(eye, float("-inf"))
        return -(torch.logsumexp(logk, 1) - math.log(B - 1)).mean()


def gauss_logq(z, mu, logvar):
    """log q(z_i | h_j) up to the shared constant -d/2 log(2 pi): (B, B), row i = sample, column j = history."""
    diff = z[:, None, :] - mu[None, :, :]                                         # (B, B, d)
    return -0.5 * (diff.pow(2) * torch.exp(-logvar)[None] + logvar[None]).sum(-1)


def rate_mc(z, mu, logvar):
    """z, mu, logvar (B, d), z_i ~ N(mu_i, exp(logvar_i)) -> scalar leave-one-out estimate of I(h; z) in nats."""
    with _no_autocast(z):
        z, mu, lv = z.float(), mu.float(), logvar.float()
        B = z.shape[0]
        logq = gauss_logq(z, mu, lv)
        own = logq.diagonal()
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        other = torch.logsumexp(logq.masked_fill(eye, float("-inf")), 1) - math.log(B - 1)
        return (own - other).mean()


def rate_kl(mu, logvar):
    """mean_i KL(N(mu_i, exp(logvar_i)) || N(0, I)) in nats, summed over dimensions."""
    with _no_autocast(mu):
        mu, lv = mu.float(), logvar.float()
        return 0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv).sum(-1).mean()


def channel_info(mu, logvar):
    """(d,) per-dimension 0.5 log(1 + Var_batch(mu_u) / mean_batch(sigma_u^2)) in nats."""
    with _no_autocast(mu):
        mu, lv = mu.float(), logvar.float()
        return 0.5 * torch.log1p(mu.var(0) / lv.exp().mean(0).clamp(min=1e-12))
