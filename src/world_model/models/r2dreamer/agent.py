"""Offline, world-model-only Dreamer."""
import torch
from torch.amp import GradScaler, autocast

from .bridge import Dreamer


def masked_mean(x, mask):
    """Mean of x (B, T) over the steps where mask (B, T) is True; padded steps get zero weight."""
    w = mask.to(x.dtype)
    return (x * w).sum() / w.sum().clamp(min=1.0)


class OfflineDreamer(Dreamer):
    """Dreamer trained on a fixed dataset: world model only.

    Keeps the recipe's world-model losses (dyn/rep KL + the representation loss) and
    drops everything that needs reward or a policy (rew, con, policy, value, repval).
    Representation loss, as in the native recipe:
        rep_loss="r2dreamer"  Barlow term between latent features and encoder embeddings (no decoder)
        rep_loss="dreamer"    DreamerV3: pixel reconstruction through the native decoder
    Dreamer.update() -- LaProp, AGC, GradScaler, LR warmup, torch.compile -- is inherited
    unchanged. The unused actor/critic/reward/cont heads are still built by
    Dreamer.__init__ but never receive gradients, and LaProp and AGC skip them.
    """

    def __init__(self, config, obs_space, act_space):
        if config.rep_loss not in ("r2dreamer", "dreamer"):
            # the other variants' losses are not ported to wm_losses()
            raise ValueError(f"OfflineDreamer supports rep_loss 'r2dreamer' or 'dreamer', got {config.rep_loss!r}")
        # mixed-precision dtype of the update ("float16" = the native recipe, with GradScaler; "bfloat16" needs no
        # loss scaling) and gradient accumulation (accum_steps equal chunks of the batch, one optimizer step:
        # the same update as the whole batch, see update())
        amp = str(config.get("amp_dtype", "float16"))
        if amp not in ("float16", "bfloat16"):
            raise ValueError(f"amp_dtype must be float16 or bfloat16, got {amp!r}")
        self.amp_dtype = getattr(torch, amp)
        self.accum_steps = int(config.get("accum_steps", 1))
        super().__init__(config, obs_space, act_space)
        if self.amp_dtype is torch.bfloat16:
            self._scaler = GradScaler(enabled=False)   # bf16 has fp32's range: no loss scaling

    def wm_losses(self, data, initial):
        """World-model losses for one batch; Dreamer._cal_grad up to where the actor-critic starts.

        If data has a "mask" (B, T) (True = real step, False = padding after the episode's end),
        every loss term and metric is averaged over the real steps only, so padded steps contribute
        exactly zero. Padding sits after the last real step and the RSSM is causal, so it cannot
        reach the real steps' latents either. Without a mask this is the native recipe unchanged.
        """
        # data: dict of (B, T, *), initial: (stoch: (B, S, K), deter: (B, D))
        B, T = data.shape
        mask = data["mask"] if "mask" in data.keys() else None
        # (B, T) -> scalar: plain mean, or mean over the unmasked steps
        mean = torch.mean if mask is None else (lambda x: masked_mean(x, mask))
        # (B, T, E)
        embed = self.encoder(data)
        # (B, T, S, K), (B, T, D), (B, T, S, K)
        post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"])
        # (B, T, S, K)
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses = {"dyn": mean(dyn_loss), "rep": mean(rep_loss)}
        metrics = {
            "dyn_entropy": mean(self.rssm.get_dist(prior_logit).entropy()),
            "rep_entropy": mean(self.rssm.get_dist(post_logit).entropy()),
        }

        if self.rep_loss == "dreamer":
            # DreamerV3 reconstruction, as in Dreamer._cal_grad (rep_loss == "dreamer"); log_prob is (B, T)
            losses.update({key: mean(-dist.log_prob(data[key]))
                           for key, dist in self.decoder(post_stoch, post_deter).items()})
            return losses, metrics, (post_stoch, post_deter)

        # Barlow Twins redundancy reduction between latent features and encoder embeddings,
        # verbatim from Dreamer._cal_grad (rep_loss == "r2dreamer"); with a mask the batch
        # statistics and the cross-correlation run over the real steps only
        # (B, T, F)
        feat = self.rssm.get_feat(post_stoch, post_deter)
        # (B*T, E)
        x1 = self.prj(feat.reshape(B * T, -1))
        x2 = embed.reshape(B * T, -1).detach()  # this detach is important
        if mask is None:
            x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
            c = torch.mm(x1_norm.T, x2_norm) / (B * T)
        else:
            # (B*T, 1)
            w = mask.reshape(B * T, 1).to(x1.dtype)
            n = w.sum().clamp(min=2.0)

            def standardize(x):
                mu = (x * w).sum(0) / n
                var = ((x - mu).pow(2) * w).sum(0) / (n - 1)  # unbiased, like torch.std
                return (x - mu) / (var.sqrt() + 1e-8) * w

            c = torch.mm(standardize(x1).T, standardize(x2)) / n
        invariance_loss = (torch.diagonal(c) - 1.0).pow(2).sum()
        off_diag_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
        redundancy_loss = c[off_diag_mask].pow(2).sum()
        losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss
        return losses, metrics, (post_stoch, post_deter)

    def update(self, replay_buffer):
        """Dreamer.update() with a configurable autocast dtype and gradient accumulation.

        The native recipe (float16, one chunk) runs Dreamer.update() itself. Otherwise the batch is split into
        accum_steps equal chunks along B; chunk i's loss is its masked mean (over its n_i real steps) times
        n_i / N (N = real steps in the whole batch), so the summed gradients equal the whole batch's masked-mean
        gradient. Then the same unscale / AGC / step / scheduler sequence as Dreamer.update().
        """
        if self.amp_dtype is torch.float16 and self.accum_steps == 1:
            return super().update(replay_buffer)
        data, index, initial = replay_buffer.sample()
        p_data = self.preprocess(data)
        self._update_slow_target()
        n = self.accum_steps
        B, T = p_data.shape
        if B % n:
            raise ValueError(f"batch {B} is not divisible by accum_steps {n}")
        b = B // n
        mask = p_data["mask"] if "mask" in p_data.keys() else torch.ones(B, T, dtype=torch.bool, device=self.device)
        total = mask.sum().clamp(min=1)
        mets, acc, posts = {}, {}, []
        params = list(self._named_params.values())
        for i in range(n):
            sl = slice(i * b, (i + 1) * b)
            chunk = p_data[sl].clone()
            if n > 1:
                chunk["loss_w"] = (mask[sl].sum() / total).to(torch.float32).expand(b, T).contiguous()
            init = tuple(x[sl] for x in initial)
            torch.compiler.cudagraph_mark_step_begin()
            with autocast(device_type=self.device.type, dtype=self.amp_dtype):
                post, m = self._cal_grad(chunk, init)
            posts.append(tuple(x.detach().clone() for x in post))   # clone: cudagraph outputs get overwritten
            w = float(mask[sl].sum() / total) if n > 1 else 1.0
            for k, v in m.items():   # clone: cudagraph outputs are overwritten by the next replay
                mets[k] = mets.get(k, 0.0) + v.detach().float().clone() * w
            if n > 1:
                # with torch.compile(mode="reduce-overhead") the grads live in the cudagraph pool and the next
                # chunk's replay overwrites them: move each chunk's grads out and sum them here
                for p in params:
                    if p.grad is not None:
                        acc[p] = acc[p] + p.grad.detach().clone() if p in acc else p.grad.detach().clone()
                        p.grad = None
        for p, g in acc.items():
            p.grad = g
        if n > 1:   # the chunks' losses carry their weight already; report the unweighted batch total
            mets["opt/loss"] = sum(mets[f"loss/{k}"] * self._loss_scales[k] for k in self._loss_scales
                                   if f"loss/{k}" in mets)
        self._scaler.unscale_(self._optimizer)
        self._agc(self._named_params.values())
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        mets["opt/grad_scale"] = self._scaler.get_scale()
        # as Dreamer.update(): hand the posterior latents back to the buffer (replay context / carried state)
        replay_buffer.update(index, torch.cat([p[0] for p in posts]), torch.cat([p[1] for p in posts]))
        return mets

    def _cal_grad(self, data, initial):
        losses, metrics, post = self.wm_losses(data, initial)
        total_loss = sum(v * self._loss_scales[k] for k, v in losses.items())
        if "loss_w" in data.keys():   # gradient accumulation: this chunk's share of the batch (update())
            total_loss = total_loss * data["loss_w"][0, 0]
        self._scaler.scale(total_loss).backward()
        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics["opt/loss"] = total_loss
        return post, metrics


class BatchAsBuffer:
    """Stands in for r2dreamer's replay Buffer so Dreamer.update() runs unmodified on a DataLoader batch.

    Dreamer.update() calls sample() once, then update() with the posterior latents (B, T, ...). Only the last
    step's latents are kept (`last`), as float32 copies: the state a sequential-TBPTT stream carries into its next
    chunk (R2DreamerWM(carry_state=True)). Whole-episode windows ignore them.
    """

    def __init__(self, data, initial):
        self._data, self._initial = data, initial
        self.last = None

    def sample(self):
        return self._data, None, self._initial

    def update(self, index, stoch, deter):
        self.last = (stoch[:, -1].detach().float().clone(), deter[:, -1].detach().float().clone())
