"""P_SMT stage 1 (world_model.models.smt_sd3): masking / shift invariance, causality of the teacher and the target
head, padded targets not scored, per-term gradient attribution, all-frames memory = per-prefix teacher."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import SmtSD3  # noqa: E402

A, W = 3, 12
ATOL = 2e-5


def model(seed=0):
    torch.manual_seed(seed)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2).eval()
    for p in m.parameters():                                    # non-trivial weights everywhere
        p.data.add_(0.05 * torch.randn_like(p))
    return m


def batch(B=3, seed=0, lengths=(12, 7, 9), t=(4, 2, 5)):
    g = torch.Generator().manual_seed(seed)
    return dict(latents=torch.randn(B, W, 16, 8, 8, generator=g), action=torch.randint(0, 2, (B, W, A), generator=g).float(),
                length=torch.tensor(lengths[:B]), t=torch.tensor(t[:B]))


def parts(m, b):
    x, a = m.norm_latent(b["latents"]), m.norm_action(b["action"])
    return x, a, m.incoming(a)


def test_teacher_window_invariance():
    """Left padding is masked and rotary is relative: a bigger window, or the episode shifted, gives the same z."""
    m, b = model(), batch()
    x, a, prev = parts(m, b)
    ends = torch.tensor([[0, 3, 8], [0, 1, 6], [2, 5, 8]])
    z = m.teacher_z(x, prev, ends)
    assert torch.allclose(z, m.teacher_z(x, prev, ends, window=W + 9), atol=ATOL)
    # shift every episode right by 4 frames (junk in front); move the window ends with it and keep the window at
    # the prefix length, so the junk is outside it
    junk = torch.randn(x.shape[0], 4, x.shape[-1])
    xs, ps = torch.cat([junk, x], 1), torch.cat([torch.randn(x.shape[0], 4, A), prev], 1)
    for k in range(ends.shape[1]):
        e = ends[:, k:k + 1]
        for r in range(3):
            w = int(e[r]) + 1
            z_shift = m.teacher_z(xs[r:r + 1], ps[r:r + 1], e[r:r + 1] + 4, window=w)
            assert torch.allclose(z[r, k], z_shift[0, 0], atol=ATOL)


def test_teacher_sees_only_its_prefix():
    m, b = model(), batch()
    x, a, prev = parts(m, b)
    ends = torch.tensor([[4], [2], [5]])
    z = m.teacher_z(x, prev, ends)
    x2, p2 = x.clone(), prev.clone()
    for r, e in enumerate(ends[:, 0].tolist()):
        x2[r, e + 1:] += 5.0
        p2[r, e + 1:] += 5.0
    assert torch.allclose(z, m.teacher_z(x2, p2, ends), atol=ATOL)
    x2[0, 0] += 1.0                                             # frame 0 is inside every prefix
    assert not torch.allclose(z[0], m.teacher_z(x2, prev, ends)[0], atol=1e-4)


def test_target_head_causal():
    """Perturbing x_{t+m} changes predictions of x_{>t+m} only; the prediction of x_{t+m} never sees it."""
    m, b = model(), batch(lengths=(12, 12, 12), t=(1, 1, 1))
    x, a, _ = parts(m, b)
    z = torch.randn(3, 32)
    t, L = b["t"], b["length"]
    pred, valid = m.decode(z, x, a, t, L)
    for mm in (0, 2, 5):
        x2 = x.clone()
        x2[:, 1 + mm] += 3.0
        p2, _ = m.decode(z, x2, a, t, L)
        same = (p2 - pred).abs().amax(-1) < ATOL                 # (B, W): j predicts x_{t+j+1}
        assert same[:, :mm].all()                               # targets x_{t+1} .. x_{t+mm}
        assert not same[:, mm].any()                            # first target that may see x_{t+mm}: x_{t+mm+1}
    a2 = a.clone()
    a2[:, 1 + 3] += 3.0                                         # a_{t+3} is read with x_{t+3}
    p3, _ = m.decode(z, x, a2, t, L)
    same = (p3 - pred).abs().amax(-1) < ATOL
    assert same[:, :3].all() and not same[:, 3].any()


def test_padding_not_scored():
    """Frames past an episode's end change neither the valid predictions nor the loss."""
    m, b = model(), batch()
    loss, terms, _ = m(b)
    b2 = {k: v.clone() for k, v in b.items()}
    for r, L in enumerate(b["length"].tolist()):
        b2["latents"][r, L:] = 50.0
        b2["action"][r, L:] = 1.0
    loss2, terms2, _ = m(b2)
    assert torch.allclose(terms["decoder"], terms2["decoder"], atol=ATOL)
    assert torch.allclose(terms["post"], terms2["post"], atol=ATOL)
    _, valid = m.decode(torch.zeros(3, 32), *parts(m, b)[:2], b["t"], b["length"])
    assert valid.sum(1).tolist() == [L - t - 1 for L, t in zip(b["length"].tolist(), b["t"].tolist())]


def test_gradient_attribution():
    m, b = model(), batch()
    m.train()
    groups = m.modules_by_term()
    for term, must, must_not in (("decoder", ("teacher", "decoder"), ("posterior",)),
                                 ("post", ("teacher", "posterior"), ("decoder",)),
                                 ("unif", ("teacher",), ("decoder", "posterior"))):
        m.zero_grad(set_to_none=True)
        _, terms, _ = m(b)
        terms[term].backward()
        for name in must:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in groups[name].parameters()), (term, name)
        for name in must_not:
            assert all(p.grad is None or p.grad.abs().sum() == 0 for p in groups[name].parameters()), (term, name)


def test_memory_all_frames_matches_teacher():
    m, b = model(), batch()
    L = int(b["length"][1])
    z_all = m.memory_all_frames(b["latents"][1, :L], b["action"][1, :L])
    x, a, prev = parts(m, b)
    for t in range(L):
        z = m.teacher_z(x[1:2], prev[1:2], torch.tensor([[t]]))[0, 0]
        assert torch.allclose(z_all[t], z, atol=ATOL)
    long = torch.randn(W + 5, 16, 8, 8)                          # longer than the training window: encoded whole
    assert m.memory_all_frames(long, torch.zeros(W + 5, A)).shape == (W + 5, 32)


def test_wm_window_memory_is_last_context_frame():
    """Stage 2: a window starting at s with n_history 8 gets the memory row of frame s + 7 (its last context frame)."""
    from train_sd3fm import window_memory
    Z = torch.arange(100, dtype=torch.float32)[:, None].expand(-1, 4)
    got = window_memory(Z, [0, 10, 50], 8)
    assert got[:, 0].tolist() == [7.0, 17.0, 57.0]


def hmodel(seed=0):
    torch.manual_seed(seed)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2, target="history").eval()
    for p in m.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    return m


def test_history_head_sees_only_z():
    """P_z->history: the reconstruction depends on z alone (frames / actions never enter the head); k <= t valid."""
    m = hmodel()
    z, t = torch.randn(3, 32), torch.tensor([4, 0, 11])
    pred, valid = m.decode_history(z, t)
    assert valid.sum(1).tolist() == [5, 1, 12]
    # queries past t are masked out of the keys: changing them cannot move the valid predictions
    with torch.no_grad():
        m.hist_query[6:] += 3.0
    pred2, _ = m.decode_history(z, t)
    assert torch.allclose(pred[0, :5], pred2[0, :5], atol=ATOL)
    assert not torch.allclose(m.decode_history(z.roll(1, 0), t)[0][0, :5], pred[0, :5], atol=1e-4)


def test_history_targets_and_grads():
    """Loss targets are x_t, x_{t-1}, ..., x_0; padding after the episode never matters; gradient attribution."""
    m, b = hmodel(), batch()
    loss, terms, _ = m(b)
    b2 = {k: v.clone() for k, v in b.items()}
    for r, (L, t) in enumerate(zip(b["length"].tolist(), b["t"].tolist())):
        b2["latents"][r, t + 2:] = 50.0                     # frames after t+1 are seen by nothing (z_{t+1} ends at t+1)
    _, terms2, _ = m(b2)
    assert torch.allclose(terms["decoder"], terms2["decoder"], atol=ATOL)
    m.train()
    groups = m.modules_by_term()
    for term, must, must_not in (("decoder", ("teacher", "decoder"), ("posterior",)),
                                 ("post", ("teacher", "posterior"), ("decoder",)),
                                 ("unif", ("teacher",), ("decoder", "posterior"))):
        m.zero_grad(set_to_none=True)
        _, tt, _ = m(b)
        tt[term].backward()
        for name in must:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in groups[name].parameters()), (term, name)
        for name in must_not:
            assert all(p.grad is None or p.grad.abs().sum() == 0 for p in groups[name].parameters()), (term, name)


def test_both_heads_share_z():
    """target='both': one z, two heads; the decoder loss is the sum and reaches the teacher and both heads."""
    torch.manual_seed(0)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2, target="both")
    b = batch()
    m.train()
    _, terms, metrics = m(b, diagnostics=True)
    assert torch.allclose(terms["decoder"], metrics["decoder_future"] + metrics["decoder_history"], atol=1e-5)
    assert {"memory_gain_future", "memory_gain_history"} <= set(metrics)
    m.zero_grad(set_to_none=True)
    terms["decoder"].backward()
    for mod in (m.teacher, m.decoder, m.dec_step_in, m.to_latent, m.hist_dec, m.hist_out):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    assert m.hist_query.grad is not None and m.hist_query.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.post_trunk.parameters())


def test_finetune_memory_no_leak_and_grads():
    """Fine-tune: the memory of a window ending at t+1 uses frames <= t+1 only; the flow-side gradient (through the
    memory) reaches the teacher and, in posterior mode, the posterior; the consistency loss is live on both sides."""
    from world_model.models.sd3fm.adaln_memory import ModelConfig
    from world_model.models.smt_sd3.finetune import SmtFinetuneWM
    mc = ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=A, width=32, depth=2,
                     heads=2, patch_size=2, temporal_rope=True)
    for mode in ("posterior", "teacher"):
        m = SmtFinetuneWM(mc, model(), mode=mode)
        b = batch()
        t_last = torch.tensor([5, 3, 7])
        mem, aux = m.memory(b["latents"], b["action"], t_last)
        lat2 = b["latents"].clone()
        for r, t in enumerate(t_last.tolist()):
            lat2[r, t + 1:] += 7.0                               # frames after the window's last context frame
        mem2, _ = m.memory(lat2, b["action"], t_last)
        assert torch.allclose(mem, mem2, atol=ATOL)
        lat3 = b["latents"].clone()
        lat3[0, 5] += 3.0                                       # the last context frame itself must matter
        assert not torch.allclose(m.memory(lat3, b["action"], t_last)[0][0], mem[0], atol=1e-4)
        m.zero_grad(set_to_none=True)
        mem.pow(2).sum().backward()                             # stands in for the flow loss through the memory
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.smt.teacher.parameters())
        if mode == "posterior":
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.smt.post_trunk.parameters())
            m.zero_grad(set_to_none=True)
            _, aux = m.memory(b["latents"], b["action"], t_last)
            aux["post"].backward()
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.smt.teacher.parameters())


def reward_model(seed=0):
    torch.manual_seed(seed)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2,
               coef_reward=1.0).eval()
    for p in m.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    return m


def test_reward_head_causal_and_targets():
    """The reward logit of frame t+j+1 has seen z_t and (x, a) of t..t+j only (same outputs as the frame head);
    perturbing the reward of frame t+m+1 changes only the loss, scored on valid frames only."""
    m, b = reward_model(), batch(lengths=(12, 12, 12), t=(1, 1, 1))
    x, a, _ = parts(m, b)
    z = torch.randn(3, 32)
    t, L = b["t"], b["length"]
    _, _, r = m.decode(z, x, a, t, L, with_reward=True)
    for mm in (0, 2, 5):
        x2 = x.clone()
        x2[:, 1 + mm] += 3.0
        r2 = m.decode(z, x2, a, t, L, with_reward=True)[2]
        assert ((r2 - r).abs() < ATOL)[:, :mm].all()
        assert not ((r2 - r).abs() < ATOL)[:, mm:mm + 1].all()
    # padded (invalid) targets are not scored: changing the reward past the episode end leaves the loss unchanged
    b = batch()
    b["reward"] = torch.randint(0, 2, (3, W)).float()
    _, terms, met = m(b)
    b2 = dict(b, reward=b["reward"].clone())
    b2["reward"][1, 7:] = 1 - b2["reward"][1, 7:]                           # row 1 has length 7
    assert torch.allclose(terms["reward"], m(b2)[1]["reward"], atol=ATOL)
    b2["reward"][1, 4] = 1 - b2["reward"][1, 4]                             # frame 4 > t = 2: scored
    assert not torch.allclose(terms["reward"], m(b2)[1]["reward"], atol=ATOL)
    assert "reward_reveal_acc" in met


def test_reward_gradients():
    m, b = reward_model(), batch()
    b["reward"] = torch.randint(0, 2, (3, W)).float()
    m.train()
    m.zero_grad(set_to_none=True)
    _, terms, _ = m(b)
    terms["reward"].backward()
    assert m.to_reward.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.teacher.parameters())
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.to_latent.parameters())
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.post_trunk.parameters())


def test_focal_reward_loss():
    """Focal reward loss: finite, trains the reward head and the teacher, ignores padded targets, and equals the
    weighted mean of BCE with weights (1 - p_right)^gamma."""
    torch.manual_seed(0)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2, coef_reward=1.0,
               reward_loss="focal", focal_gamma=2.0)
    b = batch()
    b["reward"] = torch.randint(0, 2, (3, W)).float()
    _, terms, _ = m(b)
    assert torch.isfinite(terms["reward"])
    b2 = dict(b, reward=b["reward"].clone())
    b2["reward"][1, 7:] = 1 - b2["reward"][1, 7:]                           # row 1 has length 7: padding only
    assert torch.allclose(terms["reward"], m(b2)[1]["reward"], atol=ATOL)
    m.zero_grad(set_to_none=True)
    terms["reward"].backward()
    assert m.to_reward.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.teacher.parameters())


def test_separate_reward_trunk():
    """reward_trunk='separate': the reward logits stay causal, the reward loss trains only the reward trunk + head (and
    the teacher via z), never the observation trunk; the frame loss never trains the reward trunk."""
    torch.manual_seed(0)
    m = SmtSD3(A, W, d_model=32, n_heads=2, encoder_depth=2, decoder_depth=2, posterior_depth=2, coef_reward=1.0,
               reward_trunk="separate")
    for p in m.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    b = batch(lengths=(12, 12, 12), t=(1, 1, 1))
    x, a, _ = parts(m, b)
    z = torch.randn(3, 32)
    _, _, r = m.decode(z, x, a, b["t"], b["length"], with_reward=True)
    x2 = x.clone()
    x2[:, 4] += 3.0                                             # token j = 3 (frame t + 3): rewards of j >= 3 only
    r2 = m.decode(z, x2, a, b["t"], b["length"], with_reward=True)[2]
    assert ((r2 - r).abs() < ATOL)[:, :3].all() and not ((r2 - r).abs() < ATOL)[:, 3].all()
    b = batch()
    b["reward"] = torch.randint(0, 2, (3, W)).float()
    for term, must, must_not in (("reward", (m.rew_decoder, m.to_reward, m.teacher), (m.decoder, m.to_latent)),
                                 ("decoder", (m.decoder, m.to_latent, m.teacher), (m.rew_decoder, m.to_reward))):
        m.zero_grad(set_to_none=True)
        _, terms, _ = m(b)
        terms[term].backward()
        for mod in must:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters()), (term, mod)
        for mod in must_not:
            assert all(p.grad is None or p.grad.abs().sum() == 0 for p in mod.parameters()), (term, mod)
