"""AdaLN-Zero memory injection (world_model.models.sd3fm.adaln_memory): identity at init, warm start, causality,
memory actually used once the modulation is non-zero, gradients reach the zero-initialised layers."""
import functools
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM, ModelConfig, WorldModel  # noqa: E402

B, T, A, D = 2, 6, 5, 7


def cfg(rope):
    return ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=A, width=32, depth=2,
                       heads=2, patch_size=2, temporal_rope=rope)


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, T, 1, 16, 8, 8, generator=g), torch.zeros(B, T, 1), torch.randn(B, T, A, generator=g),
            torch.rand(B, T, generator=g))


def perturb(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modulation:
            m.weight.normal_(0, 0.2, generator=g)
            m.bias.normal_(0, 0.2, generator=g)


@pytest.mark.parametrize("rope", [True, False])
def test_equals_world_model_at_init_and_without_memory(rope):
    torch.manual_seed(0)
    ref = WorldModel(cfg(rope)).eval()
    model = MemoryAdaLNWM(cfg(rope), memory_dim=D).eval()
    model.load_world_model({f"_orig_mod.{k}": v for k, v in ref.state_dict().items()})   # compiled-key form too
    x = inputs()
    want = ref(*x)
    for memory in (None, torch.randn(B, D), torch.randn(B, T, D)):
        got = model(*x, memory=memory)
        torch.testing.assert_close(got[0], want[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got[1], want[1], atol=1e-6, rtol=1e-6)
    perturb(model)
    torch.testing.assert_close(model(*x)[0], want[0], atol=1e-6, rtol=1e-6)   # memory=None stays WorldModel


def test_memory_matters_and_is_causal():
    torch.manual_seed(0)
    model = MemoryAdaLNWM(cfg(True), memory_dim=D).eval()
    perturb(model)
    x = inputs()
    m = torch.randn(B, T, D)
    base = model(*x, memory=m)[0]
    m2 = m.clone()
    m2[:, 3] += 3.0                                                     # change frame 3's memory only
    out = model(*x, memory=m2)[0]
    torch.testing.assert_close(out[:, :3], base[:, :3], atol=1e-6, rtol=1e-6)   # earlier frames untouched
    assert not torch.allclose(out[:, 3:], base[:, 3:], atol=1e-4)
    shared = model(*x, memory=m[:, 0])[0]                              # (B, D) == the same vector on every frame
    torch.testing.assert_close(shared, model(*x, memory=m[:, :1].expand(B, T, D))[0])


def test_gradients_reach_zero_init_layers_and_partial_binding():
    torch.manual_seed(0)
    model = MemoryAdaLNWM(cfg(True), memory_dim=D)
    x = inputs()
    out = functools.partial(model, memory=torch.randn(B, D))(*x)[0]
    out.square().mean().backward()
    assert all(m.weight.grad.abs().sum() > 0 for m in model.modulation)
    # memory_in sits behind a zero layer, so its gradient is exactly 0 on the first step (as in adaLN-Zero)
    assert model.memory_in[0].weight.grad.abs().sum() == 0


def test_shape_errors():
    model = MemoryAdaLNWM(cfg(True), memory_dim=D)
    with pytest.raises(ValueError):
        model(*inputs(), memory=torch.randn(B, D + 1))
    with pytest.raises(ValueError):
        model(*inputs(), memory=torch.randn(B, T + 1, D))
