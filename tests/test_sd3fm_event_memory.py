"""EventMemoryWM: equals WorldModel without memory, masks pads, keeps temporal causality, and can learn to read it."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.sd3fm.event_memory import EventMemoryWM, ModelConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def cfg(width=32, depth=2, heads=2):
    return ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=5, width=width,
                       depth=depth, heads=heads, patch_size=2, temporal_rope=True)


def inputs(B=3, T=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, T, 1, 16, 8, 8, generator=g)
    q = torch.zeros(B, T, 1)
    a = torch.randn(B, T, 5, generator=g)
    tau = torch.rand(B, T, generator=g)
    return [x.to(DEV) for x in (z, q, a, tau)]


def log(types, args, n_pad):
    """types: list per row; args: list per row of [A] lists; padded to the longest row + n_pad."""
    N = max(len(r) for r in types) + n_pad
    A = len(args[0][0]) if args[0] else 1
    ty = torch.zeros(len(types), N, dtype=torch.long)
    ar = torch.zeros(len(types), N, A, dtype=torch.long)
    mk = torch.zeros(len(types), N, dtype=torch.bool)
    for r, (tr, arr) in enumerate(zip(types, args)):
        ty[r, :len(tr)] = torch.tensor(tr, dtype=torch.long)
        if tr:
            ar[r, :len(tr)] = torch.tensor(arr)
        mk[r, :len(tr)] = True
    return dict(type=ty.to(DEV), args=ar.to(DEV), mask=mk.to(DEV))


@torch.no_grad()
def test_equals_worldmodel_without_memory():
    torch.manual_seed(0)
    m = EventMemoryWM(cfg(), n_types=5, arg_sizes=(4,)).to(DEV).eval()
    x = inputs()
    ref = m.wm(*x)
    out = m(*x)
    torch.testing.assert_close(out[0], ref[0])
    torch.testing.assert_close(out[1], ref[1])
    empty = log([[], [], []], [[], [], []], n_pad=4)                    # all pads: identical to no memory
    torch.testing.assert_close(m(*x, memory=empty)[0], ref[0], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_pads_ignored_and_codes_matter():
    torch.manual_seed(0)
    m = EventMemoryWM(cfg(), n_types=5, arg_sizes=(4,)).to(DEV).eval()
    x = inputs()
    mem = log([[1, 2], [3], [4, 1, 2]], [[[1], [2]], [[3]], [[4], [1], [2]]], n_pad=0)
    padded = log([[1, 2], [3], [4, 1, 2]], [[[1], [2]], [[3]], [[4], [1], [2]]], n_pad=5)
    padded["type"][~padded["mask"]] = 3                                 # garbage under the mask
    out = m(*x, memory=mem)[0]
    torch.testing.assert_close(m(*x, memory=padded)[0], out, atol=1e-5, rtol=1e-5)
    changed = log([[1, 2], [3], [4, 1, 3]], [[[1], [2]], [[3]], [[4], [1], [2]]], n_pad=0)
    diff = (m(*x, memory=changed)[0] - out).abs().flatten(1).amax(1)
    assert diff[:2].max() < 1e-6 and diff[2] > 1e-4                     # only the changed row moves
    swapped = log([[2, 1], [3], [4, 1, 2]], [[[2], [1]], [[3]], [[4], [1], [2]]], n_pad=0)
    assert (m(*x, memory=swapped)[0][0] - out[0]).abs().max() > 1e-4     # order is information


@torch.no_grad()
def test_temporal_causality_kept():
    torch.manual_seed(0)
    m = EventMemoryWM(cfg(), n_types=5, arg_sizes=(4,), n_registers=2).to(DEV).eval()
    z, q, a, tau = inputs()
    mem = log([[1], [2], [3]], [[[1]], [[2]], [[3]]], n_pad=1)
    out = m(z, q, a, tau, memory=mem)[0]
    z2 = z.clone()
    z2[:, 15:] += 1.0                                                     # change frames 15..23 only
    out2 = m(z2, q, a, tau, memory=mem)[0]
    assert (out2[:, :15] - out[:, :15]).abs().max() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training check runs on CUDA")
def test_learns_to_read_memory():
    """Future frames are one of 4 latent patterns chosen by an event code that never appears in the frames.
    With the log the flow loss drops far below the registers-only model, which can only predict the average."""
    from flow_matching import FlowConfig, training_loss
    torch.manual_seed(0)
    patterns = torch.randn(4, 16, 8, 8, device=DEV)
    fc = FlowConfig(prediction_type="x", diffusion_forcing=True, state_loss_weight=0.0, n_history=8)

    def batch(B=64):
        z = torch.randn(B, 24, 1, 16, 8, 8, device=DEV) * 0.3
        c = torch.randint(0, 4, (B,), device=DEV)
        z[:, 8:, 0] = patterns[c][:, None] + 0.05 * torch.randn(B, 16, 16, 8, 8, device=DEV)
        mem = dict(type=torch.ones(B, 2, dtype=torch.long, device=DEV),
                   args=torch.stack([c + 1, torch.randint(1, 5, (B,), device=DEV)], 1)[..., None],
                   mask=torch.ones(B, 2, dtype=torch.bool, device=DEV))      # event 0 carries the code, 1 is noise
        return z, torch.zeros(B, 24, 1, device=DEV), torch.randn(B, 23, 5, device=DEV), mem

    losses = {}
    for name, use_mem in (("registers", False), ("events", True)):
        torch.manual_seed(1)
        m = EventMemoryWM(cfg(64, 2, 2), n_types=2, arg_sizes=(4,), n_registers=2).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(400):
            z, q, a, mem = batch()
            loss, _ = training_loss(lambda *x: m(*x, memory=mem if use_mem else None), z, q, a, fc)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            torch.manual_seed(2)
            z, q, a, mem = batch(512)
            g = torch.Generator(DEV).manual_seed(3)
            losses[name] = float(training_loss(lambda *x: m(*x, memory=mem if use_mem else None), z, q, a, fc,
                                               generator=g)[0])
    print(losses)
    assert losses["events"] < 0.3 * losses["registers"]
