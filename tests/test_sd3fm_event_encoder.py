"""P_txt event-log encoder (world_model.models.sd3fm.event_encoder): padding does not matter, order does, empty log
is a constant, gradients reach the encoder through AdaLN, and EventLogs never hands a window an event written after
its last context frame."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.sd3fm.adaln_memory import ModelConfig  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogEncoder, EventLogs  # noqa: E402


def enc():
    torch.manual_seed(0)
    return EventLogEncoder(16, width=64, heads=4).eval()


def test_padding_invariance():
    e = enc()
    ev = torch.tensor([[3, 5, 7, 0, 0, 0]])
    m = ev > 0
    ev2 = torch.tensor([[3, 5, 7, 0]])
    torch.testing.assert_close(e(ev, m), e(ev2, ev2 > 0), atol=1e-5, rtol=1e-5)
    junk = torch.tensor([[3, 5, 7, 9, 9, 9]])                                  # garbage behind the mask is ignored
    torch.testing.assert_close(e(ev, m), e(junk, m), atol=1e-5, rtol=1e-5)


def test_order_matters_and_empty_is_constant():
    e = enc()
    a, b = torch.tensor([[3, 5, 7]]), torch.tensor([[7, 5, 3]])
    assert not torch.allclose(e(a, a > 0), e(b, b > 0), atol=1e-4)
    z = torch.zeros(2, 4, dtype=torch.long)
    out = e(z, z > 0)
    torch.testing.assert_close(out[0], out[1])


def test_gradients_reach_encoder():
    cfg = ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=5, width=32, depth=2,
                      heads=2, patch_size=2, temporal_rope=True)
    torch.manual_seed(0)
    m = EventLogAdaLNWM(cfg, 16, memory_dim=64)
    with torch.no_grad():
        for lin in m.wm.modulation:
            lin.weight.normal_(0, 0.1)
    x = torch.randn(2, 4, 1, 16, 8, 8)
    ev = torch.tensor([[1, 2, 0], [4, 0, 0]])
    out, _ = m(x, torch.zeros(2, 4, 1), torch.randn(2, 4, 5), torch.rand(2, 4), events=ev, mask=ev > 0)
    out.square().mean().backward()
    assert m.encoder.embed.weight.grad[[1, 2, 4]].abs().sum() > 0
    assert m.encoder.embed.weight.grad[3].abs().sum() == 0                    # unused class gets nothing


def test_eventlogs_no_leak(tmp_path):
    ends = np.array([10, 25])                                                  # episode 0: frames 0-9, 1: 10-24
    np.savez(tmp_path / "ev.npz", frame=np.array([2, 5, 9, 0, 7]), cls=np.array([4, 6, 1, 3, 2]),
             ep_ptr=np.array([0, 3, 5]))
    L = EventLogs(tmp_path / "ev.npz", ends)
    assert L.n_max == 3
    # windows with n_history 4: start 0 -> last ctx frame 3 (ep 0) -> events at frames 2 -> [4]
    ev, m = L.gather([0, 2, 6, 10, 14], 4)
    assert ev.tolist() == [[4, 0, 0], [4, 6, 0], [4, 6, 1], [3, 0, 0], [3, 2, 0]]
    assert m.sum(1).tolist() == [1, 2, 3, 1, 2]


def test_keyframes_none_is_ptxt_and_frames_matter():
    torch.manual_seed(0)
    e = EventLogEncoder(16, width=64, heads=4, key_frames=True).eval()
    ev = torch.tensor([[3, 5, 0]])
    m = ev > 0
    base = EventLogEncoder(16, width=64, heads=4).eval()
    base.load_state_dict({k: v for k, v in e.state_dict().items() if not k.startswith("frame_enc")})
    torch.testing.assert_close(e(ev, m), base(ev, m))                          # frames=None -> P_txt exactly
    f1, f2 = torch.randn(1, 3, 16, 8, 8), torch.randn(1, 3, 16, 8, 8)
    assert not torch.allclose(e(ev, m, f1), e(ev, m, f2), atol=1e-4)
    f3 = f1.clone()
    f3[:, 2] = 100.0                                                            # padded event's frame is ignored
    torch.testing.assert_close(e(ev, m, f1), e(ev, m, f3), atol=1e-5, rtol=1e-5)


def test_keyframes_gradients_reach_frame_enc():
    cfg = ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=5, width=32, depth=2,
                      heads=2, patch_size=2, temporal_rope=True)
    torch.manual_seed(0)
    m = EventLogAdaLNWM(cfg, 16, memory_dim=64, key_frames=True)
    with torch.no_grad():
        for lin in m.wm.modulation:
            lin.weight.normal_(0, 0.1)
    ev = torch.tensor([[1, 2, 0], [4, 0, 0]])
    out, _ = m(torch.randn(2, 4, 1, 16, 8, 8), torch.zeros(2, 4, 1), torch.randn(2, 4, 5), torch.rand(2, 4),
               events=ev, mask=ev > 0, frames=torch.randn(2, 3, 16, 8, 8))
    out.square().mean().backward()
    assert m.encoder.frame_enc.net[0].weight.grad.abs().sum() > 0


def test_eventlogs_key_frames_are_write_frames(tmp_path):
    ends = np.array([10, 25])
    np.savez(tmp_path / "ev.npz", frame=np.array([2, 5, 9, 0, 7]), cls=np.array([4, 6, 1, 3, 2]),
             ep_ptr=np.array([0, 3, 5]))
    L = EventLogs(tmp_path / "ev.npz", ends)
    lat = torch.arange(25, dtype=torch.float16)[:, None, None, None].expand(25, 16, 8, 8).contiguous()
    L.attach_latents(lat)                                                      # latent value = its global frame index
    ev, m, fr = L.gather([2, 14], 4)                                           # last ctx frames 5 (ep 0), 17 (ep 1)
    assert ev.tolist() == [[4, 6, 0], [3, 2, 0]]
    assert fr[:, :, 0, 0, 0].tolist() == [[2.0, 5.0, 0.0], [10.0, 17.0, 0.0]]  # write frames; pads zeroed
