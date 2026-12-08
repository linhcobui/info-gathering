"""Recurrent student (world_model.models.sd3fm.recurrent_student, docs/ABLATIONS.md §10): f_v weights load into the
perception, padded events leave z unchanged, EventLogs.rows matches gather, the event inputs never come from after the
write frame, and the flow-loss gradient reaches f_u through AdaLN (stage 2)."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.sd3fm.adaln_memory import ModelConfig  # noqa: E402
from world_model.models.sd3fm.event_encoder import EventLogs  # noqa: E402
from world_model.models.sd3fm.recurrent_student import EventObs, RecurrentMemoryWM, RecurrentStudent  # noqa: E402

D_IN = 8 * (1024 + 5)


def fake_student_ckpt():
    torch.manual_seed(0)
    layers = [torch.nn.Linear(D_IN, 32), torch.nn.GELU(), torch.nn.Linear(32, 32), torch.nn.GELU(),
              torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 17)]
    mlp = torch.nn.Sequential(*layers)
    stats = (np.zeros(1024), np.ones(1024), np.zeros(5), np.ones(5))
    return mlp, dict(model=mlp.state_dict(), stats=stats, classes=list(range(17)), args=dict(width=32, depth=3))


def test_from_student_reproduces_fv():
    mlp, ck = fake_student_ckpt()
    s = RecurrentStudent.from_student(ck, memory_dim=16)
    o = torch.randn(3, D_IN)
    torch.testing.assert_close(s.perceive(o)[1], mlp(o))


def test_padding_keeps_z():
    _, ck = fake_student_ckpt()
    s = RecurrentStudent.from_student(ck, memory_dim=16)
    o = torch.randn(2, 4, D_IN)
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    z = s.rollout(o, mask)
    torch.testing.assert_close(z[0, 2], z[0, 4])
    z2 = s.rollout(o[:1, :2], mask[:1, :2])                                    # same log without padding
    torch.testing.assert_close(z[0, -1], z2[0, -1])


def test_rows_match_gather(tmp_path):
    ends = np.array([10, 25])
    np.savez(tmp_path / "ev.npz", frame=np.array([2, 5, 9, 0, 7]), cls=np.array([4, 6, 1, 3, 2]),
             ep_ptr=np.array([0, 3, 5]))
    L = EventLogs(tmp_path / "ev.npz", ends)
    ev, m = L.gather([0, 2, 6, 10, 14], 4)
    rows, m2 = L.rows([0, 2, 6, 10, 14], 4)
    assert torch.equal(m, m2)
    cls = torch.tensor([4, 6, 1, 3, 2])
    assert torch.equal(cls[rows] * m, ev)


def test_event_obs_window_and_padding():
    ends = np.array([10, 25])
    lat = torch.arange(25, dtype=torch.float16)[:, None].expand(25, 1024).contiguous()   # latent value = frame index
    act = np.arange(25 * 5, dtype=np.float32).reshape(25, 5)
    eo = EventObs(lat, act, ends, frame=np.array([2, 9, 7]), ep_ptr=np.array([0, 2, 3]), act_mean=np.full(5, -1.0))
    l_, a_ = eo.get(torch.arange(3))
    assert l_[0, :, 0].tolist() == [0, 0, 0, 0, 0, 0, 1, 2]                   # frames before ep start = frame 0
    assert (a_[0, :5] == -1).all() and a_[0, 7, 0] == 10                       # padded actions = mean; a_2 = row 2
    assert l_[1, :, 0].tolist() == list(range(2, 10))
    assert l_[2, :, 0].tolist() == list(range(10, 18))                         # ep 1 frame 7 = global 17


def test_gradient_reaches_student():
    _, ck = fake_student_ckpt()
    s = RecurrentStudent.from_student(ck, memory_dim=16)
    cfg = ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=5, width=32, depth=2,
                      heads=2, patch_size=2, temporal_rope=True)
    m = RecurrentMemoryWM(cfg, s, memory_dim=16)
    with torch.no_grad():
        for lin in m.wm.modulation:
            lin.weight.normal_(0, 0.1)
    x = torch.randn(2, 4, 1, 16, 8, 8)
    o = torch.randn(2, 3, D_IN)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    out, _ = m(x, torch.zeros(2, 4, 1), torch.randn(2, 4, 5), torch.rand(2, 4), obs=o, mask=mask)
    out.square().mean().backward()
    assert s.trunk[0].weight.grad.abs().sum() > 0 and s.delta[0].weight.grad.abs().sum() > 0


def test_frame_obs_matches_event_obs():
    from world_model.models.sd3fm.recurrent_student import frame_obs
    _, ck = fake_student_ckpt()
    s = RecurrentStudent.from_student(ck, memory_dim=16)
    torch.manual_seed(1)
    lat = torch.randn(25, 1024).half()
    act = torch.randn(25, 5)
    ends = np.array([10, 25])
    eo = EventObs(lat, act.numpy(), ends, frame=np.arange(15), ep_ptr=np.array([0, 0, 15]), act_mean=np.zeros(5))
    l_, a_ = eo.get(torch.arange(15))                                       # every frame of episode 1
    o_ev = s.obs(l_, a_)
    o_fr = frame_obs(s, lat[10:25][None], act[10:25][None])[0]
    torch.testing.assert_close(o_fr, o_ev)


def test_frame_student_closed_gate_is_identity_and_grads_flow():
    from world_model.models.sd3fm.recurrent_student import FrameRecurrentStudent, frame_memory
    _, ck = fake_student_ckpt()
    base = RecurrentStudent.from_student(ck, memory_dim=16)
    s = FrameRecurrentStudent(D_IN, 17, 32, 3, memory_dim=16)
    s.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        s.write_bias.fill_(-50.0)                                           # gate shut: z must not move
    o = torch.randn(2, 6, D_IN)
    z = s.rollout_frames(o, return_all=True)
    torch.testing.assert_close(z[:, -1], s.z0.expand(2, -1))
    with torch.no_grad():
        s.write_bias.fill_(0.0)
    lat, act = torch.randn(30, 1024).half(), torch.randn(30, 5)
    zz = frame_memory(s, lat, act, np.array([0, 0, 10]), np.array([3, 7, 15]), "cpu")
    zz.square().sum().backward()
    assert zz.shape == (3, 16) and s.delta[0].weight.grad.abs().sum() > 0
    z1 = frame_memory(s, lat, act, np.array([0]), np.array([7]), "cpu")      # shared rollout = separate rollout
    torch.testing.assert_close(zz[1:2].detach(), z1.detach())


def test_keyframe_teacher_matches_training_gather(tmp_path):
    """Stage-1 teacher memories for a P_key-frames run = the encoder on EventLogs.gather (what the WM trained on)."""
    import zarr
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_recurrent_student import event_latents, teacher_memories
    from world_model.models.sd3fm.event_encoder import EventLogEncoder
    torch.manual_seed(0)
    ends = np.array([10, 25])
    frame, cls, ptr = np.array([2, 5, 5, 0, 7]), np.array([4, 6, 1, 3, 2]), np.array([0, 3, 5])
    np.savez(tmp_path / "ev.npz", frame=frame, cls=cls, ep_ptr=ptr)
    lat = zarr.array(np.random.randn(25, 16, 8, 8).astype(np.float16))
    L = EventLogs(tmp_path / "ev.npz", ends, 4)
    L.attach_latents(torch.from_numpy(lat[:]))
    enc = EventLogEncoder(7, width=16, key_frames=True).eval()
    lengths = np.diff(ptr)
    table = np.zeros((2, 4), np.int64)
    for e in range(2):
        table[e, :lengths[e]] = cls[ptr[e]:ptr[e + 1]]
    Z, pre = teacher_memories(enc, table, lengths, "cpu", ev_lat=event_latents(lat, frame, ptr, np.r_[0, ends[:-1]]))
    for last, e, j in [(2, 0, 1), (4, 0, 1), (5, 0, 3), (9, 0, 3), (10, 1, 1), (16, 1, 1), (17, 1, 2), (24, 1, 2)]:
        ev, m, fr = L.gather([last], 1)                                       # log as of frame `last`
        with torch.no_grad():
            torch.testing.assert_close(Z[pre[e] + j], enc(ev, m, fr)[0].float())
