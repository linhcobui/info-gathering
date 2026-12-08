"""Recurrent student f_u for P_txt: a fixed-size memory z updated in place at every written event, instead of
re-encoding the growing event log (docs/ABLATIONS.md §10; user design 2026-11-13).

    per-event clock: z changes only at the write frames tau_1 < tau_2 < ... of the premade event log
    o_tau  = (x_{tau-7..tau}, a_{tau-7..tau})          the student's input (8 SD3 latents + 8 raw actions, standardised
                                                       with the student's own training stats, flattened: 8,232 numbers)
    h      = trunk(o_tau)                              f_v's 3 hidden layers (512, GELU), initialised from f_v
    l      = head(h)                                   f_v's logits over null + K classes, initialised from f_v
    c      = [z_{i-1}, h, softmax(l)]
    Delta  = Linear(c -> 1024), GELU, Linear(1024 -> 512)
    g      = sigmoid(Linear(c -> 512))                 gate in (0, 1)
    z_i    = RMSNorm(z_{i-1} + g * Delta)              gated residual + norm: keeps BPTT through <= 54 steps stable
    z_0    = learned vector (initialised to the teacher's empty-log output)

Stage 1 (distillation, SMT-style; scripts/train_recurrent_student.py): the frozen P_txt encoder f_z gives the memory
after every log prefix, zstar_i = f_z(e_1..e_i); f_u learns f_u(zstar_{i-1}, o_{tau_i}) ~ zstar_i one step at a time.
Stage 2 (fine-tune; train_sd3fm.py --recurrent-student): the rolled-out z replaces f_z's output in the P_txt WM;
WM + f_u train on the flow loss with full BPTT over the events. Result: P_txt+ft.

Per-frame clock (FrameRecurrentStudent, 2026-11-14, "BPTT through all time"): z is updated at EVERY frame t with a
write weight w_t in (0, 1) that interpolates between keeping z and the event update above:
    zt_new = RMSNorm(z_{t-1} + g * Delta)                 the event cell (initialised from a per-event f_u)
    w_t    = sigmoid(a * evt_t + b + Linear(c))           evt_t = max_k log P(class k) - log P(null) from the head
                                                          (> 0 when the head's argmax is not null; init a = 0, b = -4: closed)
    z_t    = z_{t-1} + w_t * (zt_new - z_{t-1})           w_t = 0: z passes unchanged (identity, ResNet-style)
so a quiet frame can leave z exactly as it was and the gradient crosses it unchanged.
"""
import numpy as np
import torch
from torch import nn

CTX = 8


class RecurrentStudent(nn.Module):
    def __init__(self, d_in, n_out, width=512, depth=3, memory_dim=512, cell_hidden=1024, stats=None):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU()]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, n_out)
        c = memory_dim + width + n_out
        self.delta = nn.Sequential(nn.Linear(c, cell_hidden), nn.GELU(), nn.Linear(cell_hidden, memory_dim))
        self.gate = nn.Linear(c, memory_dim)
        self.norm = nn.RMSNorm(memory_dim)
        self.z0 = nn.Parameter(torch.zeros(memory_dim))
        self.memory_dim = memory_dim
        lm, ls, am, as_ = (np.zeros(1024), np.ones(1024), np.zeros(5), np.ones(5)) if stats is None else stats
        for k, v in dict(lat_mean=lm, lat_std=ls, act_mean=am, act_std=as_).items():
            self.register_buffer(k, torch.as_tensor(np.asarray(v), dtype=torch.float32))

    @classmethod
    def from_student(cls, ckpt, **kw):
        """Initialise trunk + head from a trained f_v checkpoint (scripts/event_memory_student.py model.pt)."""
        a = ckpt["args"]
        n_lat, n_act = len(ckpt["stats"][0]), len(ckpt["stats"][2])
        m = cls(CTX * (n_lat + n_act), len(ckpt["classes"]), a["width"], a["depth"], stats=ckpt["stats"], **kw)
        sd = ckpt["model"]
        last = str(2 * a["depth"])                                                 # nn.Sequential index of the head
        m.trunk.load_state_dict({k: v for k, v in sd.items() if not k.startswith(last + ".")})
        m.head.load_state_dict({k.removeprefix(last + "."): v for k, v in sd.items() if k.startswith(last + ".")})
        return m

    def obs(self, lat, act):
        """lat (..., 8, 1024) raw SD3 latents, act (..., 8, 5) raw actions, act_pad (...,8) handled by the caller
        (padded actions must already equal act_mean) -> standardised, flattened (..., 8232)."""
        lat = (lat.float() - self.lat_mean) / self.lat_std
        act = (act.float() - self.act_mean) / self.act_std
        return torch.cat([lat.flatten(-2), act.flatten(-2)], -1)

    def perceive(self, o):
        h = self.trunk(o)
        return h, self.head(h)

    def step(self, z, h, logits):
        c = torch.cat([z, h, logits.float().softmax(-1).to(h.dtype)], -1)
        return self.norm(z + torch.sigmoid(self.gate(c)) * self.delta(c))

    def forward(self, z, o):
        """One update: z (B, D), o (B, 8232) -> z' (B, D), logits (B, K+1)."""
        h, logits = self.perceive(o)
        return self.step(z, h, logits), logits

    def rollout(self, o, mask, z0=None):
        """Free-running memory over a padded log: o (B, N, 8232), mask (B, N) bool -> z (B, N+1, D) with z[:, 0] = z0
        and z[:, i] the memory after event i (unchanged past the last real event)."""
        b, n = mask.shape
        h, logits = self.perceive(o)
        z = self.z0.expand(b, -1) if z0 is None else z0
        out = [z]
        for i in range(n):
            z = torch.where(mask[:, i, None], self.step(z, h[:, i], logits[:, i]), z)
            out.append(z)
        return torch.stack(out, 1)


class EventObs:
    """The student input o_tau for every event of a premade log, from a latent cache held in RAM.

    Episode-start padding as in scripts/event_memory_student.py: frames before the episode start are copies of its
    first frame, and their actions equal the student's training mean (0 after standardisation)."""

    def __init__(self, latents, actions, episode_ends, frame, ep_ptr, act_mean):
        ends = np.asarray(episode_ends, np.int64)
        starts = np.r_[0, ends[:-1]]
        ep = np.repeat(np.arange(len(ends)), np.diff(ep_ptr))
        g = starts[ep] + np.asarray(frame, np.int64)                                # global write frame
        idx = g[:, None] + np.arange(-CTX + 1, 1)[None]                             # (E, 8)
        pad = idx < starts[ep][:, None]
        self.idx = torch.from_numpy(np.where(pad, starts[ep][:, None], idx))
        self.pad = torch.from_numpy(pad)
        self.latents, self.actions = latents, torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        self.act_mean = torch.as_tensor(np.asarray(act_mean), dtype=torch.float32)
        self.ep_ptr = np.asarray(ep_ptr, np.int64)

    def get(self, rows):
        """rows (M,) event indices -> lat (M, 8, 1024) fp16, act (M, 8, 5) fp32 (raw; padded actions = mean)."""
        i = self.idx[rows]
        lat = self.latents[i].reshape(*i.shape, -1)
        act = torch.where(self.pad[rows][..., None], self.act_mean, self.actions[i])
        return lat, act


class RecurrentMemoryWM(nn.Module):
    """Stage 2: MemoryAdaLNWM whose memory is the recurrent student's z after the window's last written event.
    forward(latents, states, actions, noise_levels, obs=None, mask=None): obs (B, N, 8232) standardised student inputs
    of the window's events (padded), mask (B, N); obs None runs the WM without memory."""

    def __init__(self, config, student, memory_dim=512):
        super().__init__()
        from world_model.models.sd3fm.adaln_memory import MemoryAdaLNWM
        self.student = student
        self.wm = MemoryAdaLNWM(config, memory_dim)

    def memory(self, obs, mask):
        return self.student.rollout(obs, mask)[:, -1]                  # z after the last real event (kept past it)

    def forward(self, latents, states, incoming_actions, noise_levels, obs=None, mask=None):
        memory = None if obs is None else self.memory(obs, mask)
        return self.wm(latents, states, incoming_actions, noise_levels, memory=memory)


def _stats(sd):
    """(lat_mean, lat_std, act_mean, act_std) buffers of a saved student: sizes the model to its latent / action dims."""
    return tuple(sd[k].cpu().numpy() for k in ("lat_mean", "lat_std", "act_mean", "act_std"))


def student_from_dir(path, map_location="cpu"):
    """RecurrentStudent from a stage-1 dir (model.pt written by scripts/train_recurrent_student.py)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    c = ck["config"]
    s = RecurrentStudent(ck["model"]["trunk.0.weight"].shape[1], c["n_classes"] + 1, c["student_args"]["width"], c["student_args"]["depth"],
                         memory_dim=c["memory_dim"], stats=_stats(ck["model"]))
    s.load_state_dict(ck["model"])
    return s, c


@torch.no_grad()
def event_obs_bank(student, latents, actions, episode_ends, frame, ep_ptr, chunk=8192):
    """Standardised student input of every event, (E, 8232) fp16 on CPU (pinned)."""
    eo = EventObs(latents, actions, episode_ends, frame, ep_ptr, student.act_mean.cpu())
    s_cpu = {k: v.cpu() for k, v in dict(lat_mean=student.lat_mean, lat_std=student.lat_std,
                                         act_mean=student.act_mean, act_std=student.act_std).items()}
    n = len(frame)
    O = torch.empty(n, CTX * (s_cpu["lat_mean"].numel() + s_cpu["act_mean"].numel()), dtype=torch.float16)
    for s in range(0, n, chunk):
        r = torch.arange(s, min(n, s + chunk))
        lat, act = eo.get(r)
        lat = (lat.float() - s_cpu["lat_mean"]) / s_cpu["lat_std"]
        act = (act - s_cpu["act_mean"]) / s_cpu["act_std"]
        O[r] = torch.cat([lat.flatten(-2), act.flatten(-2)], -1).half()
    return O.pin_memory() if torch.cuda.is_available() else O


class FrameRecurrentStudent(RecurrentStudent):
    """Per-frame clock: see the module docstring. Built from a per-event RecurrentStudent (same weights) + write gate."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        c = self.gate.in_features
        self.write = nn.Linear(c, 1)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)
        self.write_scale = nn.Parameter(torch.tensor(0.0))   # the stage-1 head is no longer anchored to f_v's classes,
        self.write_bias = nn.Parameter(torch.tensor(-4.0))   # so start closed everywhere (w = 0.018) and learn to open

    def frame_step(self, z, h, logits):
        p = logits.float().log_softmax(-1)
        evt = p[..., 1:].max(-1).values - p[..., 0]                            # > 0 iff some class beats null (= f_v fires)
        c = torch.cat([z, h, p.exp().to(h.dtype)], -1)
        new = self.norm(z + torch.sigmoid(self.gate(c)) * self.delta(c))
        w = torch.sigmoid(self.write_scale * evt[..., None] + self.write_bias + self.write(c).float())
        return z + w.to(z.dtype) * (new - z), w

    def forward(self, z, o):
        h, logits = self.perceive(o)
        return self.frame_step(z, h, logits)

    def rollout_frames(self, o, z0=None, return_all=False):
        """o (B, T, 8232) per-frame inputs from the episode start -> z after the last frame (B, D) (or (B, T+1, D))."""
        b, t = o.shape[:2]
        h, logits = self.perceive(o)
        z = self.z0.expand(b, -1) if z0 is None else z0
        out = [z] if return_all else None
        for i in range(t):
            z, _ = self.frame_step(z, h[:, i], logits[:, i])
            if return_all:
                out.append(z)
        return torch.stack(out, 1) if return_all else z


def frame_obs(student, lat, act):
    """Per-frame student inputs for whole episode prefixes. lat (B, T, 1024) raw latents of frames 0..T-1 of each
    episode, act (B, T, 5) raw actions -> (B, T, 8232) standardised; frame t sees frames t-7..t, frames before the
    start are copies of frame 0 with actions = the student's training mean (as in event_memory_student.py)."""
    lat = (lat.float() - student.lat_mean) / student.lat_std
    act = (act.float() - student.act_mean) / student.act_std
    lat = torch.cat([lat[:, :1].expand(-1, CTX - 1, -1), lat], 1)
    act = torch.cat([torch.zeros_like(act[:, :1]).expand(-1, CTX - 1, -1), act], 1)
    L = lat.unfold(1, CTX, 1).transpose(2, 3).flatten(2)                          # (B, T, 8 * 1024), frame-major
    A = act.unfold(1, CTX, 1).transpose(2, 3).flatten(2)
    return torch.cat([L, A], -1)


def frame_student_from_dir(path, map_location="cpu"):
    """FrameRecurrentStudent from a per-frame stage-1 dir, or from a per-event one (write gate at its init)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    c = ck["config"]
    s = FrameRecurrentStudent(ck["model"]["trunk.0.weight"].shape[1], c["n_classes"] + 1, c["student_args"]["width"],
                              c["student_args"]["depth"], memory_dim=c["memory_dim"], stats=_stats(ck["model"]))
    missing, unexpected = s.load_state_dict(ck["model"], strict=False)
    assert not unexpected and all(k.startswith("write") for k in missing), (missing, unexpected)
    return s, c


def frame_memory(student, lat, act, ep_start, last, device, chunk=None):
    """Per-frame clock: memory after frame `last` for each window, rolling f_u from its episode's frame 0.

    lat (N, 1024) raw latents and act (N, 5) raw actions of the whole cache (CPU), ep_start / last (B,) global frame
    indices (episode start, window's last context frame). Windows of the same episode share one rollout. Gradients
    flow into the student unless called under no_grad. chunk: episodes per rollout (None = all at once)."""
    ep_start, last = np.asarray(ep_start), np.asarray(last)
    u, inv = np.unique(ep_start, return_inverse=True)
    need = np.zeros(len(u), np.int64)
    np.maximum.at(need, inv, last - ep_start + 1)                                  # frames 0..last per episode
    zs = []
    step = chunk or len(u)
    for s in range(0, len(u), step):
        uu, nn_ = u[s:s + step], need[s:s + step]
        T = int(nn_.max())
        li = torch.from_numpy(np.minimum(uu[:, None] + np.arange(T)[None], (uu + nn_ - 1)[:, None]))
        o = frame_obs(student, lat[li].to(device, non_blocking=True), act[li].to(device, non_blocking=True))
        zs.append(student.rollout_frames(o, return_all=True))                     # (U, T+1, D); index t+1 = after t
    T_all = max(z.shape[1] for z in zs)
    Z = torch.cat([torch.nn.functional.pad(z, (0, 0, 0, T_all - z.shape[1])) for z in zs])
    return Z[torch.from_numpy(inv).to(device), torch.from_numpy(last - ep_start + 1).to(device)]
