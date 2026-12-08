"""Scripted play episodes for the drawer cube scene (real physics, privileged-state oracle).
v3 (one drawer) uses Episode._run_one_drawer; v1/v2 (two drawers) use the script below.

Episode:
  1. 1-4 cubes (colours drawn with replacement from OGBench's 4) start at random spots in the table zone.
  2. Load: random drawer order; first drawer gets m1 ~ U{1..n} cubes, second gets m2 ~ U{1..remaining}
     (0 if none remain); random cubes, random free slots.
  3. Close both drawers (random order).
  4. Hidden period of T ~ N(T_MEAN, T_STD) steps (clipped). Cubes left outside: 0 -> random EE moves,
     1 -> pick-and-place on the table, >=2 -> stacking play. The primitive running when T expires is finished.
  5. Remaining actions in a random order that respects open < unload < close per drawer:
     open / unload (every cube onto the table) / close, for each drawer.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from . import env as te
from .env import TrayCubeEnv, CLOSED, FLOOR_TOP

ZONE = np.array([[0.36, -0.28], [0.58, -0.20]])   # cube start zone (x range, y range), also where cubes go back to;
                                                   # y >= -0.28 keeps cubes clear of the left image edge
ZONE_V3 = ZONE.copy()                              # v3 start / unload zone (tuned below if needed)
MIN_SEP = 0.07
T_MEAN, T_STD, T_MIN, T_MAX = 200, 50, 50, 400
VMAX = 0.3
APPROACH, RELEASE = 0.5, 0.3                       # gripper closure when approaching / letting go of a handle
NAMES = ['far', 'near']                            # drawer 0 is farther from the camera, drawer 1 nearer
COLOR_NAMES = ['red', 'blue', 'orange', 'green']


PHASES = ['start', 'load', 'close', 'hidden', 'after', 'end']


class Robot:
    """Scripted arm. Records, per frame, the image and labels *before* the action of that step:
    frames[t] is what the camera sees before actions[t] is applied (len(frames) = len(actions) + 1)."""

    def __init__(self, seed, res=64, record=True, version='v2', hires=None):
        """hires = (R, video_path, crf): render every frame at R px, write it to an H.264 mp4 (20 fps, yuv420p, CRF
        crf), and record frames[t] as the exact (R/res x R/res) box mean of that render instead of a direct res render."""
        self.rng = np.random.default_rng(seed)
        self.version = version
        self.res = res
        self.env = TrayCubeEnv(ob_type='pixels', mode='data_collection', width=res, height=res, version=version)
        self.ob, self.info = self.env.reset(seed=seed)
        self.E = self.env.unwrapped; self.m, self.d = self.E._model, self.E._data
        self.record = record
        self.video = None
        if record and hires is not None:
            R, path, crf = hires
            if R % res:
                raise ValueError(f'hires {R} must be a multiple of res {res}')
            import imageio
            self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, R)
            self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, R)
            self.renderer = mujoco.Renderer(self.m, R, R)
            self.k = R // res
            self.video = imageio.get_writer(path, fps=20, codec='libx264', quality=None, pixelformat='yuv420p',
                                            macro_block_size=16, ffmpeg_log_level='error',
                                            ffmpeg_params=['-crf', str(crf), '-preset', 'veryfast', '-threads', '2'])
        elif record:
            self.renderer = mujoco.Renderer(self.m, res, res)
        self.frames, self.labels, self.tags, self.actions, self.marks = [], [], [], [], {}
        self.phase = 'start'

    def snap(self):
        """Record the current frame and labels (called once after the scene is set, then after every step)."""
        if self.record:
            self.renderer.update_scene(self.d, camera='front_pixels'); img = self.renderer.render()
            if self.video is not None:
                self.video.append_data(img)
                k, r = self.k, self.res        # exact integer box mean, round half up
                img = ((img.reshape(r, k, r, k, 3).astype(np.uint32).sum((1, 3)) + k * k // 2) // (k * k)).astype(np.uint8)
            self.frames.append(img)
        cube = np.full((4, 3), np.nan, np.float32)
        for i in range(getattr(self, 'n_present', 4)):
            cube[i] = self.d.joint(f'object_joint_{i}').qpos[:3]
        prop = np.r_[self.info['proprio/effector_pos'], self.info['proprio/effector_yaw'][:1],
                     self.info['proprio/gripper_opening'][:1]].astype(np.float32)
        self.labels.append((cube, np.array([self.E.slide(k) for k in range(self.E.n_drawers)], np.float32), prop,
                            PHASES.index(self.phase)))

    def close_video(self):
        if self.video is not None:
            self.video.close(); self.video = None

    # ---------- low level ----------
    def step(self, a, tag):
        self.ob, _, _, _, self.info = self.env.step(a)
        self.tags.append((self.phase, tag)); self.actions.append(np.asarray(a, np.float32))
        self.snap()

    def eff(self): return self.info['proprio/effector_pos']
    def wrist(self): return float(self.d.qpos[self.E._arm_joint_ids[5]])
    def yaw(self):
        # the reported yaw wraps at +-pi; keep an unwrapped copy (chasing a wrapped target wound the wrist
        # into its 2*pi joint limit)
        r = float(self.info['proprio/effector_yaw'][0])
        if not hasattr(self, '_yaw_u'):
            self._yaw_u, self._yaw_prev = r, r
        elif r != self._yaw_prev:
            self._yaw_u += (r - self._yaw_prev + np.pi) % (2 * np.pi) - np.pi; self._yaw_prev = r
        return self._yaw_u
    def yaw_target(self, y, period=np.pi):
        # y + k*period closest to now, keeping the wrist joint within +-5 rad. Cubes: period pi (the fingers look
        # the same flipped). Drawers: period 2*pi.
        now, w = self.yaw(), self.wrist()
        c = [y + k * period for k in range(-4, 5) if abs(w - (y + k * period - now)) < 5.0]
        return min(c, key=lambda v: abs(v - now))
    def mark(self, name): self.marks[name] = len(self.labels) - 1   # frame index

    def gripcmd(self, g):
        return 1.0 if g == 1 else float(np.clip((g - self.info['proprio/gripper_opening'][0]) * 3, -1, 1))

    def move(self, tgt_fn, grip, tag, tol, mn=0.4, max_t=150, ytgt=0.0, period=np.pi):
        ytgt = self.yaw_target(ytgt, period)
        for _ in range(max_t):
            diff = tgt_fn() - self.eff(); nrm = np.linalg.norm(diff)
            if nrm < tol and abs(self.yaw() - ytgt) < 0.05:
                return True
            if nrm < mn: diff = diff / (nrm + 1e-6) * mn
            a = np.zeros(5); a[:3] = np.clip(diff * 5, -1, 1)
            a[3] = np.clip((ytgt - self.yaw()) * 3, -1, 1); a[4] = self.gripcmd(grip)
            self.step(a, tag)
        return False

    def hold(self, n, grip, tag):
        for _ in range(n):
            a = np.zeros(5); a[4] = self.gripcmd(grip); self.step(a, tag)

    # ---------- state ----------
    def cube_pos(self, i): return self.d.joint(f'object_joint_{i}').qpos[:3].copy()
    def cube_yaw(self, i):
        w, x, y, z = self.d.joint(f'object_joint_{i}').qpos[3:]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    def grasp_yaw(self, i):   # fingers close along x (across the drawer's wide direction)
        yc = self.cube_yaw(i)
        return (yc + np.pi / 4) % (np.pi / 2) - np.pi / 4 + np.pi / 2

    # ---------- drawers ----------
    def slide_to(self, k, goal, tag, max_t=200):
        E = self.E; h0 = E.handle_pos(k); y0 = self.yaw_target(0.0, 2 * np.pi); over = 0.01 if goal > 0.07 else -0.03
        y_goal = h0[1] + (goal - E.slide(k)) + over
        for _ in range(max_t):
            dist = abs(E.slide(k) - goal)
            if dist < 0.002:
                for _ in range(8):
                    a = np.zeros(5); a[3] = np.clip((y0 - self.yaw()) * 3, -1, 1); a[4] = 1; self.step(a, tag + '_settle')
                return True
            diff = np.array([h0[0], y_goal, h0[2]]) - self.eff(); nrm = np.linalg.norm(diff)
            v = min(VMAX, 0.08 + 4 * dist)
            a = np.zeros(5); a[:3] = diff / (nrm + 1e-6) * v; a[3] = np.clip((y0 - self.yaw()) * 3, -1, 1); a[4] = 1
            self.step(a, tag)
        return False

    def release_up(self, tag, n=16):
        y0 = self.yaw_target(0.0, 2 * np.pi)
        for t in range(n):
            a = np.zeros(5)
            if self.version == 'v1':
                a[4] = self.gripcmd(RELEASE)
                if t >= 2: a[2] = 0.4
            else:
                # v2 bar handle: opening straight to RELEASE kicks the drawer back ~2 cm (a finger meets the bar or
                # the tall front). Loosen to 0.6 closure first, rise from step 3, open fully from step 6.
                a[4] = self.gripcmd(0.6 if t < 6 else RELEASE)
                if t >= 3: a[2] = 0.4
            a[3] = np.clip((y0 - self.yaw()) * 3, -1, 1); self.step(a, tag)

    def drawer(self, k, goal, tag):
        E = self.E
        for attempt in range(3):
            ok = self.move(lambda: E.handle_pos(k) + [0, 0, 0.12], APPROACH, tag + '_approach', 0.015, period=2 * np.pi)
            ok &= self.move(lambda: E.handle_pos(k), APPROACH, tag + '_down', 0.01, mn=0.25, period=2 * np.pi)
            ok &= self.move(lambda: E.handle_pos(k), APPROACH, tag + '_align', 0.004, mn=0.06, max_t=30, period=2 * np.pi)
            self.hold(12, 1, tag + '_grasp')
            if float(np.ravel(self.info['proprio/gripper_contact'])[0]) > 0.5:   # closed on the handle, not on air
                break
            self.release_up(tag + '_regrasp')
        ok &= self.slide_to(k, goal, tag + '_slide')
        self.release_up(tag + '_release')
        p = self.eff().copy(); ok &= self.move(lambda: p + [0, 0, 0.12], RELEASE, tag + '_up', 0.02, period=2 * np.pi)
        return ok

    # ---------- cubes ----------
    def grasp(self, i, open_to, tag):
        yc = self.grasp_yaw(i)
        ok = self.move(lambda: self.cube_pos(i) + [0, 0, 0.12], open_to, tag + '_above', 0.012, ytgt=yc)
        ok &= self.move(lambda: self.cube_pos(i) + [0, 0, 0.04], open_to, tag + '_near', 0.006, mn=0.15, ytgt=yc)
        ok &= self.move(lambda: self.cube_pos(i), open_to, tag + '_down', 0.005, mn=0.12, ytgt=yc)
        self.hold(12, 1, tag + '_grasp')
        p = self.eff().copy(); ok &= self.move(lambda: p + [0, 0, 0.13], 1, tag + '_lift', 0.02, ytgt=yc)
        return ok and self.cube_pos(i)[2] > 0.08          # really lifted

    def place(self, i, xyz, release_to, tag):
        ok = self.move(lambda: np.array([xyz[0], xyz[1], 0.15]), 1, tag + '_carry', 0.012, ytgt=np.pi / 2)
        ok &= self.move(lambda: np.array([xyz[0], xyz[1], xyz[2] + 0.04]), 1, tag + '_near', 0.005, mn=0.12, ytgt=np.pi / 2)
        # fine alignment using the held cube's own position (the arm lags most near the edge of its reach)
        off = lambda: self.eff()[:2] - self.cube_pos(i)[:2]
        ok &= self.move(lambda: np.array([xyz[0] + off()[0], xyz[1] + off()[1], xyz[2] + 0.04]), 1, tag + '_align', 0.003,
                        mn=0.04, max_t=30, ytgt=np.pi / 2)
        o = off().copy()
        ok &= self.move(lambda: np.array([xyz[0] + o[0], xyz[1] + o[1], xyz[2] + 0.007]), 1, tag + '_lower', 0.005, mn=0.1, ytgt=np.pi / 2)
        yt = self.yaw_target(np.pi / 2); p0 = self.eff().copy()
        for t in range(14):                       # open in place, then keep opening while rising straight up
            tgt = p0 + [0, 0, 0.0 if t < 6 else 0.004 * (t - 5)]
            a = np.zeros(5); a[:3] = np.clip((tgt - self.eff()) * 8, -0.5, 0.5)
            a[4] = self.gripcmd(release_to); a[3] = np.clip((yt - self.yaw()) * 3, -1, 1)
            self.step(a, tag + '_release')
        ok &= self.move(lambda: p0 + [0, 0, 0.1], release_to, tag + '_leave', 0.02, mn=0.1, ytgt=np.pi / 2)   # straight up, slowly
        return ok

    def pick_place(self, i, xyz, open_to, release_to, tag, tries=2):
        for _ in range(tries):
            if self.grasp(i, open_to, tag):
                return self.place(i, xyz, release_to, tag)
            p = self.eff().copy(); self.move(lambda: p + [0, 0, 0.1], 0.0, tag + '_retry', 0.02)
        return False

    def random_moves(self, steps, tag):
        lo, hi = np.array([0.28, -0.30, 0.12]), np.array([0.60, 0.05, 0.30])   # stays above covers and handles
        t0 = len(self.tags)
        while len(self.tags) - t0 < steps:
            tgt = self.rng.uniform(lo, hi); g = float(self.rng.uniform(0, 1)); yt = float(self.rng.uniform(-np.pi / 2, np.pi / 2))
            self.move(lambda: tgt, g, tag, 0.02, mn=float(self.rng.uniform(0.1, 0.4)), ytgt=yt,
                      max_t=min(60, steps - (len(self.tags) - t0)))


class Episode:
    def __init__(self, seed, res=64, version='v2', plan_seed=None, hires=None, cube_color=None):
        self.R = Robot(seed, res=res, version=version, hires=hires)
        self.plan_seed = plan_seed   # v3 only: seed for the cube counts (fixed across retries of one episode index)
        # v3 only: if set, every cube gets this colour id (e.g. 0 = red for the v3red store). The colours are still drawn
        # first and then overridden, so the RNG stream (positions, plan, play) is identical to the default episode.
        self.cube_color = cube_color
        self.rng = self.R.rng
        self.seed = seed
        self.meta = {'seed': seed, 'events': [], 'failures': []}

    # where every cube is: ('table',) or ('drawer', k, slot)
    def table_cubes(self): return [i for i in range(self.n) if self.where[i][0] == 'table']
    def top_table_cubes(self):
        tops = []
        for i in self.table_cubes():
            pi = self.R.cube_pos(i)
            covered = any(np.linalg.norm(self.R.cube_pos(j)[:2] - pi[:2]) < 0.025 and self.R.cube_pos(j)[2] > pi[2] + 0.03
                          for j in self.table_cubes() if j != i)
            if not covered: tops.append(i)
        return tops

    def free_table_spot(self, exclude, zone=None):
        zone = ZONE if zone is None else zone
        others = [self.R.cube_pos(j)[:2] for j in self.table_cubes() if j != exclude]
        for _ in range(500):
            p = self.rng.uniform(zone[0], zone[1])
            if all(np.linalg.norm(p - o) >= MIN_SEP for o in others):
                return np.array([p[0], p[1], 0.02])
        return None

    def log(self, what, ok, real=None, note=''):
        # ok = the scripted motions all converged; real = the outcome check on the simulator state
        real = ok if real is None else bool(real)
        self.meta['events'].append({'step': len(self.R.tags), 'what': what, 'motions_ok': bool(ok), 'outcome_ok': real, 'note': note})
        if not real: self.meta['failures'].append(f'{what} ({note})')

    def run(self):
        if self.R.E.n_drawers == 1:
            return self._run_one_drawer()
        R, rng = self.R, self.rng
        # 1. initial scene
        self.n = n = int(rng.integers(1, 5))
        colors = [int(c) for c in rng.integers(0, 4, size=n)]
        while True:
            p = rng.uniform(ZONE[0], ZONE[1], size=(n, 2))
            if n < 2 or min(np.linalg.norm(p[i] - p[j]) for i in range(n) for j in range(i + 1, n)) >= MIN_SEP: break
        R.E.set_scene(colors, [('table', tuple(q)) for q in p], [R.E.open_slide] * 2, rng)
        R.n_present = n; R.snap()
        self.where = [('table',) for _ in range(n)]
        R.phase = 'start'; R.hold(10, 0.0, 'settle'); R.mark('start')
        # 2. load
        order = [0, 1] if rng.random() < 0.5 else [1, 0]
        m1 = int(rng.integers(1, n + 1)); rem = n - m1
        m2 = int(rng.integers(1, rem + 1)) if rem > 0 else 0
        pool = list(rng.permutation(n))
        plan = {order[0]: [int(c) for c in pool[:m1]], order[1]: [int(c) for c in pool[m1:m1 + m2]]}
        self.colors = colors
        self.meta.update(n=n, colors=[COLOR_NAMES[c] for c in colors], drawer_order=[NAMES[k] for k in order],
                         m=[m1, m2], plan={NAMES[k]: v for k, v in plan.items()})
        R.phase = 'load'
        for k in order:
            slots = list(rng.permutation(4))
            for c, s in zip(plan[k], slots):
                x, y = R.E.slot_xy(k, int(s), R.E.slide(k))
                ok = R.pick_place(c, [x, y, FLOOR_TOP + 0.02], 0.0, 0.2, f'load_c{c}_d{k}s{s}')
                x, y = R.E.slot_xy(k, int(s), R.E.slide(k)); pc = R.cube_pos(c)
                real = np.linalg.norm(pc[:2] - [x, y]) < 0.02 and abs(pc[2] - FLOOR_TOP - 0.02) < 0.004
                self.where[c] = ('drawer', k, int(s)); self.log(f'load cube {c} -> {NAMES[k]} slot {s}', ok, real,
                                                                 f'{np.linalg.norm(pc[:2] - [x, y]) * 1000:.0f} mm off')
        R.mark('loaded')
        # 3. close both
        R.phase = 'close'
        for k in (order if rng.random() < 0.5 else order[::-1]):
            ok = R.drawer(k, R.E.closed_slide, f'close_d{k}'); self.log(f'close {NAMES[k]}', ok, R.E.slide(k) > R.E.closed_slide - 0.006, f'slide {R.E.slide(k):.3f}')
        R.mark('closed')
        # 4. hidden period
        T = int(np.clip(round(rng.normal(T_MEAN, T_STD)), T_MIN, T_MAX)); self.meta['T'] = T
        R.phase = 'hidden'; t0 = len(R.tags); outside = self.table_cubes()
        self.meta['outside'] = len(outside)
        mode = 'random' if not outside else ('pick_place' if len(outside) == 1 else 'stack')
        self.meta['hidden_mode'] = mode
        while len(R.tags) - t0 < T:
            if mode == 'random':
                R.random_moves(T - (len(R.tags) - t0), 'rand')
            elif mode == 'pick_place':
                c = outside[0]; spot = self.free_table_spot(c)
                self.log(f'play: move cube {c}', R.pick_place(c, spot, 0.0, 0.2, f'play_c{c}'))
            else:
                tops = self.top_table_cubes(); c = int(rng.choice(tops))
                targets = [j for j in tops if j != c]
                if targets and rng.random() < 0.6:
                    j = int(rng.choice(targets)); xyz = R.cube_pos(j) + [0, 0, 0.04]; what = f'play: stack cube {c} on {j}'
                else:
                    xyz = self.free_table_spot(c); what = f'play: move cube {c}'
                if xyz is None:
                    R.random_moves(20, 'rand'); continue
                self.log(what, R.pick_place(c, xyz, 0.0, 0.2, f'play_c{c}'))
            if len(R.tags) - t0 == 0: break
        self.meta['hidden_steps'] = len(R.tags) - t0
        R.mark('hidden_end')
        # 5. remaining actions: random merge of (open, unload, close) for each drawer
        seqs = {k: ['open', 'unload', 'close'] for k in (0, 1)}
        merged = []
        while seqs[0] or seqs[1]:
            k = int(rng.choice([j for j in (0, 1) if seqs[j]])); merged.append((k, seqs[k].pop(0)))
        self.meta['after'] = [f'{a} {NAMES[k]}' for k, a in merged]
        R.phase = 'after'; first_open = True
        for k, a in merged:
            if a == 'open':
                ok = R.drawer(k, R.E.open_slide, f'open_d{k}'); self.log(f'open {NAMES[k]}', ok, R.E.slide(k) < R.E.open_slide + 0.02, f'slide {R.E.slide(k):.3f}')
                if first_open: R.mark('first_open'); first_open = False
            elif a == 'close':
                ok = R.drawer(k, R.E.closed_slide, f'close2_d{k}'); self.log(f'close {NAMES[k]}', ok, R.E.slide(k) > R.E.closed_slide - 0.006, f'slide {R.E.slide(k):.3f}')
            else:
                for c in [i for i in range(n) if self.where[i][0] == 'drawer' and self.where[i][1] == k]:
                    spot = self.free_table_spot(c)
                    if spot is None:
                        j = int(rng.choice(self.top_table_cubes())); spot = R.cube_pos(j) + [0, 0, 0.04]
                    ok = R.pick_place(c, spot, 0.3, 0.2, f'unload_c{c}_d{k}')
                    pc = R.cube_pos(c); real = pc[2] < 0.07 and ZONE[0, 0] - 0.03 < pc[0] < ZONE[1, 0] + 0.03 and ZONE[0, 1] - 0.03 < pc[1] < ZONE[1, 1] + 0.03
                    self.where[c] = ('table',); self.log(f'unload cube {c} from {NAMES[k]}', ok, real, f'{np.linalg.norm(pc[:2] - spot[:2]) * 1000:.0f} mm off')
        R.phase = 'end'; R.hold(10, RELEASE, 'end'); R.mark('end')
        self.meta['steps'] = len(R.tags)
        return self

    def _run_one_drawer(self):
        """v3: one drawer. m ~ U{0..4} cubes will be loaded and n ~ U{m..4} cubes (colours with replacement) start in the
        zone; m of them, chosen at random, are loaded into random slots; the drawer closes; hidden period of T steps whose activity depends on
        the cubes left outside (0: random arm moves, 1: pick-and-place on the table, >= 2: move/stack play; the
        primitive running when T expires is finished); open; unload every cube in the drawer; close."""
        R, rng = self.R, self.rng; E = R.E; names = E.color_names
        # loaded count first, uniform over 0..4, then the total: every load count (incl. an empty drawer) is equally likely
        # (drawn from plan_seed when given: a rejected attempt is retried with a new seed for everything else, so
        # without it, harder episodes (more cubes) would be under-represented)
        # [plan_seed, 1]: a stream distinct from default_rng(seed) even when seed == plan_seed (attempt 0); seeding both
        # with the same integer made the colours (drawn from rng) a function of m and n (drawn from prng)
        prng = np.random.default_rng([self.plan_seed, 1]) if self.plan_seed is not None else rng
        m = int(prng.integers(0, 5))
        self.n = n = int(prng.integers(m, 5))
        colors = [int(c) for c in rng.integers(0, 4, size=n)]
        if self.cube_color is not None:   # override after the draw: keeps the RNG stream identical (paired episodes)
            colors = [int(self.cube_color)] * n
        while True:
            p = rng.uniform(ZONE_V3[0], ZONE_V3[1], size=(n, 2))
            if n < 2 or min(np.linalg.norm(p[i] - p[j]) for i in range(n) for j in range(i + 1, n)) >= MIN_SEP: break
        E.set_scene(colors, [('table', tuple(q)) for q in p], [E.open_slide], rng)
        R.n_present = n; R.snap()
        self.where = [('table',) for _ in range(n)]
        R.phase = 'start'; R.hold(10, 0.0, 'settle'); R.mark('start')
        # load the m randomly chosen cubes, in random order, into random distinct slots
        order = [int(c) for c in rng.permutation(n)[:m]]; slots = [int(x) for x in rng.permutation(4)[:m]]
        self.colors = colors
        self.meta.update(n=n, colors=[names[c] for c in colors], drawer_order=['drawer'], m=[m],
                         plan={'drawer': order}, slots=dict(zip(map(str, order), slots)))
        R.phase = 'load'
        for c, s in zip(order, slots):
            x, y = E.slot_xy(0, s, E.slide(0))
            ok = R.pick_place(c, [x, y, FLOOR_TOP + 0.02], 0.0, 0.2, f'load_c{c}_d0s{s}')
            x, y = E.slot_xy(0, s, E.slide(0)); pc = R.cube_pos(c)
            real = np.linalg.norm(pc[:2] - [x, y]) < 0.02 and abs(pc[2] - FLOOR_TOP - 0.02) < 0.004
            self.where[c] = ('drawer', 0, s); self.log(f'load cube {c} -> slot {s}', ok, real,
                                                      f'{np.linalg.norm(pc[:2] - [x, y]) * 1000:.0f} mm off')
        R.mark('loaded')
        R.phase = 'close'
        ok = R.drawer(0, E.closed_slide, 'close_d0'); self.log('close', ok, E.slide(0) > E.closed_slide - 0.006, f'slide {E.slide(0):.3f}')
        R.mark('closed')
        # hidden period: what the arm does depends on how many cubes are still outside
        T = int(np.clip(round(rng.normal(T_MEAN, T_STD)), T_MIN, T_MAX)); self.meta['T'] = T
        R.phase = 'hidden'; t0 = len(R.tags); outside = self.table_cubes()
        self.meta['outside'] = len(outside)
        mode = 'random' if not outside else ('pick_place' if len(outside) == 1 else 'stack')
        self.meta['hidden_mode'] = mode
        while len(R.tags) - t0 < T:
            if mode == 'random':
                R.random_moves(T - (len(R.tags) - t0), 'rand')
            elif mode == 'pick_place':
                c = outside[0]; spot = self.free_table_spot(c, zone=ZONE_V3)
                self.log(f'play: move cube {c}', R.pick_place(c, spot, 0.0, 0.2, f'play_c{c}'))
            else:
                tops = self.top_table_cubes(); c = int(rng.choice(tops))
                targets = [j for j in tops if j != c]
                if targets and rng.random() < 0.6:
                    j = int(rng.choice(targets)); xyz = R.cube_pos(j) + [0, 0, 0.04]; what = f'play: stack cube {c} on {j}'
                else:
                    xyz = self.free_table_spot(c, zone=ZONE_V3); what = f'play: move cube {c}'
                if xyz is None:
                    R.random_moves(20, 'rand'); continue
                self.log(what, R.pick_place(c, xyz, 0.0, 0.2, f'play_c{c}'))
        self.meta['hidden_steps'] = len(R.tags) - t0
        R.mark('hidden_end')
        self.meta['after'] = ['open drawer', 'unload drawer', 'close drawer']
        R.phase = 'after'
        ok = R.drawer(0, E.open_slide, 'open_d0'); self.log('open', ok, E.slide(0) < E.open_slide + 0.02, f'slide {E.slide(0):.3f}')
        R.mark('first_open')
        for c in [i for i in range(n) if self.where[i][0] == 'drawer']:
            spot = self.free_table_spot(c, zone=ZONE_V3)
            if spot is None:   # zone crowded: put it on top of a table cube
                j = int(rng.choice(self.top_table_cubes())); spot = R.cube_pos(j) + [0, 0, 0.04]
            ok = R.pick_place(c, spot, 0.3, 0.2, f'unload_c{c}_d0')
            pc = R.cube_pos(c); real = pc[2] < 0.07 and np.all(np.abs(pc[:2] - spot[:2]) < 0.03)
            self.where[c] = ('table',); self.log(f'unload cube {c}', ok, real, f'{np.linalg.norm(pc[:2] - spot[:2]) * 1000:.0f} mm off')
        ok = R.drawer(0, E.closed_slide, 'close2_d0'); self.log('close again', ok, E.slide(0) > E.closed_slide - 0.006, f'slide {E.slide(0):.3f}')
        R.phase = 'end'; R.hold(10, RELEASE, 'end'); R.mark('end')
        self.meta['steps'] = len(R.tags)
        return self
