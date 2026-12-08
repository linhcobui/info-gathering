"""Two-drawer cube scene: OGBench cube-quadruple + two sliding open-top drawers that hide under low covers.

Built on the OGBench submodule (imported, never edited). Drawer 0 is farther from the camera, drawer 1 nearer.
Each drawer has a 2 x 2 grid of fixed slots, a raised deck behind the back rim that stays under the cover,
and an L-shaped handle the gripper closes on. Units: metres.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'submodules' / 'ogbench'))
import mujoco
import numpy as np
from ogbench.manipspace import lie
from ogbench.manipspace.envs.cube_env import CubeEnv

DESC = _ROOT / 'submodules' / 'ogbench' / 'ogbench' / 'manipspace' / 'descriptions'
TRAY_XS = (0.335, 0.545)      # far tray, near tray (camera looks from +x)
TRAY_XS_BY_VERSION = {'v1': TRAY_XS, 'v2': TRAY_XS, 'v3': (0.44,)}   # v3: one drawer, centred where the two were
TRAY_Y_OPEN = -0.02           # centre of the loading area when pulled out
FLOOR_HX = 0.08               # loading floor half width (x): 16 cm, room for a finger beside every cube
FLOOR_H = 0.06                # loading floor half depth (y): 12 cm, unchanged, so the cover keeps its length
T = 0.005                     # rim thickness
FLOOR_TOP = 0.012
LIP = 0.015                   # rim height above the floor (all four sides, front included)
RIM_TOP = FLOOR_TOP + LIP
EXT_LEN = 0.10                # raised deck behind the back rim; it never leaves the cover
IN_DEPTH = 0.015              # how far past the cover's front face the front rim goes when closed
TRAVEL = 2 * (FLOOR_H + T) + IN_DEPTH     # 15.5 cm: loading area fully inside when closed
COVER_IN_H = 0.065            # inner height of the cover
TRAY_DAMPING = 15
L_WIDTH = 0.118               # L handle: width along x = the Scene handle's full width (bar 10 cm + 2 x 0.9 cm)
L_REACH = 0.055               # length of the low arm out from the front rim (gripper clears the rim)
L_ARM_T = 0.008               # arm thickness
L_THICK = 0.012               # upright thickness (what the fingers close on)
L_TOP = 0.04                  # top of the upright (4 cm)
BAR_Z = (0.020, 0.044)        # v2 pull handle: bar bottom / top height (grasp site at 0.03, as in v1)
STANDOFF_T = 0.010            # v2 handle standoff thickness (x)
SLOT_X, SLOT_Y = 0.036, 0.032
BLUE = [0.6, 0.72, 0.94, 1]   # Scene drawer_body (unchanged)
CUBE_PURPLE = [0.61, 0.28, 0.82, 1]  # v2 colour 3 (OGBench 'purple'); v1 colour 3 is OGBench green
CUBE_BLUE = [0.10, 0.22, 0.62, 1]   # the blue CUBE, darker than OGBench's so it stands apart from the drawer
HANDLE_RGBA = [0.9, 0.9, 0.9, 1]
CLOSED = TRAVEL

# Pixel camera ('front_pixels'). v1 = OGBench cube-env camera, straight down the -x axis at 39 deg: the covers read as
# flat mats and the slide reads as a sideways shift (the 2026-11-08 store was rendered with it). v2 (2026-11-10) looks
# from the front-left, low (azimuth 135 deg, elevation -30 deg, 0.8 m from (0.44, -0.06, 0.07)): the covers read as
# boxes, the drawers slide out toward the camera like a chest of drawers, and the arm, which comes from behind on the
# left, covers less of the drawers than from the earlier, higher -50 deg view.
# v2 drawer (2026-11-10): seen from the v2 camera, v1's low front rim shows the cubes in a closed drawer, so v2 has an
# overlay front panel the size of the cabinet front, a solid block at the back instead of a rim + deck, a pull handle
# (bar on two standoffs), joint limits at fully open (block flush with the cabinet front) and closed (panel flush), and
# one green and one wood drawer (tray a shade darker than its cabinet). Side rims stay 1.5 cm: cubes are gripped with the fingers across the drawer (x).
TRAVEL_V2 = 2 * FLOOR_H       # 12 cm: open = back block flush with the cabinet front, closed = front panel flush
PANEL_H = COVER_IN_H - 0.003   # v2 front panel height (6.2 cm; a 7.1 cm overlay made cube loading fail more often)
PANEL_HX = FLOOR_HX + 2 * T + 0.012   # v2 front panel half width = the cabinet's outside half width
OPEN_LIMIT_V2 = 0.0           # v2 slide at full extension (joint limit): block front flush with the cabinet front
OPEN_SLIDE = {'v1': 0.0, 'v2': 0.004, 'v3': 0.004}   # rest / scripted open position; v2 stops 4 mm short of the end stop
                              # (resting against the stop let the gripper rattle the drawer and tip cubes)
COVER_SETBACK_V2 = 0.0        # v2 cabinet front face behind the open block's front face
BLOCK_H = 0.055               # v2 back block height (under the header; cubes are 4 cm, tops at 5.2 cm)
HEADER_Z = 0.058              # v2 cabinet header strip bottom (opening height); the 6.2 cm front panel overlaps it
BLOCK_LEN = 0.10              # v2 solid block behind the loading area (stays inside the cabinet)
CLOSED_SLIDE = {'v1': CLOSED, 'v2': TRAVEL_V2 - 0.001, 'v3': TRAVEL_V2 - 0.001}   # scripted closing target (v2: 1 mm short of the stop)
# v2 colours: cabinet (static body) per drawer, and the sliding tray (floor, rims, front panel, back block) a shade
# darker; drawer 0 light green, drawer 1 tan wood. The ground is one flat matte dark blue (no checker, no grid marks,
# no specular highlight). The robot arm is rendered opaque (OGBench pixel envs make it see-through).
CABINET_RGBA = [[0.45, 0.70, 0.42, 1], [0.55, 0.40, 0.26, 1]]
TRAY_RGBA = [[0.30, 0.50, 0.28, 1], [0.40, 0.28, 0.17, 1]]
DRAWER_COLOURS = {'v2': (CABINET_RGBA, TRAY_RGBA), 'v3': ([CABINET_RGBA[1]], [TRAY_RGBA[1]])}   # v3: the wood one
# v3 cube palette (colour ids 0..3), drawn with replacement
CUBE_PALETTE_V3 = [[0.96, 0.26, 0.33, 1],   # 0 red (OGBench)
                   [0.98, 0.84, 0.12, 1],   # 1 yellow
                   [0.61, 0.28, 0.82, 1],   # 2 purple (OGBench)
                   [0.06, 0.74, 0.21, 1]]   # 3 green (OGBench)
COLOR_NAMES = {'v1': ['red', 'blue', 'orange', 'green'], 'v2': ['red', 'blue', 'orange', 'purple'],
               'v3': ['red', 'yellow', 'purple', 'green']}
GROUND_HALF = 6.0             # v3: ground plane half size (m); OGBench's is 1 m and the void shows past its edge
GROUND_RGBA = [0.10, 0.13, 0.20, 1]   # flat matte dark blue (between OGBench's two checker blues)

CAMERAS = {
    'v1': dict(pos=(1.053, -0.014, 0.639), xyaxes=(0.000, 1.000, 0.000, -0.628, 0.001, 0.778)),
    'v2': dict(pos=(0.9299, -0.5499, 0.47), xyaxes=(0.7071, 0.7071, -0.0, -0.3536, 0.3536, 0.866)),
    'v3': dict(pos=(0.9684, -0.2255, 0.35), xyaxes=(0.2588, 0.9659, -0.0, -0.483, 0.1294, 0.866)),   # az 165, el -30 (least arm occlusion, see docs), 0.56 m from (0.50, -0.10, 0.07): zone + open drawer fill the frame
}


class TrayCubeEnv(CubeEnv):
    def __init__(self, *a, version='v2', **k):
        self._version = version      # 'v1' = the 2026-11-08 store; 'v2' = front-left camera + redesigned drawers
        if version != 'v1':
            k.setdefault('pixel_transparent_arm', False)   # v2: the arm is always drawn opaque
        super().__init__('quadruple', *a, **k)

    def build_mjcf_model(self):
        arena = super().build_mjcf_model()
        if self._version != 'v1':   # v2: the gripper keeps its usual black / grey (OGBench pixel envs make it purple)
            arena.find('material', 'ur5e/robotiq/black').rgba = [0.149, 0.149, 0.149, 1]
            arena.find('material', 'ur5e/robotiq/pad_gray').rgba = [0.5, 0.5, 0.5, 1]
        return arena

    def add_objects(self, arena):
        super().add_objects(arena)
        cam = arena.find('camera', 'front_pixels')
        cam.pos, cam.xyaxes = CAMERAS[self._version]['pos'], CAMERAS[self._version]['xyaxes']
        arena.asset.add('material', name='tray_body', rgba=BLUE, shininess=1, reflectance=0.3, specular=0.5)
        if self._version != 'v1':
            cab, trc = DRAWER_COLOURS[self._version]
            # v3: matte wood (v2's reflectance 0.3 mirrored the cubes in the drawer floor and walls)
            fin = (dict(shininess=1, reflectance=0.3, specular=0.5) if self._version == 'v2'
                   else dict(shininess=0.1, reflectance=0.0, specular=0.05))
            for k in range(len(self.tray_xs)):
                arena.asset.add('material', name=f'tray_body_{k}', rgba=trc[k], **fin)
                arena.asset.add('material', name=f'cabinet_{k}', rgba=cab[k], **fin)
            ground = arena.find('material', 'grid')      # OGBench floor: checker texture with grid marks
            ground.texture = None
            ground.rgba = GROUND_RGBA
            ground.specular, ground.shininess, ground.reflectance = 0.0, 0.0, 0.0
            if self._version == 'v3':
                arena.find('geom', 'floor').size = [GROUND_HALF, GROUND_HALF, 0.01]
        arena.asset.add('material', name='tray_handle', rgba=HANDLE_RGBA, shininess=1, reflectance=0.7, specular=0.5)
        for k, x in enumerate(self.tray_xs):
            self._add_tray(arena.worldbody, k, x)

    def _add_tray(self, wb, k, x):
        if self._version != 'v1':
            return self._add_tray_v2(wb, k, x)
        fr = [1.5, 0.01, 0.001]
        HX = FLOOR_HX
        tray = wb.add('body', name=f'tray_{k}', pos=[x, TRAY_Y_OPEN, 0])
        tray.add('joint', name=f'tray_slide_{k}', type='slide', axis=[0, 1, 0], range=[-0.02, TRAVEL + 0.005],   # a closed drawer can't be shoved further in by a closing finger
                 limited=True, damping=TRAY_DAMPING, armature=0.01)
        tray.add('geom', name=f'tray_floor_{k}', type='box', size=[HX + T, FLOOR_H + T, 0.005],
                 pos=[0, 0, FLOOR_TOP - 0.005], material='tray_body', friction=fr, condim=4, mass=0.3)
        zc, hz = (RIM_TOP + 0.002) / 2, (RIM_TOP - 0.002) / 2
        for name, pos, size in [
            ('l', [-(HX + T), 0, zc], [T, FLOOR_H + 2 * T, hz]),
            ('r', [(HX + T), 0, zc], [T, FLOOR_H + 2 * T, hz]),
            ('back', [0, FLOOR_H + T, zc], [HX, T, hz]),
            ('front', [0, -(FLOOR_H + T), zc], [HX, T, hz]),
        ]:
            tray.add('geom', name=f'tray_lip_{name}_{k}', type='box', pos=pos, size=size, material='tray_body', mass=0.05)
        # raised deck behind the back rim, flush with the rim top; it stays inside the cover
        y_ext0 = FLOOR_H + 2 * T
        tray.add('geom', name=f'tray_ext_{k}', type='box', pos=[0, y_ext0 + EXT_LEN / 2, zc],
                 size=[HX + 2 * T, EXT_LEN / 2, hz], material='tray_body', mass=0.2)
        # L-shaped prism handle (extruded along x): a low arm out from the front rim, then an upright plate;
        # the gripper closes on the top of the upright with its fingers along the slide axis
        py = -(FLOOR_H + 2 * T)                         # front face of the front rim
        hw = L_WIDTH / 2
        tray.add('geom', name=f'tray_handle_arm_{k}', type='box', pos=[0, py - L_REACH / 2, L_ARM_T / 2 + 0.002],
                 size=[hw, L_REACH / 2, L_ARM_T / 2], material='tray_handle', friction=fr, condim=4, mass=0.03)
        yu = py - L_REACH - L_THICK / 2
        tray.add('geom', name=f'tray_handle_up_{k}', type='box', pos=[0, yu, (L_TOP + 0.002) / 2],
                 size=[hw, L_THICK / 2, (L_TOP - 0.002) / 2], material='tray_handle', friction=fr, condim=4, mass=0.03)
        tray.add('site', name=f'tray_handle_site_{k}', pos=[0, yu, L_TOP - 0.01], size=[0.005], rgba=[0, 1, 0, 0])
        # cover: static low box, open on the -y face; its front face sits just behind the open tray's back rim
        y0 = TRAY_Y_OPEN + FLOOR_H + 2 * T + 0.003
        L = TRAVEL + EXT_LEN + 0.01           # long enough that the raised deck stays inside when closed
        W = FLOOR_HX + 2 * T + 0.006
        w = 0.006
        cover = wb.add('body', name=f'cover_{k}', pos=[x, y0, 0])
        for name, pos, size in [
            ('top', [0, L / 2 + w / 2, COVER_IN_H + w / 2], [W + w, L / 2 + w / 2, w / 2]),
            ('l', [-(W + w / 2), L / 2, COVER_IN_H / 2], [w / 2, L / 2, COVER_IN_H / 2]),
            ('r', [(W + w / 2), L / 2, COVER_IN_H / 2], [w / 2, L / 2, COVER_IN_H / 2]),
            ('back', [0, L + w / 2, COVER_IN_H / 2], [W + w, w / 2, COVER_IN_H / 2]),
        ]:
            cover.add('geom', name=f'cover_{name}_{k}', type='box', pos=pos, size=size, material='tray_body')

    def _add_tray_v2(self, wb, k, x):
        """v2 drawer = an open loading area (floor + 1.5 cm side rims) between an overlay front panel with a pull
        handle and a solid block at the back. Fully open = the block's front face flush with the cabinet (cover) front
        face; closed = the front panel's back face flush with it. Both ends are joint limits."""
        fr = [1.5, 0.01, 0.001]
        HX = FLOOR_HX
        mat = f'tray_body_{k}'
        W, w = FLOOR_HX + 2 * T + 0.006, 0.006           # cover inner half width, wall thickness (as v1)
        tray = wb.add('body', name=f'tray_{k}', pos=[x, TRAY_Y_OPEN, 0])
        tray.add('joint', name=f'tray_slide_{k}', type='slide', axis=[0, 1, 0], range=[OPEN_LIMIT_V2, TRAVEL_V2],
                 limited=True, damping=TRAY_DAMPING, armature=0.01)
        tray.add('geom', name=f'tray_floor_{k}', type='box', size=[HX + T, FLOOR_H + T, 0.005],
                 pos=[0, 0, FLOOR_TOP - 0.005], material=mat, friction=fr, condim=4, mass=0.3)
        zc, hz = (RIM_TOP + 0.002) / 2, (RIM_TOP - 0.002) / 2
        for name, sx in (('l', -1), ('r', 1)):
            tray.add('geom', name=f'tray_lip_{name}_{k}', type='box', pos=[sx * (HX + T), 0, zc],
                     size=[T, FLOOR_H + 2 * T, hz], material=mat, mass=0.05)
        # overlay front panel: as wide and tall as the cover's outside, so a closed drawer seals the opening
        ph, phx = PANEL_H, PANEL_HX
        tray.add('geom', name=f'tray_lip_front_{k}', type='box', pos=[0, -(FLOOR_H + T), (ph + 0.002) / 2],
                 size=[phx, T, (ph - 0.002) / 2], material=mat, mass=0.08)
        # solid block behind the loading area; slides under the cabinet's header strip and never leaves the cabinet
        bh = BLOCK_H
        tray.add('geom', name=f'tray_block_{k}', type='box', pos=[0, FLOOR_H + BLOCK_LEN / 2, (bh + 0.002) / 2],
                 size=[HX + 2 * T, BLOCK_LEN / 2, (bh - 0.002) / 2], material=mat, mass=0.2)
        # pull handle: a bar held out by two standoffs at its ends, where v1's L upright was (same grasp site)
        py = -(FLOOR_H + 2 * T)                         # front face of the front panel
        yu = py - L_REACH - L_THICK / 2
        bz0, bz1 = BAR_Z
        bw = L_WIDTH / 2 - 0.012
        tray.add('geom', name=f'tray_handle_up_{k}', type='box', pos=[0, yu, (bz0 + bz1) / 2],
                 size=[bw, L_THICK / 2, (bz1 - bz0) / 2], material='tray_handle', friction=fr, condim=4, mass=0.03)
        for sx in (-1, 1):
            tray.add('geom', name=f'tray_handle_post{"lr"[sx > 0]}_{k}', type='box',
                     pos=[sx * (bw - STANDOFF_T / 2), py - L_REACH / 2, (bz0 + bz1) / 2],
                     size=[STANDOFF_T / 2, L_REACH / 2, (bz1 - bz0) / 2 * 0.8], material='tray_handle', mass=0.01)
        tray.add('site', name=f'tray_handle_site_{k}', pos=[0, yu, L_TOP - 0.01], size=[0.005], rgba=[0, 1, 0, 0])
        # cover (cabinet): open on the -y face, which is flush with the open drawer's block
        y0 = TRAY_Y_OPEN + FLOOR_H + COVER_SETBACK_V2
        L = TRAVEL_V2 + BLOCK_LEN + 0.005
        cover = wb.add('body', name=f'cover_{k}', pos=[x, y0, 0])
        for name, pos, size in [
            ('top', [0, L / 2 + w / 2, COVER_IN_H + w / 2], [W + w, L / 2 + w / 2, w / 2]),
            ('l', [-(W + w / 2), L / 2, COVER_IN_H / 2], [w / 2, L / 2, COVER_IN_H / 2]),
            ('r', [(W + w / 2), L / 2, COVER_IN_H / 2], [w / 2, L / 2, COVER_IN_H / 2]),
            ('back', [0, L + w / 2, COVER_IN_H / 2], [W + w, w / 2, COVER_IN_H / 2]),
            # header strip across the top of the opening; a closed drawer's front panel overlaps it, so no light gets
            # in over the panel
            ('header', [0, w / 2, (HEADER_Z + COVER_IN_H) / 2], [W, w / 2, (COVER_IN_H - HEADER_Z) / 2]),
        ]:
            cover.add('geom', name=f'cover_{name}_{k}', type='box', pos=pos, size=size, material=f'cabinet_{k}')

    # ---- helpers ----
    @property
    def tray_xs(self):
        return TRAY_XS_BY_VERSION[self._version]

    @property
    def n_drawers(self):
        return len(self.tray_xs)

    @property
    def color_names(self):
        return COLOR_NAMES[self._version]

    @property
    def closed_slide(self):
        return CLOSED_SLIDE[self._version]

    @property
    def open_slide(self):
        return OPEN_SLIDE[self._version]

    def slide(self, k):
        return float(self._data.joint(f'tray_slide_{k}').qpos[0])

    def handle_pos(self, k):
        return self._data.site(f'tray_handle_site_{k}').xpos.copy()

    def slot_xy(self, k, s, slide):
        ox, oy = [(-SLOT_X, -SLOT_Y), (SLOT_X, -SLOT_Y), (-SLOT_X, SLOT_Y), (SLOT_X, SLOT_Y)][s]
        return self.tray_xs[k] + ox, TRAY_Y_OPEN + slide + oy

    def set_scene(self, colors, where, slides, rng):
        """colors[i] in 0..3 (OGBench red, blue, orange, green); where[i] = ('table', (x, y)) or ('tray', k, slot)."""
        n = len(colors)
        if not hasattr(self, '_palette'):
            self._palette = self._cube_colors[:4].copy()
            self._palette[1] = CUBE_BLUE
            if self._version == 'v2':
                self._palette[3] = CUBE_PURPLE   # v2: colour 3 is purple, not green (too close to the green drawer)
            elif self._version == 'v3':
                self._palette = np.array(CUBE_PALETTE_V3)
        for i in range(n):  # post_step recolours cube i from these arrays every step
            self._cube_colors[i] = self._palette[colors[i]]
            self._cube_success_colors[i] = self._palette[colors[i]]
        for k, s in enumerate(slides):
            self._data.joint(f'tray_slide_{k}').qpos[0] = s
        for i in range(4):
            j = self._data.joint(f'object_joint_{i}')
            gids = self._cube_geom_ids_list[i]
            if i < n:
                for g in gids:
                    self._model.geom(g).rgba = self._cube_colors[i]
                    self._model.geom(g).friction = [1.5, 0.01, 0.001]
                    self._model.geom(g).condim = 4
                if where[i][0] == 'tray':
                    _, k, s = where[i]
                    x, y = self.slot_xy(k, s, slides[k])
                    j.qpos[:3] = (x, y, FLOOR_TOP + 0.0201)
                else:
                    x, y = where[i][1]
                    j.qpos[:3] = (x, y, 0.0201)
                j.qpos[3:] = lie.SO3.from_z_radians(rng.uniform(-0.15, 0.15)).wxyz.tolist()
            else:  # absent cube: invisible, no contacts, parked under the floor
                for g in gids:
                    self._model.geom(g).rgba[3] = 0
                    self._model.geom(g).contype = 0
                    self._model.geom(g).conaffinity = 0
                j.qpos[:3] = (0.0, 2.0, -0.5)
            for tg in self._cube_target_geom_ids_list[i]:
                self._model.geom(tg).rgba[3] = 0
            self._data.mocap_pos[self._cube_target_mocap_ids[i]] = (0.0, 3.0, -1.0)
        mujoco.mj_forward(self._model, self._data)
