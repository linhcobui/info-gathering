"""Re-render chosen frames of a recorded OGBar episode at high resolution from the stored qpos/qvel/ctrl."""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, '/home/linhco/info-gathering/src')
import json, numpy as np, zarr, mujoco, yaml
from PIL import Image
from ogbar.envs.bar_env import BarEnv

zp, out, res = sys.argv[1], sys.argv[2], int(sys.argv[3])
frames = dict(a.split('=') for a in sys.argv[4:])
g = zarr.open_group(zp, 'r')
cfg = json.loads(g.attrs['config']) if isinstance(g.attrs['config'], str) else g.attrs['config']
def mk(r):
    return BarEnv(cfg, ob_type='pixels', width=r, height=r, visualize_info=False, terminate_at_goal=False,
                  pixel_transparent_arm=cfg['env']['pixel_transparent_arm'], assets_dir=cfg['env']['assets_dir'])
seed = int(g['episode_seeds'][0]); wr = float(g['episode/w_right'][0])
for r in (cfg['resolution'], res):
    env = mk(r); env.reset(seed=seed, options={'w_right': wr})
    for name, t in frames.items():
        t = int(t)
        env._data.qpos[:] = g['qpos'][t]; env._data.qvel[:] = g['qvel'][t]; env._data.ctrl[:] = g['ctrl'][t]
        mujoco.mj_forward(env._model, env._data)
        img = env.render()
        if r == cfg['resolution']:
            err = np.abs(img.astype(int) - g['rgb'][t].astype(int))
            print(f'{name} t={t}: re-render vs stored rgb, mean |diff| {err.mean():.2f}, max {err.max()}')
        else:
            Image.fromarray(img).save(f'{out}/{name}.jpg', quality=95)
            Image.fromarray(g['rgb'][t]).save(f'{out}/{name}_224px_stored.jpg', quality=95)
    env.close()
