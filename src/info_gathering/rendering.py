"""Shared rendering: build the model, pose bodies kinematically, render frames."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

from .scene_builder import build_scene_xml


def build_model(cfg, meshdir_abs):
    """Compile the scene and return (model, data, handles)."""
    xml = build_scene_xml(cfg, meshdir_abs)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    handles = {
        "cup_mocap": [model.body(f"cup{k}").mocapid[0] for k in range(int(cfg.get("n_cups", 3)))],
        "ball_qadr": model.jnt_qposadr[model.joint("ball_free").id],
    }
    return model, data, handles


def render_episode(model, data, handles, ep, cfg, renderer=None):
    """Kinematically pose cups + ball each frame and render.
    ep: dict from choreograph() with cup_xyz (T,3,3) and ball_xyz (T,3).
    Returns rgb uint8 array (T, res, res, 3)."""
    res = cfg["resolution"]
    cam = cfg["camera"]
    cup_mocap = handles["cup_mocap"]
    bq = handles["ball_qadr"]
    T = ep["cup_xyz"].shape[0]

    own_renderer = renderer is None
    if own_renderer:
        renderer = mujoco.Renderer(model, height=res, width=res)

    frames = np.empty((T, res, res, 3), dtype=np.uint8)
    try:
        for t in range(T):
            for k in range(len(cup_mocap)):
                data.mocap_pos[cup_mocap[k]] = ep["cup_xyz"][t, k]
            data.qpos[bq:bq + 3] = ep["ball_xyz"][t]
            data.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)  # kinematic pose, no physics
            renderer.update_scene(data, camera=cam)
            frames[t] = renderer.render()
    finally:
        if own_renderer:
            renderer.close()
    return frames


def set_camera_yaw(model, cfg, yaw_deg, pivot=(0.0, 0.0, 0.0)):
    """Orbit cfg["camera"] about the vertical axis through `pivot` (default: the middle cup) by yaw_deg
    degrees (+ = counter-clockwise seen from above: the camera moves to the scene's right and looks back
    toward the left). The base pose is cfg's camera_pos / camera_xyaxes (scene_builder defaults), so calls
    do not accumulate and yaw 0 is exactly the compiled camera."""
    cam = model.camera(cfg["camera"]).id
    pos = np.asarray(cfg.get("camera_pos", [0, -0.6, 0.32]), dtype=np.float64)
    xy = np.asarray(cfg.get("camera_xyaxes", [1, 0, 0, 0, 0.5, 0.87]), dtype=np.float64)
    x = xy[:3] / np.linalg.norm(xy[:3])
    y = xy[3:] - x * (x @ xy[3:])
    y /= np.linalg.norm(y)
    th = np.deg2rad(float(yaw_deg))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    piv = np.asarray(pivot, dtype=np.float64)
    mat = R @ np.stack([x, y, np.cross(x, y)], axis=1)               # columns: camera x, y, z in world frame
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, mat.reshape(-1))
    model.cam_pos[cam] = R @ (pos - piv) + piv
    model.cam_quat[cam] = q
