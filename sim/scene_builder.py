"""Programmatic MuJoCo MjSpec workbench scene builder for the Dual-Arm SO-101 Rubik's Cube Solver.

Places two side-by-side SO-ARM101 robots 12.0 inches (0.305 m) apart along the same workbench
edge (both facing +X), each equipped with Cube Claw v2 and the official SO-ARM101 wrist camera
mount on top, interacting with a physically twistable 26-cubie 6-face Rubik's cube.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import mujoco

from sim.gripper_models import build_so101_with_gripper
from sim.rubiks_cube_6face import CUBE_HALF_SIZE, build_rubiks_cube_6face_spec


def _yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0))


def _lookat_quat(cam_pos: list[float], target: list[float]) -> list[float]:
    """Compute MuJoCo camera quaternion [w, x, y, z] looking from cam_pos at target (+Z up)."""
    import numpy as np
    p = np.array(cam_pos, dtype=float)
    t = np.array(target, dtype=float)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd
    up = np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(fwd, up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.column_stack([x_cam, y_cam, z_cam])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q.tolist()


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    title: str
    gripper_type: str
    object_name: str
    dual_arm: bool
    pick_pos: tuple[float, float, float]
    place_pos: tuple[float, float, float]
    object_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


TASK_CONFIGS: dict[str, TaskConfig] = {
    "rubiks_cube_dual": TaskConfig(
        task_id="rubiks_cube_dual",
        title="Dual-Arm SO-101 Rubik's Cube Solver (Cube Claw v2, 1 ft apart)",
        gripper_type="cube_claw",
        object_name="rubiks_cube",
        dual_arm=True,
        pick_pos=(0.40, 0.08, CUBE_HALF_SIZE),
        place_pos=(0.34, -0.10, CUBE_HALF_SIZE),
        object_quat=_yaw_quat(math.atan2(0.08 - 0.1525, 0.40 - 0.0388)),
    ),
}


def build_workbench_spec(
    task_id: str = "rubiks_cube_dual",
    use_stock_gripper: bool = False,
    table_friction: float = 0.65,
) -> mujoco.MjSpec:
    """Build the physically calibrated dual-arm SO-101 Rubik's cube workbench MjSpec."""
    cfg = TASK_CONFIGS.get(task_id, TASK_CONFIGS["rubiks_cube_dual"])
    gtype = "stock" if use_stock_gripper else cfg.gripper_type

    spec = mujoco.MjSpec()
    spec.modelname = f"so101_{cfg.task_id}_{gtype}"
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 40
    spec.option.ls_iterations = 40
    spec.option.impratio = 10.0

    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.32, 0.32, 0.32]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.global_.cameraid = 0
    spec.visual.rgba.haze = [0.15, 0.18, 0.22, 1.0]

    sky = spec.add_texture()
    sky.name = "skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.22, 0.26, 0.33]
    sky.rgb2 = [0.09, 0.11, 0.14]
    sky.width = 256
    sky.height = 1536

    tex = spec.add_texture()
    tex.name = "bench_grid"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.76, 0.72, 0.66]
    tex.rgb2 = [0.72, 0.68, 0.62]
    tex.width = 512
    tex.height = 512

    mat_bench = spec.add_material()
    mat_bench.name = "workbench_mat"
    mat_bench.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bench_grid"
    mat_bench.texrepeat = [10.0, 10.0]
    mat_bench.roughness = 0.65

    mat_pick = spec.add_material()
    mat_pick.name = "pick_zone_mat"
    mat_pick.rgba = [0.22, 0.45, 0.72, 0.45]
    mat_pick.roughness = 0.6

    mat_place = spec.add_material()
    mat_place.name = "place_zone_mat"
    mat_place.rgba = [0.16, 0.72, 0.42, 0.55]
    mat_place.roughness = 0.6

    l1 = spec.worldbody.add_light()
    l1.name = "key_light"
    l1.pos = [0.4, -0.5, 1.2]
    l1.dir = [-0.2, 0.3, -1.0]
    l1.diffuse = [0.75, 0.74, 0.72]
    l1.castshadow = True

    l2 = spec.worldbody.add_light()
    l2.name = "fill_light"
    l2.pos = [-0.5, 0.5, 0.9]
    l2.dir = [0.3, -0.3, -1.0]
    l2.diffuse = [0.38, 0.40, 0.44]
    l2.castshadow = False

    cam = spec.worldbody.add_camera()
    cam.name = "workbench_cam"
    cam.pos = [0.68, -0.46, 0.42]
    cam.quat = _lookat_quat(cam.pos, [0.18, -0.02, 0.09])
    cam.fovy = 45

    cam_close = spec.worldbody.add_camera()
    cam_close.name = "grasp_closeup"
    cam_close.pos = [0.54, -0.34, 0.24]
    cam_close.quat = _lookat_quat(cam_close.pos, [0.24, -0.14, 0.07])
    cam_close.fovy = 40

    floor = spec.worldbody.add_geom()
    floor.name = "workbench_top"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [1.5, 1.5, 0.05]
    floor.material = "workbench_mat"
    floor.condim = 4
    floor.friction = [table_friction, 0.015, 0.002]
    floor.solref = [0.004, 1.0]
    floor.solimp = [0.95, 0.995, 0.0005, 0.5, 2.0]

    pick_pad = spec.worldbody.add_geom()
    pick_pad.name = "pick_zone_marker"
    pick_pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pick_pad.pos = [cfg.pick_pos[0], cfg.pick_pos[1], 0.0001]
    pick_pad.size = [0.052, 0.0001, 0.0]
    pick_pad.material = "pick_zone_mat"
    pick_pad.contype = 0
    pick_pad.conaffinity = 0
    pick_pad.group = 1

    place_pad = spec.worldbody.add_geom()
    place_pad.name = "place_zone_marker"
    place_pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    place_pad.pos = [cfg.place_pos[0], cfg.place_pos[1], 0.0001]
    place_pad.size = [0.052, 0.0001, 0.0]
    place_pad.material = "place_zone_mat"
    place_pad.contype = 0
    place_pad.conaffinity = 0
    place_pad.group = 1

    edge_bar = spec.worldbody.add_geom()
    edge_bar.name = "table_edge_rail"
    edge_bar.type = mujoco.mjtGeom.mjGEOM_BOX
    edge_bar.pos = [-0.085, 0.0, 0.002]
    edge_bar.size = [0.008, 0.42, 0.002]
    edge_bar.rgba = [0.35, 0.32, 0.28, 0.90]
    edge_bar.contype = 0
    edge_bar.conaffinity = 0
    edge_bar.group = 1

    def _sync_opt(child_spec: mujoco.MjSpec) -> None:
        child_spec.option.timestep = spec.option.timestep
        child_spec.option.iterations = spec.option.iterations
        child_spec.option.ls_iterations = spec.option.ls_iterations

    # Both SO-101 robots on the same workbench edge (X=0, Y=±0.1525 m -> 1 ft apart), facing +X,
    # BOTH equipped with Cube Claw v2 and the official SO-ARM101 wrist camera mount on top!
    arm1_spec = build_so101_with_gripper(gtype, include_wrist_camera=True)
    _sync_opt(arm1_spec)
    f1 = spec.worldbody.add_frame()
    f1.name = "arm1_mount"
    f1.pos = [0.0, 0.1525, 0.0]
    f1.quat = [1.0, 0.0, 0.0, 0.0]
    spec.attach(arm1_spec, prefix="arm1_", frame=f1)

    arm2_spec = build_so101_with_gripper(gtype, include_wrist_camera=True)
    _sync_opt(arm2_spec)
    f2 = spec.worldbody.add_frame()
    f2.name = "arm2_mount"
    f2.pos = [0.0, -0.1525, 0.0]
    f2.quat = [1.0, 0.0, 0.0, 0.0]
    spec.attach(arm2_spec, prefix="arm2_", frame=f2)

    # Physically twistable 26-cubie 6-face Rubik's cube
    obj_spec = build_rubiks_cube_6face_spec()
    _sync_opt(obj_spec)
    root_obj = obj_spec.worldbody.first_body()
    fj = root_obj.add_freejoint()
    fj.name = f"{cfg.object_name}_free"

    obj_frame = spec.worldbody.add_frame()
    obj_frame.name = "object_spawn"
    obj_frame.pos = list(cfg.pick_pos)
    obj_frame.quat = list(cfg.object_quat)
    spec.attach(obj_spec, prefix="obj_", frame=obj_frame)

    return spec
