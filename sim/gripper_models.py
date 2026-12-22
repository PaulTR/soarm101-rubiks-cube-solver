"""Build MuJoCo MjSpec for SO-ARM101 equipped with Cube Claw v2 (or stock SO-101 jaw).

Mounts Cube Claw v2 directly onto the official `robotstudio_so101/so101.xml` `gripper`
body (at the wrist_roll aluminum horn interface, `Z_cad = 0`), while preserving the
official SO-ARM101 `camera_mount` body (`wrist_roll_follower_so101_camera_mount.stl`,
colliders, and live `wrist_cam` sensor) on both arms.
"""
from __future__ import annotations

import math
from pathlib import Path
import mujoco

ROOT = Path(__file__).resolve().parents[1]
SO101_XML = ROOT / "assets" / "robotstudio_so101" / "so101.xml"
GRIPPER_MESH_DIR = ROOT / "assets" / "grippers"


def _add_mat(spec: mujoco.MjSpec, name: str, rgba: list[float],
             roughness: float = 0.45, metallic: float = 0.0) -> None:
    mat = spec.add_material()
    mat.name = name
    mat.rgba = rgba
    mat.roughness = roughness
    mat.metallic = metallic


def _add_mesh(spec: mujoco.MjSpec, name: str, path: Path) -> None:
    mesh = spec.add_mesh()
    mesh.name = name
    mesh.file = str(path.resolve())


def _add_box_col(
    body: mujoco.MjsBody,
    name: str,
    pos: list[float],
    size: list[float],
    mass: float,
    friction: list[float] | None = None,
    rgba: list[float] | None = None,
) -> mujoco.MjsGeom:
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.group = 3
    g.pos = pos
    g.size = size
    g.mass = mass
    g.contype = 1
    g.conaffinity = 1
    g.condim = 4
    g.friction = friction if friction is not None else [0.85, 0.015, 0.003]
    g.solref = [0.005, 1.0]
    g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    g.rgba = rgba if rgba is not None else [0.20, 0.75, 0.35, 0.45]
    return g


def _add_vis_mesh(body: mujoco.MjsBody, name: str, mesh_name: str, mat_name: str) -> mujoco.MjsGeom:
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = mesh_name
    g.material = mat_name
    g.group = 2
    g.contype = 0
    g.conaffinity = 0
    g.density = 0.0
    g.mass = 0.0
    return g


def _strip_stock_gripper(spec: mujoco.MjSpec, keep_official_camera: bool = True) -> mujoco.MjsBody:
    """Remove stock fixed/moving jaw geometry & actuator from SO-101 `gripper` body."""
    gripper_body = spec.body("gripper")
    for child in list(gripper_body.bodies):
        if keep_official_camera and child.name == "camera_mount":
            continue
        spec.delete(child)
    for g in list(gripper_body.geoms):
        spec.delete(g)
    for s in list(gripper_body.sites):
        spec.delete(s)
    for act in list(spec.actuators):
        if act.name == "gripper":
            spec.delete(act)

    gripper_body.mass = 0.005
    gripper_body.ipos = [0.0, 0.0, -0.005]
    gripper_body.fullinertia = [1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0]
    return gripper_body


def build_so101_with_gripper(
    gripper_type: str = "cube_claw",
    include_wrist_camera: bool = True,
) -> mujoco.MjSpec:
    """Return an MjSpec for SO-ARM101 configured with Cube Claw v2 (or stock jaw)."""
    spec = mujoco.MjSpec.from_file(str(SO101_XML))
    spec.meshdir = str((SO101_XML.parent / "assets").resolve())

    if gripper_type == "stock":
        gb = spec.body("gripper")
        tcp = gb.add_site()
        tcp.name = "tool_tcp"
        tcp.pos = [0.012, -0.000218, -0.098127]
        tcp.quat = [1, 0, 1, 0]
        tcp.group = 4
        tcp.size = [0.005, 0.005, 0.005]
        tcp.rgba = [0.95, 0.25, 0.25, 0.45]
        return spec

    if gripper_type != "cube_claw":
        raise ValueError(f"Unsupported gripper_type: {gripper_type!r} (only 'cube_claw' or 'stock')")

    gripper_body = _strip_stock_gripper(spec, keep_official_camera=include_wrist_camera)

    _add_mat(spec, "pla_light_gray", [0.83, 0.85, 0.89, 1.0], roughness=0.42)
    _add_mat(spec, "servo_dark", [0.16, 0.17, 0.21, 1.0], roughness=0.38)
    _add_mat(spec, "aluminum_silver", [0.82, 0.84, 0.88, 1.0], roughness=0.25, metallic=0.85)
    _add_mat(spec, "silicone_pad", [0.14, 0.16, 0.20, 1.0], roughness=0.88)
    _add_mat(spec, "jaw_gold", [0.94, 0.72, 0.24, 1.0], roughness=0.38)
    _add_mat(spec, "jaw_amber", [0.90, 0.56, 0.14, 1.0], roughness=0.38)
    _add_mat(spec, "jaw_blue", [0.22, 0.56, 0.86, 1.0], roughness=0.38)

    # Align CAD frame (Z_cad = 0 at wrist_roll horn face; CAD +Z -> SO-101 -Z forward)
    mount = gripper_body.add_body()
    mount.name = "cube_claw_base"
    mount.pos = [0.0, 0.0, 0.0]
    mount.quat = [0.0, 1.0, 0.0, 0.0]

    mdir = GRIPPER_MESH_DIR / "cube_claw"
    _add_mesh(spec, "cc_sts_body", mdir / "sts3215_body.stl")
    _add_mesh(spec, "cc_sts_horns", mdir / "sts3215_horns.stl")
    _add_mesh(spec, "cc_base_mesh", mdir / "base.stl")
    _add_mesh(spec, "cc_master_mesh", mdir / "master_crank_sim.stl")
    _add_mesh(spec, "cc_slave_mesh", mdir / "slave_crank_sim.stl")
    _add_mesh(spec, "cc_idler_l_mesh", mdir / "idler_left_sim.stl")
    _add_mesh(spec, "cc_idler_r_mesh", mdir / "idler_right_sim.stl")
    _add_mesh(spec, "cc_jawl_mesh", mdir / "jaw_left_sim.stl")
    _add_mesh(spec, "cc_jawr_mesh", mdir / "jaw_right_sim.stl")

    _add_vis_mesh(mount, "cc_sts_body_vis", "cc_sts_body", "servo_dark")
    _add_vis_mesh(mount, "cc_sts_horns_vis", "cc_sts_horns", "aluminum_silver")
    _add_vis_mesh(mount, "cc_base_vis", "cc_base_mesh", "pla_light_gray")

    # Base + STS3215 housing collider (~47.7 g printed base + 55 g servo + hardware)
    _add_box_col(mount, "cc_base_col", [0.0, 0.0, 0.038], [0.036, 0.019, 0.022], mass=0.112)

    # Left (+X, Master geared crank) & Right (-X, Slave geared crank) 4-bar parallelogram arms
    for side, cname, cmsh, cmat, jname, jmsh, jmat, jnt_c, jnt_lvl in [
        (+1, "cube_master_crank", "cc_master_mesh", "jaw_gold",
         "cube_jaw_left", "cc_jawl_mesh", "jaw_gold", "crank_left", "jaw_left_level"),
        (-1, "cube_slave_crank", "cc_slave_mesh", "jaw_amber",
         "cube_jaw_right", "cc_jawr_mesh", "jaw_amber", "crank_right", "jaw_right_level"),
    ]:
        cb = mount.add_body()
        cb.name = cname
        cb.pos = [side * 0.0181, 0.0, 0.058]
        cj = cb.add_joint()
        cj.name = jnt_c
        cj.type = mujoco.mjtJoint.mjJNT_HINGE
        cj.axis = [0.0, float(side), 0.0]
        cj.range = [-0.14, 0.32]  # 50 mm .. 76 mm dead-parallel span
        cj.damping[0] = 0.5
        cj.armature = 0.02
        cj.frictionloss = 0.03

        cb.mass = 0.005
        cb.ipos = [0.0, 0.0, 0.015]
        cb.fullinertia = [2e-6, 2e-6, 2e-6, 0.0, 0.0, 0.0]
        _add_vis_mesh(cb, f"{cname}_vis", cmsh, cmat)

        jb = cb.add_body()
        jb.name = jname
        jb.pos = [0.0, 0.0, 0.030]
        jj = jb.add_joint()
        jj.name = jnt_lvl
        jj.type = mujoco.mjtJoint.mjJNT_HINGE
        jj.axis = [0.0, float(side), 0.0]
        jj.range = [-0.35, 0.20]
        jj.damping[0] = 0.1
        jj.armature = 0.005
        _add_vis_mesh(jb, f"{jname}_vis", jmsh, jmat)

        # Silicone/TPU grip pad visual accent in recessed 24 x 13.5 mm pocket
        sp = jb.add_geom()
        sp.name = f"{jname}_silicone_vis"
        sp.type = mujoco.mjtGeom.mjGEOM_BOX
        sp.pos = [side * 0.0102, 0.0, 0.023]
        sp.size = [0.0005, 0.012, 0.00675]
        sp.material = "silicone_pad"
        sp.group = 2
        sp.contype = 0
        sp.conaffinity = 0
        sp.mass = 0.0

        # Exact single-layer cube pad collider (14.0 mm tall Z=[104..118], 26.0 mm wide, inner X=±28.50 mm)
        _add_box_col(
            jb, f"{jname}_pad_col",
            [side * 0.01365, 0.0, 0.023], [0.00325, 0.013, 0.007],
            mass=0.006, friction=[1.45, 0.025, 0.005],
            rgba=[0.90, 0.80, 0.15, 0.55],
        )
        _add_box_col(
            jb, f"{jname}_bridge_col",
            [side * 0.009, 0.0, 0.006], [0.012, 0.018, 0.0055],
            mass=0.006, rgba=[0.95, 0.55, 0.15, 0.45],
        )

        eq_lvl = spec.add_equality()
        eq_lvl.name = f"{jname}_parallel_eq"
        eq_lvl.type = mujoco.mjtEq.mjEQ_JOINT
        eq_lvl.name1 = jnt_lvl
        eq_lvl.name2 = jnt_c
        eq_lvl.data[1] = -1.0

        ex = spec.add_exclude()
        ex.bodyname1 = mount.name
        ex.bodyname2 = jb.name

    # Outer visual parallelogram idler links (4 blue links paired front/rear on ±36.1 mm pivots)
    for side, iname, imsh, ijnt in [
        (+1, "cube_idler_left", "cc_idler_l_mesh", "idler_left_jnt"),
        (-1, "cube_idler_right", "cc_idler_r_mesh", "idler_right_jnt"),
    ]:
        ib = mount.add_body()
        ib.name = iname
        ib.pos = [side * 0.0361, 0.0, 0.058]
        ij = ib.add_joint()
        ij.name = ijnt
        ij.type = mujoco.mjtJoint.mjJNT_HINGE
        ij.axis = [0.0, float(side), 0.0]
        ij.range = [-0.16, 0.35]
        ij.damping[0] = 0.05
        ij.armature = 0.002
        ib.mass = 0.002
        ib.ipos = [0.0, 0.0, 0.015]
        ib.fullinertia = [1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0]
        _add_vis_mesh(ib, f"{iname}_vis", imsh, "jaw_blue")

        eq_i = spec.add_equality()
        eq_i.name = f"{iname}_eq"
        eq_i.type = mujoco.mjtEq.mjEQ_JOINT
        eq_i.name1 = ijnt
        eq_i.name2 = "crank_left"
        eq_i.data[1] = 1.0

    # Meshed m=2.0 Z=18 involute gear coupling: crank_right == crank_left
    eq_gear = spec.add_equality()
    eq_gear.name = "cube_gear_sync"
    eq_gear.type = mujoco.mjtEq.mjEQ_JOINT
    eq_gear.name1 = "crank_right"
    eq_gear.name2 = "crank_left"
    eq_gear.data[1] = 1.0

    # Single STS3215 servo actuator directly driving master geared crank (real 2.94 N.m stall limit)
    act = spec.add_actuator()
    act.name = "gripper"
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = "crank_left"
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = 85.0
    act.biasprm[1] = -85.0
    act.biasprm[2] = -3.0
    act.ctrllimited = True
    act.ctrlrange = [-0.14, 0.32]
    act.forcelimited = True
    act.forcerange = [-2.94, 2.94]

    # Tool TCP right at the center of the single-layer 14x26 mm cube pads (Z = 111.0 mm)
    tcp = mount.add_site()
    tcp.name = "tool_tcp"
    tcp.pos = [0.0, 0.0, 0.111]
    tcp.group = 4
    tcp.size = [0.005, 0.005, 0.005]
    tcp.rgba = [0.95, 0.25, 0.25, 0.45]

    return spec
