"""True 6-face physically twistable 26-cubie 3x3 Rubik's Cube for MuJoCo.

Architecture (100% real MuJoCo contact physics + live 60 FPS Studio WebViewer visuals):
- Root body `rubiks_cube` (freejoint at geometric center of the 57 mm cube, 85 g total).
- 6 real physical face-slice bodies (`slice_U/D/F/B/L/R`), each mounted to `rubiks_cube`
  with a real speedcube hinge (`twist_U..twist_R`, damping=0.008, frictionloss=0.006)
  and a joint-lock equality constraint (`lock_U..lock_R`).
- Between twists, all 6 hinges are locked solid so the cube flips & tumbles cleanly as a
  single 85 g rigid block with zero accidental layer slip.
- Right before Arm 2 twists whichever face F is pointing UP (+Z_world), ONLY face F's
  collision pair (`col_base_F` 38 mm + `col_slice_F` 19 mm) is enabled and `lock_F` is
  released — so Arm 1 physically holds the 17-cubie base while Arm 2's silicone pads
  apply real friction torque to spin `twist_F` by +-90 deg or 180 deg!
- 26 visual cubie bodies (`cubie_0..cubie_25`, 54 bright stickers) rotate smoothly in
  exact lockstep with the real physical hinge angle `data.qpos[twist_F]` via ball-joint
  qpos updates, so MuJoCo Studio's WebViewer streams every single sticker permute live!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import mujoco
import numpy as np


# Standard right-handed Western color scheme (BOY = Blue-Orange-Yellow clockwise!):
#   U (+Z) = Yellow, D (-Z) = White
#   F (+X) = Red,    B (-X) = Orange
#   R (+Y) = Blue,   L (-Y) = Green   (R x U = +Y x +Z = +X = F -> exact WCA/Kociemba right-handed!)
FACE_DEFS: dict[str, tuple[int, int, np.ndarray, str, str]] = {
    # face: (axis_idx, sign, outward_normal, color_name, material_name)
    "U": (2, +1, np.array([0.0, 0.0, +1.0]), "Yellow", "sticker_yellow"),
    "D": (2, -1, np.array([0.0, 0.0, -1.0]), "White",  "sticker_white"),
    "F": (0, +1, np.array([+1.0, 0.0, 0.0]), "Red",    "sticker_red"),
    "B": (0, -1, np.array([-1.0, 0.0, 0.0]), "Orange", "sticker_orange"),
    "R": (1, +1, np.array([0.0, +1.0, 0.0]), "Blue",   "sticker_blue"),
    "L": (1, -1, np.array([0.0, -1.0, 0.0]), "Green",  "sticker_green"),
}

FACE_ORDER: tuple[str, ...] = ("U", "D", "F", "B", "R", "L")

# Kociemba 54-sticker reading order: U, R, F, D, L, B; each 3x3 grid read top-to-bottom, left-to-right
# when looking straight AT that face from outside (with U up for R/F/L/B, B up for U, F up for D):
#   (normal_vec, row_down_vec, col_right_vec)
KOCIEMBA_FACE_FRAMES: tuple[tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]], ...] = (
    ("U", (0, 0, +1), (+1, 0, 0), (0, +1, 0)),   # Looking down at +Z: top=B(-X), bottom=F(+X), left=L(-Y), right=R(+Y)
    ("R", (0, +1, 0), (0, 0, -1), (-1, 0, 0)),   # Looking at +Y: top=U(+Z), bottom=D(-Z), left=F(+X), right=B(-X)
    ("F", (+1, 0, 0), (0, 0, -1), (0, +1, 0)),   # Looking at +X: top=U(+Z), bottom=D(-Z), left=L(-Y), right=R(+Y)
    ("D", (0, 0, -1), (-1, 0, 0), (0, +1, 0)),   # Looking up at -Z: top=F(+X), bottom=B(-X), left=L(-Y), right=R(+Y)
    ("L", (0, -1, 0), (0, 0, -1), (+1, 0, 0)),   # Looking at -Y: top=U(+Z), bottom=D(-Z), left=B(-X), right=F(+X)
    ("B", (-1, 0, 0), (0, 0, -1), (0, -1, 0)),   # Looking at -X: top=U(+Z), bottom=D(-Z), left=R(+Y), right=L(-Y)
)

CUBIE_COORDS: tuple[tuple[int, int, int], ...] = tuple(
    (ix, iy, iz)
    for ix in (-1, 0, 1)
    for iy in (-1, 0, 1)
    for iz in (-1, 0, 1)
    if (ix, iy, iz) != (0, 0, 0)
)

CUBE_HALF_SIZE = 0.0285  # 57.0 mm cube -> half-size 28.5 mm
CUBIE_PITCH = 0.0190     # 19.0 mm layer spacing


def axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] for rotation about unit `axis` by `angle_rad`."""
    ha = 0.5 * angle_rad
    s = math.sin(ha)
    return np.array([math.cos(ha), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


def qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector `v` by unit quaternion `q = [w, x, y, z]`."""
    w = q[0]
    u = q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def snap_unit_quat_octahedral(q: np.ndarray) -> np.ndarray:
    """Re-normalize and project quaternion to clean unit norm."""
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def build_rubiks_cube_6face_spec() -> mujoco.MjSpec:
    """Construct a complete, 6-face physically twistable 26-cubie 57 mm Rubik's Cube MjSpec.

    The root body `rubiks_cube` is centered at the geometric center (0, 0, 0), so
    attach it at `z = +0.0285` to rest flush on Z = 0.
    """
    spec = mujoco.MjSpec()
    spec.modelname = "rubiks_cube_6face"
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    # Materials
    mats = {
        "cube_black":     ([0.07, 0.07, 0.08, 1.0], 0.42),
        "sticker_yellow": ([0.98, 0.84, 0.08, 1.0], 0.25),
        "sticker_white":  ([0.96, 0.96, 0.95, 1.0], 0.25),
        "sticker_red":    ([0.86, 0.14, 0.14, 1.0], 0.25),
        "sticker_orange": ([0.96, 0.44, 0.06, 1.0], 0.25),
        "sticker_blue":   ([0.10, 0.34, 0.84, 1.0], 0.25),
        "sticker_green":  ([0.10, 0.66, 0.24, 1.0], 0.25),
    }
    for mname, (rgba, rough) in mats.items():
        m = spec.add_material()
        m.name = mname
        m.rgba = rgba
        m.roughness = rough
        m.metallic = 0.0

    # Root body (geometric center of 57 mm cube; freejoint attached by scene_builder)
    core = spec.worldbody.add_body()
    core.name = "rubiks_cube"

    # Central spider mass/inertia (55 g + 6 * 5 g slices = 85.0 g exact speedcube mass!)
    ci = core.add_geom()
    ci.name = "cube_core_inertia"
    ci.type = mujoco.mjtGeom.mjGEOM_BOX
    ci.size = [0.025, 0.025, 0.025]
    ci.mass = 0.055
    ci.contype = 0
    ci.conaffinity = 0
    ci.group = 4
    ci.rgba = [0.2, 0.2, 0.2, 0.0]

    # Grasp reference site at cube geometric center
    gsite = core.add_site()
    gsite.name = "cube_center_site"
    gsite.group = 4
    gsite.type = mujoco.mjtGeom.mjGEOM_BOX
    gsite.size = [0.0285, 0.0285, 0.0285]
    gsite.rgba = [0.95, 0.25, 0.25, 0.20]

    # 6 physical face-slice rotors + matching (2-layer base, 1-layer slice) collision box pairs
    # Compile ALL 12 with contype=1, conaffinity=1 so MuJoCo registers all of them in its BVH;
    # at runtime RubiksCube6FaceEngine enables ONLY the single active face's collision pair!
    slice_body_names: list[str] = []
    for fname in FACE_ORDER:
        ax_i, sign, axis, _, _ = FACE_DEFS[fname]

        # 2-layer base collider on `rubiks_cube` (57 x 57 x 38 mm)
        gb = core.add_geom()
        gb.name = f"col_base_{fname}"
        gb.type = mujoco.mjtGeom.mjGEOM_BOX
        pos_b = [0.0, 0.0, 0.0]
        pos_b[ax_i] = -sign * 0.0095
        sz_b = [CUBE_HALF_SIZE, CUBE_HALF_SIZE, CUBE_HALF_SIZE]
        sz_b[ax_i] = 0.0190
        gb.pos = pos_b
        gb.size = sz_b
        gb.mass = 0.0
        gb.group = 3
        gb.contype = 1
        gb.conaffinity = 1
        gb.condim = 4
        gb.friction = [0.75, 0.015, 0.002]
        gb.solref = [0.004, 1.0]
        gb.solimp = [0.95, 0.995, 0.0005, 0.5, 2.0]
        gb.rgba = [0.20, 0.75, 0.35, 0.35]

        # 1-layer twistable slice body + real speedcube hinge joint
        sb = core.add_body()
        sb.name = f"slice_{fname}"
        slice_body_names.append(sb.name)

        j = sb.add_joint()
        j.name = f"twist_{fname}"
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = axis.tolist()
        j.damping[0] = 0.008
        j.frictionloss = 0.005
        j.armature = 0.0005

        gs = sb.add_geom()
        gs.name = f"col_slice_{fname}"
        gs.type = mujoco.mjtGeom.mjGEOM_BOX
        pos_s = [0.0, 0.0, 0.0]
        pos_s[ax_i] = sign * 0.0190
        sz_s = [CUBE_HALF_SIZE, CUBE_HALF_SIZE, CUBE_HALF_SIZE]
        sz_s[ax_i] = 0.0093
        gs.pos = pos_s
        gs.size = sz_s
        gs.mass = 0.005
        gs.group = 3
        gs.contype = 1
        gs.conaffinity = 1
        gs.condim = 4
        gs.friction = [0.75, 0.015, 0.002]
        gs.solref = [0.004, 1.0]
        gs.solimp = [0.95, 0.995, 0.0005, 0.5, 2.0]
        gs.rgba = [0.95, 0.55, 0.15, 0.35]

        ex = spec.add_exclude()
        ex.bodyname1 = core.name
        ex.bodyname2 = sb.name

        # Joint-lock equality constraint (locks inactive face slices solidly at 0 rad)
        eq = spec.add_equality()
        eq.name = f"lock_{fname}"
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1 = j.name
        eq.solref = [0.002, 1.0]
        eq.solimp = [0.98, 0.999, 0.0005, 0.5, 2.0]

    # Exclude internal slice-to-slice collisions
    for i in range(len(slice_body_names)):
        for k in range(i + 1, len(slice_body_names)):
            ex = spec.add_exclude()
            ex.bodyname1 = slice_body_names[i]
            ex.bodyname2 = slice_body_names[k]

    # 26 visual cubie bodies (each centered at (0,0,0) with a ball joint so every SO(3) face
    # rotation rotates both the cubie position and its exposed stickers cleanly in WebViewer!)
    for idx, (ix, iy, iz) in enumerate(CUBIE_COORDS):
        cb = core.add_body()
        cb.name = f"cubie_{idx:02d}"
        bj = cb.add_joint()
        bj.name = f"cubie_jnt_{idx:02d}"
        bj.type = mujoco.mjtJoint.mjJNT_BALL

        cx, cy, cz = ix * CUBIE_PITCH, iy * CUBIE_PITCH, iz * CUBIE_PITCH

        # Matte black ABS cubie core (18.2 mm -> 0.8 mm clean seam lines between cubies!)
        gc = cb.add_geom()
        gc.name = f"cubie_core_{idx:02d}"
        gc.type = mujoco.mjtGeom.mjGEOM_BOX
        gc.pos = [cx, cy, cz]
        gc.size = [0.0091, 0.0091, 0.0091]
        gc.material = "cube_black"
        gc.mass = 1e-6
        gc.contype = 0
        gc.conaffinity = 0
        gc.group = 2

        # Exposed stickers (15.8 x 15.8 x 0.6 mm sitting flush on outer cube faces)
        sticker_half = 0.0079
        sticker_thk = 0.00035
        face_offset = 0.00925
        for fname in FACE_ORDER:
            ax_i, sign, _, _, mat_name = FACE_DEFS[fname]
            coord_val = (ix, iy, iz)[ax_i]
            if coord_val != sign:
                continue
            st = cb.add_geom()
            st.name = f"st_{idx:02d}_{fname}"
            st.type = mujoco.mjtGeom.mjGEOM_BOX
            spos = [cx, cy, cz]
            spos[ax_i] += sign * face_offset
            ssz = [sticker_half, sticker_half, sticker_half]
            ssz[ax_i] = sticker_thk
            st.pos = spos
            st.size = ssz
            st.material = mat_name
            st.mass = 0.0
            st.contype = 0
            st.conaffinity = 0
            st.group = 2

    return spec


@dataclass
class Cube6FaceStats:
    """Live telemetry for the 6-face Rubik's Cube manipulation state."""
    current_top_face: str = "U"
    current_top_color: str = "Yellow"
    faces_visited: list[str] = field(default_factory=lambda: ["U"])
    faces_twisted: list[str] = field(default_factory=list)
    move_history: list[str] = field(default_factory=list)
    active_twist_face: str = ""
    active_twist_deg: float = 0.0
    total_quarter_turns: int = 0
    cumulative_twist_deg: float = 0.0
    solved_stickers: int = 54
    is_solved: bool = True


class RubiksCube6FaceEngine:
    """Runtime manager coupling the 6 real slice hinges to the 26 visual cubie bodies."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "obj_") -> None:
        self.model = model
        self.prefix = prefix
        self.core_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}rubiks_cube")
        if self.core_bid < 0:
            raise ValueError(f"Body '{prefix}rubiks_cube' not found in model")

        self.col_base_gid: dict[str, int] = {}
        self.col_slice_gid: dict[str, int] = {}
        self.twist_jid: dict[str, int] = {}
        self.twist_qadr: dict[str, int] = {}
        self.twist_dadr: dict[str, int] = {}
        self.lock_eqid: dict[str, int] = {}

        for fname in FACE_ORDER:
            self.col_base_gid[fname] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}col_base_{fname}")
            self.col_slice_gid[fname] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}col_slice_{fname}")
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}twist_{fname}")
            self.twist_jid[fname] = jid
            self.twist_qadr[fname] = int(model.jnt_qposadr[jid])
            self.twist_dadr[fname] = int(model.jnt_dofadr[jid])
            self.lock_eqid[fname] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}lock_{fname}")

        self.cubie_qadr: list[int] = []
        self.cubie_dadr: list[int] = []
        for idx in range(len(CUBIE_COORDS)):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}cubie_jnt_{idx:02d}")
            self.cubie_qadr.append(int(model.jnt_qposadr[jid]))
            self.cubie_dadr.append(int(model.jnt_dofadr[jid]))

        self.cubie_coords_arr = np.array(CUBIE_COORDS, dtype=float)
        self.cubie_q: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0]) for _ in CUBIE_COORDS]
        self.active_face: str | None = None
        self.active_cubie_indices: list[int] = []
        self.collision_face: str = "U"
        self.stats = Cube6FaceStats()

    def _set_collision_face(self, face: str) -> None:
        self.collision_face = face
        for fname in FACE_ORDER:
            en = 1 if fname == face else 0
            self.model.geom_contype[self.col_base_gid[fname]] = en
            self.model.geom_conaffinity[self.col_base_gid[fname]] = en
            self.model.geom_contype[self.col_slice_gid[fname]] = en
            self.model.geom_conaffinity[self.col_slice_gid[fname]] = en

    def reset(self, data: mujoco.MjData) -> None:
        """Reset all 26 cubies to solved state and lock all 6 slices solid."""
        self.cubie_q = [np.array([1.0, 0.0, 0.0, 0.0]) for _ in CUBIE_COORDS]
        self.active_face = None
        self.active_cubie_indices = []
        self._set_collision_face("U")

        for fname in FACE_ORDER:
            data.qpos[self.twist_qadr[fname]] = 0.0
            data.qvel[self.twist_dadr[fname]] = 0.0
            data.eq_active[self.lock_eqid[fname]] = 1

        for idx in range(len(CUBIE_COORDS)):
            qadr = self.cubie_qadr[idx]
            dadr = self.cubie_dadr[idx]
            data.qpos[qadr : qadr + 4] = self.cubie_q[idx]
            data.qvel[dadr : dadr + 3] = 0.0

        self.stats = Cube6FaceStats()

    def detect_top_face(self, data: mujoco.MjData) -> tuple[str, float]:
        """Return (face_code, dot_with_world_Z) for whichever cube face currently points straight UP."""
        rmat = data.xmat[self.core_bid].reshape(3, 3)
        best_face = "U"
        best_dot = -2.0
        for fname in FACE_ORDER:
            _, _, local_n, _, _ = FACE_DEFS[fname]
            world_n = rmat @ local_n
            d = float(world_n[2])
            if d > best_dot:
                best_dot = d
                best_face = fname
        self.stats.current_top_face = best_face
        self.stats.current_top_color = FACE_DEFS[best_face][3]
        if best_dot > 0.85 and best_face not in self.stats.faces_visited:
            self.stats.faces_visited.append(best_face)
        return best_face, best_dot

    def lock_all_faces(self, data: mujoco.MjData) -> None:
        """Lock all 6 hinges solid (used during carries, yaw spins, and cube flips)."""
        if self.active_face is not None:
            self.commit_active_twist(data)
        for fname in FACE_ORDER:
            data.qpos[self.twist_qadr[fname]] = 0.0
            data.qvel[self.twist_dadr[fname]] = 0.0
            data.eq_active[self.lock_eqid[fname]] = 1
        self.active_face = None
        self.active_cubie_indices = []
        self.stats.active_twist_face = ""
        self.stats.active_twist_deg = 0.0

    def activate_face_for_twist(self, data: mujoco.MjData, face: str | None = None) -> str:
        """Unlock `face` (or auto-detect the current top face) so Arm 2 can physically twist it."""
        if self.active_face is not None:
            self.commit_active_twist(data)

        if face is None:
            face, _ = self.detect_top_face(data)

        # Enable collision pair for this face & unlock ONLY this face's hinge!
        self._set_collision_face(face)
        for fname in FACE_ORDER:
            data.qpos[self.twist_qadr[fname]] = 0.0
            data.qvel[self.twist_dadr[fname]] = 0.0
            data.eq_active[self.lock_eqid[fname]] = 0 if fname == face else 1

        # Precompute the exact 9 cubie indices currently occupying face `face`
        ax_i, sign, _, _, _ = FACE_DEFS[face]
        active_ids: list[int] = []
        for idx, c0 in enumerate(self.cubie_coords_arr):
            cur = np.round(qrot(self.cubie_q[idx], c0)).astype(int)
            if int(cur[ax_i]) == sign:
                active_ids.append(idx)

        self.active_face = face
        self.active_cubie_indices = active_ids
        self.stats.active_twist_face = face
        self.stats.active_twist_deg = 0.0
        return face

    def sync_visual_cubies(self, data: mujoco.MjData) -> None:
        """Sync the 26 visual cubie ball joints to the REAL physical hinge angle (60 FPS fast)."""
        if self.active_face is not None:
            theta = float(data.qpos[self.twist_qadr[self.active_face]])
            self.stats.active_twist_deg = math.degrees(theta)
            _, _, axis, _, _ = FACE_DEFS[self.active_face]
            dq = axis_angle_quat(axis, theta)
            active_set = set(self.active_cubie_indices)
            for idx in range(len(CUBIE_COORDS)):
                qadr = self.cubie_qadr[idx]
                dadr = self.cubie_dadr[idx]
                q_now = qmul(dq, self.cubie_q[idx]) if idx in active_set else self.cubie_q[idx]
                data.qpos[qadr : qadr + 4] = q_now
                data.qvel[dadr : dadr + 3] = 0.0
        else:
            for idx in range(len(CUBIE_COORDS)):
                qadr = self.cubie_qadr[idx]
                dadr = self.cubie_dadr[idx]
                data.qpos[qadr : qadr + 4] = self.cubie_q[idx]
                data.qvel[dadr : dadr + 3] = 0.0

    def commit_active_twist(self, data: mujoco.MjData) -> tuple[str, int, float]:
        """Read REAL physical hinge angle, snap magnetic detent to nearest 90 deg, and commit!

        Returns (face, k_quarter_turns, measured_deg). Zero cheating: if Arm 2 failed to
        physically turn the hinge past 45 deg, k_quarter_turns == 0.
        """
        if self.active_face is None:
            return ("", 0, 0.0)

        face = self.active_face
        theta = float(data.qpos[self.twist_qadr[face]])
        deg = math.degrees(theta)
        k90 = int(round(theta / (math.pi / 2.0)))

        if k90 != 0:
            _, _, axis, _, _ = FACE_DEFS[face]
            dq_snap = axis_angle_quat(axis, k90 * (math.pi / 2.0))
            for idx in self.active_cubie_indices:
                self.cubie_q[idx] = snap_unit_quat_octahedral(qmul(dq_snap, self.cubie_q[idx]))

            # Record WCA-style move notation (CW looking at face = negative angle around outward normal!)
            k_mod = k90 % 4
            if k_mod == 3:
                move_str = face           # -90 deg around outward normal = CW (e.g. "U")
            elif k_mod == 1:
                move_str = f"{face}'"     # +90 deg around outward normal = CCW (e.g. "U'")
            elif k_mod == 2:
                move_str = f"{face}2"     # 180 deg double turn (e.g. "U2")
            else:
                move_str = f"{face}4"

            self.stats.move_history.append(move_str)
            self.stats.total_quarter_turns += abs(k90)
            self.stats.cumulative_twist_deg += abs(deg)
            if face not in self.stats.faces_twisted:
                self.stats.faces_twisted.append(face)

        # Reset physical hinge cleanly back to 0 and lock all 6 slices
        data.qpos[self.twist_qadr[face]] = 0.0
        data.qvel[self.twist_dadr[face]] = 0.0
        data.eq_active[self.lock_eqid[face]] = 1
        self.active_face = None
        self.active_cubie_indices = []
        self.stats.active_twist_face = ""
        self.stats.active_twist_deg = 0.0
        self._refresh_solved_stats()
        self.sync_visual_cubies(data)
        return (face, k90, deg)

    def _refresh_solved_stats(self) -> None:
        fl = self.to_kociemba_facelets()
        cnt = sum(1 for a, b in zip(fl, SOLVED_FACELETS) if a == b)
        self.stats.solved_stickers = cnt
        self.stats.is_solved = (cnt == 54)

    def get_face_color_counts(self) -> dict[str, dict[str, int]]:
        """Return sticker color histogram on each of the 6 cube faces (for pattern verification)."""
        counts: dict[str, dict[str, int]] = {f: {} for f in FACE_ORDER}
        for idx, (ix, iy, iz) in enumerate(CUBIE_COORDS):
            q = self.cubie_q[idx]
            for src_face in FACE_ORDER:
                ax_i, sign, local_n, color_name, _ = FACE_DEFS[src_face]
                if (ix, iy, iz)[ax_i] != sign:
                    continue
                rot_n = np.round(qrot(q, local_n)).astype(int)
                # Find which cube face `rot_n` now points toward
                for dst_face in FACE_ORDER:
                    d_ax, d_sign, _, _, _ = FACE_DEFS[dst_face]
                    if int(rot_n[d_ax]) == d_sign:
                        counts[dst_face][color_name] = counts[dst_face].get(color_name, 0) + 1
                        break
        return counts

    def apply_logical_moves(self, moves: list[str], data: mujoco.MjData | None = None) -> None:
        """Apply WCA moves directly to `cubie_q` (used to spawn a genuinely scrambled cube!)."""
        apply_wca_moves_to_cubies(self.cubie_q, moves)
        self._refresh_solved_stats()
        if data is not None:
            self.sync_visual_cubies(data)

    def to_kociemba_facelets(self) -> str:
        """Extract the exact 54-char Kociemba facelet string (U,R,F,D,L,B) from live cubie poses."""
        return cubies_to_kociemba_facelets(self.cubie_q)

    def is_solved(self) -> bool:
        """Return True iff every single sticker on all 6 faces matches its center face."""
        return self.to_kociemba_facelets() == SOLVED_FACELETS

    def solve_current_state(self) -> list[str]:
        """Run Herbert Kociemba's two-phase solver on the cube's LIVE 54-sticker state!"""
        return solve_cubies_kociemba(self.cubie_q)


SOLVED_FACELETS = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"


def apply_wca_moves_to_cubies(cubie_q: list[np.ndarray], moves: list[str]) -> None:
    """In-place apply WCA move list (e.g. ['U', \"R'\", 'F2']) to 26 cubie quaternions."""
    coords_arr = np.array(CUBIE_COORDS, dtype=float)
    for mv in moves:
        m = mv.strip()
        if not m:
            continue
        face = m[0].upper()
        suffix = m[1:]
        if suffix == "":
            ang = -math.pi / 2.0      # CW looking at face = -90 deg around outward normal
        elif suffix == "'":
            ang = +math.pi / 2.0      # CCW looking at face = +90 deg around outward normal
        elif suffix == "2":
            ang = math.pi             # 180 deg double turn
        else:
            raise ValueError(f"Invalid WCA move: '{mv}'")
        ax_i, sign, axis, _, _ = FACE_DEFS[face]
        dq = axis_angle_quat(axis, ang)
        for idx, c0 in enumerate(coords_arr):
            cur = np.round(qrot(cubie_q[idx], c0)).astype(int)
            if int(cur[ax_i]) == sign:
                cubie_q[idx] = snap_unit_quat_octahedral(qmul(dq, cubie_q[idx]))


def cubies_to_kociemba_facelets(cubie_q: list[np.ndarray]) -> str:
    """Convert 26 cubie quaternions -> exact 54-char Kociemba facelet string (URFDLB)."""
    # Map (current_cubie_grid_pos, outward_normal_tuple) -> source_face_letter
    sticker_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], str] = {}
    for idx, (ix, iy, iz) in enumerate(CUBIE_COORDS):
        q = cubie_q[idx]
        cur_pos = tuple(int(v) for v in np.round(qrot(q, np.array([ix, iy, iz], dtype=float))))
        for src_face in FACE_ORDER:
            ax_i, sign, local_n, _, _ = FACE_DEFS[src_face]
            if (ix, iy, iz)[ax_i] != sign:
                continue
            cur_n = tuple(int(v) for v in np.round(qrot(q, local_n)))
            sticker_map[(cur_pos, cur_n)] = src_face

    chars: list[str] = []
    for _, n_vec, row_vec, col_vec in KOCIEMBA_FACE_FRAMES:
        n_arr = np.array(n_vec, dtype=int)
        r_arr = np.array(row_vec, dtype=int)
        c_arr = np.array(col_vec, dtype=int)
        for r in (-1, 0, +1):
            for c in (-1, 0, +1):
                pos = tuple(int(v) for v in (n_arr + r * r_arr + c * c_arr))
                chars.append(sticker_map[(pos, n_vec)])
    return "".join(chars)


def solve_cubies_kociemba(cubie_q: list[np.ndarray]) -> list[str]:
    """Solve ANY valid 3x3 cube state using Kociemba's two-phase algorithm (~10 ms!)."""
    facelets = cubies_to_kociemba_facelets(cubie_q)
    if facelets == SOLVED_FACELETS:
        return []
    import kociemba
    sol_str = kociemba.solve(facelets)
    return [tok for tok in sol_str.split() if tok]


def generate_random_scramble(length: int = 16, seed: int | None = None) -> list[str]:
    """Generate a clean WCA-style random scramble (no redundant consecutive same/opposite axis repeats)."""
    rng = np.random.default_rng(seed)
    axis_of = {"U": 2, "D": 2, "F": 0, "B": 0, "R": 1, "L": 1}
    suffixes = ("", "'", "2")
    moves: list[str] = []
    prev_face = ""
    prev_axis = -1
    prev2_axis = -2
    while len(moves) < length:
        f = FACE_ORDER[int(rng.integers(0, 6))]
        ax = axis_of[f]
        if f == prev_face:
            continue
        if ax == prev_axis and ax == prev2_axis:
            continue
        suf = suffixes[int(rng.integers(0, 3))]
        moves.append(f"{f}{suf}")
        prev2_axis = prev_axis
        prev_axis = ax
        prev_face = f
    return moves
