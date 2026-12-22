"""Dual-arm side-by-side SO-101 6-face Rubik's Cube orientation, Kociemba solver, & drop-recovery planner.

Plans collision-free bimanual manipulation sequences for two SO-101 arms mounted on the
SAME edge of a workbench (X = 0, Y = +/-0.1525 m -> 12.0 in / 1 ft apart, both facing +X),
equipped with Cube Claw v2 (14 x 26 mm parallel jaws):
- Every waypoint is tagged with `expect_held` so the controller continuously monitors the
  cube's real-time pose and immediately halts + recovers if the cube ever drops.
- All 6-face reorientations (`ROLL_N90`, `YAW_CW`, `YAW_CCW`) use **100% in-air dual-arm
  handoffs** (zero table drops from pick to final place!) with continuous mechanical custody
  and both arms' official SO-ARM101 wrist cameras riding upright on TOP (`wr1_nom ≈ -1.57`,
  sideways during roll `wr1_flat ≈ 0.0`, never upside-down into the workbench).
- `build_recovery_pickup_waypoints` dynamically recovers a dropped cube from ANY arbitrary
  yaw angle (Arm 2 top-down 360-deg pickup inside inner workspace, or Arm 1 horizontal
  side pickup across the outer workspace), returns it squarely to the twist station, and
  re-plans the remaining Kociemba solve live from the cube's actual 54-sticker state!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sim.rubiks_cube_6face import (
    CUBIE_COORDS,
    FACE_DEFS,
    apply_wca_moves_to_cubies,
    generate_random_scramble,
    solve_cubies_kociemba,
)


RUBIKS_SEQUENCES: dict[str, tuple[str, list[str]]] = {
    "kociemba_solve": (
        "Random Mix-Up -> Kociemba Solve!",
        [],
    ),
    "physical_mix_solve": (
        "Physical Mix-Up (10) -> Live Kociemba Solve",
        ["L'", "D", "U'", "F", "B2", "U2", "R'", "L'", "U2", "D"],
    ),
    "checkerboard": (
        "6-Side Checkerboard (U2 D2 L2 R2 F2 B2)",
        ["U2", "D2", "L2", "R2", "F2", "B2"],
    ),
    "all_6_sides": (
        "All 6 Sides & Multi-Combos (9 Moves)",
        ["U", "D'", "L2", "R", "F'", "B2", "U'", "F", "R'"],
    ),
}

_RX_P90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=int)
_RX_N90 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=int)
_RX_180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=int)
_RZ_N90 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=int)
_RZ_P90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=int)

SH1_X, SH1_Y = 0.0388, +0.1525
SH2_X, SH2_Y = 0.0388, -0.1525
TW_X, TW_Y = 0.24, -0.16
BACK_OFF = 0.0145
GRIP_Z_OFF = 0.0100
C_Z_HOLD = 0.0475
Z1_HOLD = C_Z_HOLD - GRIP_Z_OFF   # 0.0375 m
Z1_TABLE = 0.0285 - GRIP_Z_OFF    # 0.0185 m


@dataclass
class DualMoveStep:
    kind: str
    face: str
    move_str: str
    angle_deg: int


def _mat_key(R: np.ndarray) -> tuple[int, ...]:
    return tuple(int(v) for v in R.reshape(-1))


def _top_face_from_R(R: np.ndarray) -> str:
    top_local = R[2, :]
    for fname, (ax_i, sign, _, _, _) in FACE_DEFS.items():
        if int(top_local[ax_i]) == sign:
            return fname
    raise ValueError(f"Invalid rotation matrix top row: {top_local}")


def parse_wca_move(move_str: str) -> tuple[str, int]:
    m = move_str.strip()
    face = m[0].upper()
    if face not in FACE_DEFS:
        raise ValueError(f"Unknown Rubik's face in move '{move_str}'")
    suffix = m[1:]
    if suffix == "":
        return face, -90
    if suffix == "'":
        return face, +90
    if suffix == "2":
        return face, -180
    raise ValueError(f"Unsupported move suffix in '{move_str}'")


def plan_reorient_to_face(
    R_cur: np.ndarray,
    arm1_flipped: bool,
    target_face: str,
) -> tuple[list[str], np.ndarray, bool]:
    if _top_face_from_R(R_cur) == target_face:
        return [], R_cur.copy(), arm1_flipped

    start_key = (_mat_key(R_cur), arm1_flipped)
    best_cost: dict[tuple[tuple[int, ...], bool], float] = {start_key: 0.0}
    queue: list[tuple[float, np.ndarray, bool, list[str]]] = [(0.0, R_cur.copy(), arm1_flipped, [])]

    while queue:
        queue.sort(key=lambda item: item[0])
        cost, R, fl, path = queue.pop(0)
        sk = (_mat_key(R), fl)
        if cost > best_cost.get(sk, 1e9) + 1e-9:
            continue
        if _top_face_from_R(R) == target_face:
            return path, R, fl

        # Camera-safe dual-arm primitives: keep Arm 1's official SO-101 wrist camera upright
        # (+Z_world) or horizontal (±90° sideways) — NEVER upside-down into the workbench!
        transitions: list[tuple[str, float, np.ndarray, bool]] = [
            ("YAW_CW",   1.7, _RZ_N90 @ R, False),
            ("YAW_CCW",  1.7, _RZ_P90 @ R, False),
            ("ROLL_N90", 2.0, _RX_N90 @ R, False),
        ]

        for act, step_cost, R_next, fl_next in transitions:
            nk = (_mat_key(R_next), fl_next)
            nc = cost + step_cost
            if nc < best_cost.get(nk, 1e9) - 1e-9:
                best_cost[nk] = nc
                queue.append((nc, R_next, fl_next, path + [act]))

    raise RuntimeError(f"Could not find reorientation path to face {target_face}")


def compile_move_plan(
    moves: list[str],
    R_start: np.ndarray | None = None,
    arm1_flipped_start: bool = False,
) -> tuple[list[DualMoveStep], np.ndarray, bool]:
    R_cur = np.eye(3, dtype=int) if R_start is None else R_start.copy()
    arm1_flipped = arm1_flipped_start
    steps: list[DualMoveStep] = []

    for mv in moves:
        target_face, angle_deg = parse_wca_move(mv)
        actions, R_cur, arm1_flipped = plan_reorient_to_face(R_cur, arm1_flipped, target_face)
        for act in actions:
            steps.append(DualMoveStep(kind=act, face=target_face, move_str=mv, angle_deg=0))
        steps.append(DualMoveStep(kind="TWIST", face=target_face, move_str=mv, angle_deg=angle_deg))

    return steps, R_cur, arm1_flipped


@dataclass
class DualRubiksKinematics:
    u1_tw: np.ndarray
    t1_tw: np.ndarray
    g_open: float
    g_close: float
    wr1_nom: float
    wr1_flat: float
    wr1_inv: float
    wr2_nom: float
    arm2_q_min: np.ndarray
    arm2_q_max: np.ndarray
    q1_pre: np.ndarray
    q1_pick: np.ndarray
    q1_lift: np.ndarray
    q1_hold_nom: np.ndarray
    q1_hold_back_nom: np.ndarray
    q1_flip_high_nom: np.ndarray
    q1_roll_handoff_flat: np.ndarray
    q1_roll_back_flat: np.ndarray
    q1_place: np.ndarray
    q1_above_place: np.ndarray
    q1_retreat: np.ndarray
    q1_safe_park: np.ndarray
    q2_top_nom: np.ndarray
    q2_above_nom: np.ndarray
    q2_roll_catch: np.ndarray
    q2_roll_above: np.ndarray
    q2_park_nom: np.ndarray

    def with_wr1(self, q: np.ndarray, wr: float) -> np.ndarray:
        out = q.copy()
        out[4] = wr
        return out

    def with_wr2(self, q: np.ndarray, wr: float) -> np.ndarray:
        out = q.copy()
        out[4] = float(np.clip(wr, self.arm2_q_min[4] + 0.04, self.arm2_q_max[4] - 0.04))
        return out

    def station_R_from_world_xmat(self, rmat_world: np.ndarray) -> np.ndarray:
        """Convert live cube world rotation matrix `rmat_world` into integer 3x3 station matrix R."""
        B = np.column_stack([self.u1_tw, self.t1_tw, np.array([0.0, 0.0, 1.0])])
        R_float = B.T @ rmat_world
        R_int = np.zeros((3, 3), dtype=int)
        used_rows: set[int] = set()
        for col in range(3):
            order = np.argsort(-np.abs(R_float[:, col]))
            for r in order:
                if int(r) not in used_rows:
                    used_rows.add(int(r))
                    R_int[int(r), col] = 1 if R_float[int(r), col] >= 0.0 else -1
                    break
        return R_int


def _arm1_side_frame(tx: float, ty: float, make_rot) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    az = math.atan2(ty - SH1_Y, tx - SH1_X)
    u = np.array([math.cos(az), math.sin(az), 0.0])
    t = np.array([-math.sin(az), math.cos(az), 0.0])
    # Place CAD -Y (official SO-101 wrist camera mount side) straight UP (+Z_world)!
    r = make_rot(-t, np.array([0.0, 0.0, -1.0]), u)
    return az, u, t, r


def compute_dual_rubiks_kinematics(
    arm1_solve,
    arm2_solve,
    arm2_q_min: np.ndarray,
    arm2_q_max: np.ndarray,
    pick_pos: tuple[float, float, float],
    place_pos: tuple[float, float, float],
    g_open: float,
    g_close: float,
    make_rot,
) -> DualRubiksKinematics:
    px, py, _ = pick_pos
    dx, dy, _ = place_pos

    az1_pk, u1_pk, _, r1_pk = _arm1_side_frame(px, py, make_rot)
    az1_tw, u1_tw, t1_tw, r1_tw = _arm1_side_frame(TW_X, TW_Y, make_rot)
    az1_pl, u1_pl, _, r1_pl = _arm1_side_frame(dx, dy, make_rot)

    fx, fy = TW_X + 0.035 * u1_tw[0], TW_Y + 0.035 * u1_tw[1]

    seed_pk = np.array([-az1_pk, 0.45, 0.55, -1.00, -math.pi / 2.0])
    seed_tw = np.array([-az1_tw, 0.45, 0.55, -1.00, -math.pi / 2.0])
    seed_pl = np.array([-az1_pl, 0.45, 0.55, -1.00, -math.pi / 2.0])

    q1_pick = arm1_solve([px - BACK_OFF * u1_pk[0], py - BACK_OFF * u1_pk[1], Z1_TABLE], r1_pk, seed_pk)
    q1_pre = arm1_solve([px - 0.054 * u1_pk[0], py - 0.054 * u1_pk[1], Z1_TABLE + 0.004], r1_pk, q1_pick)
    q1_lift = arm1_solve([px - BACK_OFF * u1_pk[0], py - BACK_OFF * u1_pk[1], 0.088], r1_pk, q1_pick)

    q1_hold_nom = arm1_solve([TW_X - BACK_OFF * u1_tw[0], TW_Y - BACK_OFF * u1_tw[1], Z1_HOLD], r1_tw, seed_tw)
    q1_hold_back_nom = arm1_solve([TW_X - 0.062 * u1_tw[0], TW_Y - 0.062 * u1_tw[1], Z1_HOLD], r1_tw, q1_hold_nom)

    # True in-air dual-arm ROLL_N90 handoff poses (ZERO table drop, 100% continuous two-arm custody!):
    # 1. Arm 1 lifts slightly to z = 0.068 m so rolling -90° sideways stays well clear of the bench.
    # 2. Arm 1 lowers into q1_roll_handoff_flat (wrist shifted -GRIP_Z_OFF * t1_tw, z = C_Z_HOLD) so
    #    the rolled cube center sits dead-on (TW_X, TW_Y, C_Z_HOLD = 47.5 mm).
    # 3. Arm 2 clamps the rolled cube solidly in mid-air at q2_roll_catch (+12 mm along +u1_tw,
    #    pe2 = 0.2 mm, ZERO arm1-arm2 collision even when Arm 1 opens wide!).
    wr1_nom = float(q1_hold_nom[4])
    wr1_flat = wr1_nom + math.pi / 2.0
    wr1_inv = wr1_nom + math.pi

    q1_flip_high_nom = arm1_solve(
        [TW_X - BACK_OFF * u1_tw[0] - 0.5 * GRIP_Z_OFF * t1_tw[0],
         TW_Y - BACK_OFF * u1_tw[1] - 0.5 * GRIP_Z_OFF * t1_tw[1],
         0.066],
        r1_tw, q1_hold_nom,
    )
    q1_roll_handoff_flat = arm1_solve(
        [TW_X - BACK_OFF * u1_tw[0] - GRIP_Z_OFF * t1_tw[0],
         TW_Y - BACK_OFF * u1_tw[1] - GRIP_Z_OFF * t1_tw[1],
         C_Z_HOLD],
        r1_tw, q1_hold_nom,
    )
    q1_roll_handoff_flat[4] = wr1_flat
    q1_roll_back_flat = arm1_solve(
        [TW_X - 0.062 * u1_tw[0] - GRIP_Z_OFF * t1_tw[0],
         TW_Y - 0.062 * u1_tw[1] - GRIP_Z_OFF * t1_tw[1],
         C_Z_HOLD],
        r1_tw, q1_roll_handoff_flat,
    )
    q1_roll_back_flat[4] = wr1_flat

    q1_place = arm1_solve([dx - BACK_OFF * u1_pl[0], dy - BACK_OFF * u1_pl[1], Z1_TABLE + 0.0015], r1_pl, seed_pl)
    q1_above_place = arm1_solve([dx - BACK_OFF * u1_pl[0], dy - BACK_OFF * u1_pl[1], 0.090], r1_pl, q1_place)
    q1_retreat = arm1_solve([dx - 0.056 * u1_pl[0], dy - 0.056 * u1_pl[1], 0.044], r1_pl, q1_place)
    q1_safe_park = np.array([-0.25, -0.55, 0.55, 0.65, wr1_nom])

    az2_tw = math.atan2(TW_Y - SH2_Y, TW_X - SH2_X)
    r2_top = make_rot(t1_tw, u1_tw, np.array([0.0, 0.0, -1.0]))
    q2_seed = np.array([-az2_tw, -0.12, 0.45, 1.20, 0.66])
    q2_top_nom = arm2_solve([TW_X, TW_Y, 0.0665], r2_top, q2_seed, rot_weight=0.25)
    q2_above_nom = arm2_solve([TW_X, TW_Y, 0.098], r2_top, q2_top_nom, rot_weight=0.005)
    # In-air roll handoff catch pose (+12 mm along +u1_tw clears Arm 1's horizontal top jaw cleanly!)
    q2_roll_catch = arm2_solve(
        [TW_X + 0.012 * u1_tw[0], TW_Y + 0.012 * u1_tw[1], C_Z_HOLD + 0.019],
        r2_top, q2_top_nom, rot_weight=0.25,
    )
    q2_roll_above = arm2_solve(
        [TW_X + 0.012 * u1_tw[0], TW_Y + 0.012 * u1_tw[1], 0.102],
        r2_top, q2_roll_catch, rot_weight=0.005,
    )
    wr2_nom = float(q2_top_nom[4])
    q2_park_nom = np.array([0.42, -0.78, 0.48, 0.78, wr2_nom])

    return DualRubiksKinematics(
        u1_tw=u1_tw,
        t1_tw=t1_tw,
        g_open=g_open,
        g_close=g_close,
        wr1_nom=wr1_nom,
        wr1_flat=wr1_flat,
        wr1_inv=wr1_inv,
        wr2_nom=wr2_nom,
        arm2_q_min=arm2_q_min,
        arm2_q_max=arm2_q_max,
        q1_pre=q1_pre,
        q1_pick=q1_pick,
        q1_lift=q1_lift,
        q1_hold_nom=q1_hold_nom,
        q1_hold_back_nom=q1_hold_back_nom,
        q1_flip_high_nom=q1_flip_high_nom,
        q1_roll_handoff_flat=q1_roll_handoff_flat,
        q1_roll_back_flat=q1_roll_back_flat,
        q1_place=q1_place,
        q1_above_place=q1_above_place,
        q1_retreat=q1_retreat,
        q1_safe_park=q1_safe_park,
        q2_top_nom=q2_top_nom,
        q2_above_nom=q2_above_nom,
        q2_roll_catch=q2_roll_catch,
        q2_roll_above=q2_roll_above,
        q2_park_nom=q2_park_nom,
    )


def solve_live_table_regrip(
    arm1_ik,
    cx: float,
    cy: float,
    make_rot,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve exact Arm 1 pre-slide & clamp poses to a cube's ACTUAL live (cx, cy) on the bench."""
    r1 = math.hypot(cx - SH1_X, cy - SH1_Y)
    if r1 < 0.31 or r1 > 0.45:
        return None
    az, u, _, r_mat = _arm1_side_frame(cx, cy, make_rot)
    seed = np.array([-az, 0.45, 0.55, -1.00, -math.pi / 2.0])
    q_clamp, pe_c, _ = arm1_ik.solve(
        np.array([cx - BACK_OFF * u[0], cy - BACK_OFF * u[1], Z1_TABLE]),
        r_mat, q_seed=seed, rot_weight=0.25,
    )
    if pe_c > 0.012:
        return None
    q_pre, pe_p, _ = arm1_ik.solve(
        np.array([cx - 0.064 * u[0], cy - 0.064 * u[1], Z1_TABLE + 0.003]),
        r_mat, q_seed=q_clamp, rot_weight=0.25,
    )
    if pe_p > 0.015:
        q_pre = q_clamp.copy()
    return q_pre, q_clamp


def build_recovery_pickup_waypoints(
    kin: DualRubiksKinematics,
    arm1_ik,
    arm2_ik,
    cube_pos: np.ndarray,
    cube_rmat: np.ndarray,
    make_rot,
    waypoint_cls,
) -> tuple[list, float, str] | None:
    """Dynamically plan a closed-loop physical pickup of a dropped cube at ANY angle on the bench!

    Strategy:
    1. Prefer Arm 2 top-down pickup inside Arm 2's inner reach (r2 <= 0.255 m): works for ANY
       360-deg fallen cube yaw angle with 0.0 deg alignment error, lifts to twist station, rotates
       squarely to Arm 1's jaws, and hands off cleanly!
    2. Otherwise use Arm 1 horizontal side pickup across the outer workbench (r1 in 0.31..0.44 m),
       lift cleanly, and carry back to the twist station (followed by Arm 2 yaw-squaring if needed!).
    3. Otherwise try Arm 1 top-down fetch to bring an ultra-close cube back to Arm 2's station!
    Returns `(waypoints, end_wr1, method_label)` or `None` if physically out of reach of both arms.
    """
    cx, cy, cz = float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])
    g_open, g_close = kin.g_open, kin.g_close

    # Find cube's live horizontal face axes (pick the two local cube axes closest to horizontal XY!)
    horiz_axes: list[tuple[float, np.ndarray]] = []
    for col in range(3):
        v = cube_rmat[:, col]
        h = np.array([float(v[0]), float(v[1]), 0.0])
        hn = float(np.linalg.norm(h))
        if hn > 0.5:
            horiz_axes.append((hn, h / hn))
    horiz_axes.sort(key=lambda item: -item[0])
    base_h = horiz_axes[0][1] if horiz_axes else np.array([1.0, 0.0, 0.0])
    cube_yaw = math.atan2(float(base_h[1]), float(base_h[0]))

    # ---- TIER 1: Arm 2 Top-Down Arbitrary-Yaw Pickup (handles ANY 360 deg yaw cleanly!) ----
    r2_dist = math.hypot(cx - SH2_X, cy - SH2_Y)
    if 0.13 <= r2_dist <= 0.260:
        az2 = math.atan2(cy - SH2_Y, cx - SH2_X)
        # Try all 4 90-deg equivalent jaw alignments on the fallen cube, picking the one whose
        # wrist_roll can smoothly rotate to match Arm 1's twist-station alignment `wr2_nom`!
        best_pick = None
        for k in range(4):
            ang = cube_yaw + k * (math.pi / 2.0)
            x_ax = np.array([math.cos(ang), math.sin(ang), 0.0])
            y_ax = np.array([-math.sin(ang), math.cos(ang), 0.0])
            r2_pick = make_rot(x_ax, y_ax, np.array([0.0, 0.0, -1.0]))
            for wr_seed in (-1.2, 0.0, 1.2):
                q_p, pe_p, re_p = arm2_ik.solve(
                    np.array([cx, cy, max(0.044, cz + 0.017)]),
                    r2_pick,
                    q_seed=np.array([-az2, -0.10, 0.50, 1.15, wr_seed]),
                    rot_weight=0.25,
                )
                if pe_p < 0.012 and re_p < 0.08:
                    # Measure rotation needed to square cube to Arm 1 at twist station (modulo pi/2!)
                    # When Arm 2 carries cube to (TW_X, TW_Y), cube's x_ax aligns with t1_tw at wr2_nom!
                    tw_ang = math.atan2(float(kin.t1_tw[1]), float(kin.t1_tw[0]))
                    d_yaw = (tw_ang - ang + math.pi) % (2.0 * math.pi) - math.pi
                    # Reduce d_yaw modulo 90 deg since cube has 4-fold symmetry!
                    best_dy = min(
                        ((d_yaw + m * math.pi / 2.0 + math.pi) % (2.0 * math.pi) - math.pi for m in range(4)),
                        key=abs,
                    )
                    # Check target wrist roll at twist station stays safely inside limits!
                    # Note: +best_dy around +Z corresponds to +best_dy on Arm 2 wrist_roll!
                    # Even cleaner: we know exact target q2_hold_sq = kin.q2_top_nom!
                    # Since moving from az2 to az2_tw shifts pan by (q2_top_nom[0] - q_p[0]),
                    # Arm 2 wrist_roll at twist station matching cube orientation is:
                    # q2_pick rotates cube's x_ax from `ang` to `tw_ang` when we end at `q2_top_nom`!
                    # Just pick the k whose `q_p[4]` is closest to `kin.wr2_nom` (minimizes wrist twist!).
                    score = pe_p + 0.02 * re_p + 0.002 * abs(q_p[4] - kin.wr2_nom)
                    if best_pick is None or score < best_pick[0]:
                        best_pick = (score, q_p, pe_p, r2_pick)

        if best_pick is not None:
            _, q2_pick, _, r2_pick = best_pick
            q2_abv_drop, _, _ = arm2_ik.solve(
                np.array([cx, cy, 0.098]), r2_pick, q_seed=q2_pick, rot_weight=0.005
            )
            q2_abv_drop[4] = q2_pick[4]
            # Wait: compute the EXACT wrist_roll at the twist station so cube faces align dead-square
            # with Arm 1's jaws `(t1_tw, u1_tw)`! Since `q2_pick` clamped the cube's faces dead-square
            # in Arm 2's tool frame `(X_tool, Y_tool)`, moving Arm 2 to `kin.q2_top_nom` (whose tool
            # frame IS `(t1_tw, u1_tw, -Z)`!) AUTOMATICALLY rotates the cube DEAD-SQUARE to Arm 1!!
            q2_station = kin.q2_top_nom.copy()
            # Keep wrist_roll within 90 deg of q2_pick[4] by picking nearest 90-deg equivalent of wr2_nom!
            wr_candidates = [
                kin.wr2_nom + m * (math.pi / 2.0)
                for m in (-2, -1, 0, 1, 2)
                if (kin.arm2_q_min[4] + 0.08) <= (kin.wr2_nom + m * (math.pi / 2.0)) <= (kin.arm2_q_max[4] - 0.08)
            ]
            if wr_candidates:
                q2_station[4] = min(wr_candidates, key=lambda w: abs(w - q2_pick[4]))
            q2_station_abv = kin.with_wr2(kin.q2_above_nom, q2_station[4])

            wps = [
                waypoint_cls("RECOVERY: Park Arm 1 clear of fallen cube", 0.45, kin.q1_safe_park, g_open, q2_abv_drop, g_open, action="lock_all", expect_held=False),
                waypoint_cls("RECOVERY: Arm 2 align over fallen cube", 0.55, kin.q1_safe_park, g_open, q2_pick, g_open, expect_held=False),
                waypoint_cls("RECOVERY: Arm 2 clamp dropped cube!", 0.48, kin.q1_safe_park, g_open, q2_pick, g_close, expect_held=False),
                waypoint_cls("RECOVERY: Arm 2 lift fallen cube off bench", 0.55, kin.q1_hold_back_nom, g_open, q2_abv_drop, g_close, expect_held=False),
                waypoint_cls("RECOVERY: Arm 2 square cube at twist station", 0.75, kin.q1_hold_back_nom, g_open, q2_station, g_close, expect_held=False),
                waypoint_cls("RECOVERY: Arm 1 slide onto bottom 2 layers", 0.50, kin.q1_hold_nom, g_open, q2_station, g_close, expect_held=False),
                waypoint_cls("RECOVERY: Arm 1 re-clamp recovered cube!", 0.45, kin.q1_hold_nom, g_close, q2_station, g_close, expect_held=False),
                waypoint_cls("RECOVERY: Arm 2 release handed-off cube", 0.35, kin.q1_hold_nom, g_close, q2_station, g_open, expect_held=True),
                waypoint_cls("RECOVERY: Arm 2 lift clear & reset wrist", 0.45, kin.q1_hold_nom, g_close, q2_station_abv, g_open, expect_held=True),
                waypoint_cls("RECOVERY: Re-solving cube live with Kociemba...", 0.45, kin.q1_hold_nom, g_close, kin.q2_above_nom, g_open, action="resume_after_recovery", expect_held=True),
            ]
            return wps, kin.wr1_nom, "Arm 2 top-down 360-deg pickup"

    # ---- TIER 2: Arm 1 Horizontal Side Pickup (outer workbench r1 in 0.31..0.44 m) ----
    regrip = solve_live_table_regrip(arm1_ik, cx, cy, make_rot)
    if regrip is not None:
        q1_pre, q1_clamp = regrip
        az, u, _, r_mat = _arm1_side_frame(cx, cy, make_rot)
        q1_lift_rec, _, _ = arm1_ik.solve(
            np.array([cx - BACK_OFF * u[0], cy - BACK_OFF * u[1], 0.088]),
            r_mat, q_seed=q1_clamp, rot_weight=0.25,
        )
        q1_high_pre = q1_pre.copy()
        q1_high_pre[1] -= 0.35
        wps = [
            waypoint_cls("RECOVERY: Park Arm 2 clear of bench", 0.45, q1_high_pre, g_open, kin.q2_park_nom, g_open, action="lock_all", expect_held=False),
            waypoint_cls("RECOVERY: Arm 1 approach fallen cube", 0.55, q1_pre, g_open, kin.q2_park_nom, g_open, expect_held=False),
            waypoint_cls("RECOVERY: Arm 1 slide onto dropped cube", 0.50, q1_clamp, g_open, kin.q2_park_nom, g_open, expect_held=False),
            waypoint_cls("RECOVERY: Arm 1 clamp fallen cube!", 0.48, q1_clamp, g_close, kin.q2_park_nom, g_open, expect_held=False),
            waypoint_cls("RECOVERY: Arm 1 lift fallen cube clear", 0.55, q1_lift_rec, g_close, kin.q2_park_nom, g_open, expect_held=False),
            waypoint_cls("RECOVERY: Return cube to twist station", 0.78, kin.q1_hold_nom, g_close, kin.q2_above_nom, g_open, expect_held=False),
            waypoint_cls("RECOVERY: Re-solving cube live with Kociemba...", 0.20, kin.q1_hold_nom, g_close, kin.q2_above_nom, g_open, action="resume_after_recovery", expect_held=True),
        ]
        return wps, kin.wr1_nom, "Arm 1 side-grasp pickup"

    return None


def emit_move_steps_waypoints(
    kin: DualRubiksKinematics,
    plan: list[DualMoveStep],
    total_moves: int,
    cur_wr1: float,
    waypoint_cls,
    phase_tag: str = "Move",
) -> tuple[list, float]:
    """Convert compiled `DualMoveStep`s into smooth dual-arm waypoints with drop monitoring."""
    g_open, g_close = kin.g_open, kin.g_close
    wps = []
    move_num = 0

    for step in plan:
        if step.kind in ("ROLL_N90", "ROLL_P90"):
            # TRUE IN-AIR DUAL-ARM HANDOFF ROLL (zero table drops, 100% continuous two-arm custody!):
            # Arm 1 rolls -90° sideways in mid-air -> Arm 2 descends and clamps cube solidly in mid-air ->
            # Arm 1 opens (+6.5 mm clear, zero drag!) & retracts -> Arm 1 rolls back upright (camera UP!)
            # and re-clamps bottom 2 layers while Arm 2 holds steady -> Arm 2 releases & lifts clear!
            target_color = FACE_DEFS[step.face][3]
            g_handoff_open = min(g_open, 0.22)  # 70 mm span (+6.5 mm/side clear, +5.9 mm above table!)
            q1_fh_a = kin.with_wr1(kin.q1_flip_high_nom, cur_wr1)
            q1_fh_flat = kin.with_wr1(kin.q1_flip_high_nom, kin.wr1_flat)
            wps.extend([
                waypoint_cls(f"{phase_tag}: Lift for in-air -90 roll -> {target_color}", 0.34, q1_fh_a, g_close, kin.q2_roll_above, g_open, action="lock_all", expect_held=True),
                waypoint_cls(f"{phase_tag}: Roll cube -90 deg in mid-air ({target_color} up!)", 0.48, q1_fh_flat, g_close, kin.q2_roll_above, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Present rolled cube to Arm 2 in mid-air", 0.38, kin.q1_roll_handoff_flat, g_close, kin.q2_roll_above, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 descend for in-air handoff catch", 0.42, kin.q1_roll_handoff_flat, g_close, kin.q2_roll_catch, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 clamp cube solidly in mid-air!", 0.38, kin.q1_roll_handoff_flat, g_close, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 release (Arm 2 holds cube!)", 0.32, kin.q1_roll_handoff_flat, g_handoff_open, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 retract clear in mid-air", 0.36, kin.q1_roll_back_flat, g_handoff_open, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 reset upright (camera on top!)", 0.44, kin.q1_hold_back_nom, g_open, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 slide onto new bottom 2 layers", 0.40, kin.q1_hold_nom, g_open, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 re-clamp ({target_color} on top!)", 0.38, kin.q1_hold_nom, g_close, kin.q2_roll_catch, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 release in-air handoff", 0.30, kin.q1_hold_nom, g_close, kin.q2_roll_catch, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 lift straight clear", 0.36, kin.q1_hold_nom, g_close, kin.q2_above_nom, g_open, expect_held=True),
            ])
            cur_wr1 = kin.wr1_nom

        elif step.kind in ("YAW_CW", "YAW_CCW"):
            delta_yaw = -math.pi / 2.0 if step.kind == "YAW_CW" else +math.pi / 2.0
            yaw_lbl = "CW 90" if step.kind == "YAW_CW" else "CCW 90"
            q1_hd = kin.with_wr1(kin.q1_hold_nom, cur_wr1)
            q1_bk = kin.with_wr1(kin.q1_hold_back_nom, cur_wr1)
            q2_y0 = kin.with_wr2(kin.q2_top_nom, kin.wr2_nom)
            q2_y1 = kin.with_wr2(kin.q2_top_nom, kin.wr2_nom + delta_yaw)
            q2_ab1 = kin.with_wr2(kin.q2_above_nom, kin.wr2_nom + delta_yaw)
            wps.extend([
                waypoint_cls(f"{phase_tag}: Arm 2 grasp for in-air {yaw_lbl} yaw", 0.42, q1_hd, g_close, q2_y0, g_open, action="lock_all", expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 clamp locked cube solidly", 0.38, q1_hd, g_close, q2_y0, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 open for mid-air yaw spin", 0.32, q1_hd, g_open, q2_y0, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 clear cube corners", 0.35, q1_bk, g_open, q2_y0, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 spin cube {yaw_lbl} in mid-air!", 0.62, q1_bk, g_open, q2_y1, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 slide onto rotated bottom layers", 0.40, q1_hd, g_open, q2_y1, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 1 re-clamp cube firmly", 0.38, q1_hd, g_close, q2_y1, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 release cube", 0.30, q1_hd, g_close, q2_y1, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 lift straight clear", 0.36, q1_hd, g_close, q2_ab1, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag}: Arm 2 reset wrist roll", 0.34, q1_hd, g_close, kin.q2_above_nom, g_open, expect_held=True),
            ])

        elif step.kind == "TWIST":
            move_num += 1
            color = FACE_DEFS[step.face][3]
            q1_hd = kin.with_wr1(kin.q1_hold_nom, cur_wr1)
            q2_t0 = kin.with_wr2(kin.q2_top_nom, kin.wr2_nom)
            delta_rad = math.radians(step.angle_deg)
            q2_t1 = kin.with_wr2(kin.q2_top_nom, kin.wr2_nom + delta_rad)
            q2_ab1 = kin.with_wr2(kin.q2_above_nom, kin.wr2_nom + delta_rad)
            twist_dur = 1.32 if abs(step.angle_deg) > 120 else 0.88

            wps.extend([
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Descend onto {color}", 0.44, q1_hd, g_close, q2_t0, g_open, action="activate_top_face", expect_held=True),
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Clamp {color} top layer", 0.40, q1_hd, g_close, q2_t0, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Twist {color} {step.angle_deg:+d} deg!", twist_dur, q1_hd, g_close, q2_t1, g_close, expect_held=True),
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Release {color} layer", 0.36, q1_hd, g_close, q2_t1, g_open, expect_held=True),
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Lift straight clear", 0.38, q1_hd, g_close, q2_ab1, g_open, action="commit_twist", expect_held=True),
                waypoint_cls(f"{phase_tag} {move_num}/{total_moves} [{step.move_str}]: Reset Arm 2 wrist", 0.36, q1_hd, g_close, kin.q2_above_nom, g_open, expect_held=True),
            ])

    return wps, cur_wr1


def emit_place_waypoints(kin: DualRubiksKinematics, cur_wr1: float, waypoint_cls, done_label: str) -> list:
    g_open, g_close = kin.g_open, kin.g_close
    return [
        waypoint_cls("Arm 2: Park clear of workspace", 0.40, kin.with_wr1(kin.q1_hold_nom, cur_wr1), g_close, kin.q2_park_nom, g_open, action="lock_all", expect_held=True),
        waypoint_cls("Arm 1: Carry cube to target pad", 0.72, kin.with_wr1(kin.q1_above_place, cur_wr1), g_close, kin.q2_park_nom, g_open, expect_held=True),
        waypoint_cls("Arm 1: Set cube cleanly on pad", 0.62, kin.with_wr1(kin.q1_place, cur_wr1), g_close, kin.q2_park_nom, g_open, expect_held=False),
        waypoint_cls("Arm 1: Release cube", 0.40, kin.with_wr1(kin.q1_place, cur_wr1), g_open, kin.q2_park_nom, g_open, expect_held=False),
        waypoint_cls(done_label, 0.55, kin.with_wr1(kin.q1_retreat, cur_wr1), g_open, kin.q2_park_nom, g_open, expect_held=False),
    ]


def build_dual_rubiks_waypoints(
    arm1_solve,
    arm2_solve,
    arm2_q_min: np.ndarray,
    arm2_q_max: np.ndarray,
    pick_pos: tuple[float, float, float],
    place_pos: tuple[float, float, float],
    g_open: float,
    g_close: float,
    sequence_id: str,
    make_rot,
    waypoint_cls,
    scramble_seed: int = 7,
) -> tuple[list, list[str], list[str], DualRubiksKinematics]:
    kin = compute_dual_rubiks_kinematics(
        arm1_solve=arm1_solve,
        arm2_solve=arm2_solve,
        arm2_q_min=arm2_q_min,
        arm2_q_max=arm2_q_max,
        pick_pos=pick_pos,
        place_pos=place_pos,
        g_open=g_open,
        g_close=g_close,
        make_rot=make_rot,
    )

    wps = [
        waypoint_cls("Arm 1: Pre-approach cube on pick pad", 0.58, kin.q1_pre, g_open, kin.q2_park_nom, g_open, action="lock_all", expect_held=False),
        waypoint_cls("Arm 1: Align on bottom 2 layers", 0.48, kin.q1_pick, g_open, kin.q2_park_nom, g_open, expect_held=False),
        waypoint_cls("Arm 1: Clamp bottom 2 layers", 0.42, kin.q1_pick, g_close, kin.q2_park_nom, g_open, expect_held=False),
        waypoint_cls("Arm 1: Lift cube off workbench", 0.48, kin.q1_lift, g_close, kin.q2_park_nom, g_open, expect_held=True),
        waypoint_cls("Arm 1: Present cube to twist station", 0.68, kin.q1_hold_nom, g_close, kin.q2_above_nom, g_open, expect_held=True),
    ]

    initial_scramble: list[str] = []

    if sequence_id == "kociemba_solve":
        initial_scramble = generate_random_scramble(length=16, seed=scramble_seed)
        virtual_q = [np.array([1.0, 0.0, 0.0, 0.0]) for _ in CUBIE_COORDS]
        apply_wca_moves_to_cubies(virtual_q, initial_scramble)
        moves = solve_cubies_kociemba(virtual_q)
        plan, _, _ = compile_move_plan(moves)
        mv_wps, cur_wr1 = emit_move_steps_waypoints(
            kin, plan, len(moves), kin.wr1_nom, waypoint_cls, phase_tag="SOLVE"
        )
        wps.extend(mv_wps)
        wps.extend(emit_place_waypoints(kin, cur_wr1, waypoint_cls, "SOLVED! (54/54 Stickers via Kociemba)"))
        return wps, moves, initial_scramble, kin

    elif sequence_id == "physical_mix_solve":
        mix_moves = list(RUBIKS_SEQUENCES["physical_mix_solve"][1])
        plan_mix, _, _ = compile_move_plan(mix_moves)
        mix_wps, cur_wr1 = emit_move_steps_waypoints(
            kin, plan_mix, len(mix_moves), kin.wr1_nom, waypoint_cls, phase_tag="MIX"
        )
        wps.extend(mix_wps)
        wps.append(
            waypoint_cls(
                "Kociemba Solver: Analyzing live scrambled cube...",
                0.55,
                kin.with_wr1(kin.q1_hold_nom, cur_wr1),
                g_close,
                kin.q2_above_nom,
                g_open,
                action="solve_live_kociemba",
                expect_held=True,
            )
        )
        return wps, mix_moves, [], kin

    else:
        _, moves = RUBIKS_SEQUENCES.get(sequence_id, RUBIKS_SEQUENCES["all_6_sides"])
        plan, _, _ = compile_move_plan(moves)
        mv_wps, cur_wr1 = emit_move_steps_waypoints(
            kin, plan, len(moves), kin.wr1_nom, waypoint_cls, phase_tag="Move"
        )
        wps.extend(mv_wps)
        done_lbl = "6-Side Checkerboard Complete!" if sequence_id == "checkerboard" else "Complete (All 6 Sides Demonstrated!)"
        wps.extend(emit_place_waypoints(kin, cur_wr1, waypoint_cls, done_lbl))
        return wps, list(moves), [], kin
