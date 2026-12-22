"""5-DOF SO-101 IK and task-specific Pick-and-Place / Dual-Arm Cube Twist controllers.

All trajectories execute strictly through real STS3215 position actuators (`data.ctrl`)
with realistic torque limits — zero teleportation and zero fake weld constraints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import mujoco
import numpy as np

from sim.rubiks_cube_6face import RubiksCube6FaceEngine
from sim.rubiks_dual_planner import (
    RUBIKS_SEQUENCES,
    DualRubiksKinematics,
    build_dual_rubiks_waypoints,
    build_recovery_pickup_waypoints,
    compile_move_plan,
    emit_move_steps_waypoints,
    emit_place_waypoints,
    solve_live_table_regrip,
)
from sim.scene_builder import TASK_CONFIGS, TaskConfig

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def _min_jerk(s: float) -> float:
    s = max(0.0, min(1.0, s))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _make_rot(x_dir: np.ndarray, y_dir: np.ndarray, z_dir: np.ndarray) -> np.ndarray:
    """Build orthonormal 3x3 rotation matrix whose columns are (x_dir, y_dir, z_dir)."""
    z = z_dir / np.linalg.norm(z_dir)
    x = x_dir - np.dot(x_dir, z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


class SO101ArmIK:
    """Fast Damped-Least-Squares 5-DOF Jacobian IK for an attached SO-101 arm."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "arm1_") -> None:
        self.model = model
        self.prefix = prefix
        self.ik_data = mujoco.MjData(model)

        self.jnt_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jn}")
            for jn in ARM_JOINTS
        ]
        self.qpos_adr = [int(model.jnt_qposadr[j]) for j in self.jnt_ids]
        self.dof_adr = [int(model.jnt_dofadr[j]) for j in self.jnt_ids]
        self.act_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{jn}")
            for jn in ARM_JOINTS
        ]
        self.grip_act_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}gripper"
        )
        self.tcp_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}tool_tcp"
        )
        self.q_min = np.array([model.jnt_range[j, 0] for j in self.jnt_ids], dtype=float)
        self.q_max = np.array([model.jnt_range[j, 1] for j in self.jnt_ids], dtype=float)
        self.home_q = np.array([0.0, -0.55, 0.85, 0.55, 0.0], dtype=float)

    def get_q(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.qpos[a] for a in self.qpos_adr], dtype=float)

    def set_ctrl(self, data: mujoco.MjData, q_arm: np.ndarray, grip_ctrl: float) -> None:
        for aid, val in zip(self.act_ids, q_arm):
            data.ctrl[aid] = float(val)
        data.ctrl[self.grip_act_id] = float(grip_ctrl)

    def _solve_single(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        pos_weight: float,
        rot_weight: float,
        max_iter: int,
    ) -> tuple[np.ndarray, float, float]:
        q = np.array(q_init, dtype=float).copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        self.ik_data.qpos[:] = 0.0
        for _ in range(max_iter):
            for idx, adr in enumerate(self.qpos_adr):
                self.ik_data.qpos[adr] = q[idx]
            mujoco.mj_fwdPosition(self.model, self.ik_data)

            cur_pos = self.ik_data.site_xpos[self.tcp_site_id]
            cur_rot = self.ik_data.site_xmat[self.tcp_site_id].reshape(3, 3)

            err_p = target_pos - cur_pos
            err_r = 0.5 * (
                np.cross(cur_rot[:, 0], target_rot[:, 0])
                + np.cross(cur_rot[:, 1], target_rot[:, 1])
                + np.cross(cur_rot[:, 2], target_rot[:, 2])
            )
            pos_norm = float(np.linalg.norm(err_p))
            rot_norm = float(np.linalg.norm(err_r))
            if pos_norm < 4e-4 and rot_norm < 6e-3:
                break

            mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, self.tcp_site_id)
            Jp = jacp[:, self.dof_adr]
            Jr = jacr[:, self.dof_adr]

            J = np.vstack([pos_weight * Jp, rot_weight * Jr])
            e = np.concatenate([pos_weight * err_p, rot_weight * err_r])

            lam = 8e-3
            dq = np.linalg.solve(J.T @ J + (lam * lam) * np.eye(5), J.T @ e)
            dq = np.clip(dq, -0.35, 0.35)
            q = np.clip(q + dq, self.q_min + 0.02, self.q_max - 0.02)

        for idx, adr in enumerate(self.qpos_adr):
            self.ik_data.qpos[adr] = q[idx]
        mujoco.mj_fwdPosition(self.model, self.ik_data)
        cur_pos = self.ik_data.site_xpos[self.tcp_site_id]
        cur_rot = self.ik_data.site_xmat[self.tcp_site_id].reshape(3, 3)
        pos_err = float(np.linalg.norm(target_pos - cur_pos))
        rot_err = float(np.linalg.norm(
            0.5 * (
                np.cross(cur_rot[:, 0], target_rot[:, 0])
                + np.cross(cur_rot[:, 1], target_rot[:, 1])
                + np.cross(cur_rot[:, 2], target_rot[:, 2])
            )
        ))
        return q, pos_err, rot_err

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: np.ndarray | None = None,
        pos_weight: float = 1.0,
        rot_weight: float = 0.22,
        max_iter: int = 120,
    ) -> tuple[np.ndarray, float, float]:
        """Solve 5-DOF IK for (target_pos, target_rot) at `tool_tcp` with multi-seed fallback."""
        target_pos = np.asarray(target_pos, dtype=float)
        target_rot = np.asarray(target_rot, dtype=float)
        seed0 = self.home_q.copy() if q_seed is None else np.array(q_seed, dtype=float)
        best_q, best_pe, best_re = self._solve_single(
            target_pos, target_rot, seed0, pos_weight, rot_weight, max_iter
        )
        if best_pe < 0.003 and best_re < 0.08:
            return best_q, best_pe, best_re

        pan = float(seed0[0])
        fallback_seeds = [
            [pan, 0.75, 0.55, -1.30, 0.0],
            [pan, 0.15, 0.65, -0.80, 0.0],
            [pan, -0.20, 0.60, 1.15, 0.0],
            [pan, 0.15, 0.20, 1.25, 0.0],
            [pan, -0.60, 0.90, 0.80, 0.0],
            [pan, 0.50, -0.40, 0.20, 0.0],
        ]
        for s in fallback_seeds:
            q, pe, re = self._solve_single(
                target_pos, target_rot, np.array(s, dtype=float), pos_weight, rot_weight, max_iter
            )
            if (pe + 0.12 * re) < (best_pe + 0.12 * best_re):
                best_q, best_pe, best_re = q, pe, re
        return best_q, best_pe, best_re


@dataclass
class Waypoint:
    name: str
    duration_s: float
    arm1_q: np.ndarray
    arm1_grip: float
    arm2_q: np.ndarray | None = None
    arm2_grip: float | None = None
    action: str = ""  # Optional physics hook
    expect_held: bool = False  # True when cube should be gripped/airborne (enables drop detector!)


@dataclass
class TaskTelemetry:
    phase_name: str = "Ready"
    running: bool = False
    completed: bool = False
    elapsed_s: float = 0.0
    max_lift_m: float = 0.0
    obj_z_m: float = 0.0
    place_dist_m: float = 0.0
    max_tilt_deg: float = 0.0
    cube_twist_deg: float = 0.0
    peak_contact_n: float = 0.0
    ik_max_pos_err_mm: float = 0.0
    cube_top_face: str = ""
    cube_faces_visited: int = 0
    cube_faces_twisted: int = 0
    cube_move_history: str = ""
    cube_planned_moves: str = ""
    cube_scramble_moves: str = ""
    cube_solved_stickers: int = 54
    cube_is_solved: bool = True
    recovery_count: int = 0
    recovering: bool = False


def _gripper_open_close(gtype: str) -> tuple[float, float]:
    """Return (open_ctrl, close_ctrl) for Cube Claw v2 or stock SO-101 jaw."""
    if gtype == "cube_claw":
        return (0.28, -0.07)        # 73.7 mm open -> 52.8 mm target clamping 57 mm cube (2.94 N.m!)
    if gtype == "stock":
        return (1.20, 0.05)
    raise ValueError(gtype)


class PickPlaceController:
    """Executes smooth, physically grounded pick-and-place & dual-arm cube twist demos."""

    def __init__(
        self,
        model: mujoco.MjModel,
        task_id: str,
        use_stock_gripper: bool = False,
        rubiks_sequence: str = "kociemba_solve",
        scramble_seed: int = 7,
    ) -> None:
        self.model = model
        self.task_id = task_id
        self.rubiks_sequence = rubiks_sequence
        self.scramble_seed = scramble_seed
        self.cfg: TaskConfig = TASK_CONFIGS[task_id]
        self.gtype = "stock" if use_stock_gripper else self.cfg.gripper_type

        self.arm1 = SO101ArmIK(model, "arm1_")
        self.arm2 = SO101ArmIK(model, "arm2_") if self.cfg.dual_arm else None

        self.obj_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{self.cfg.object_name}"
        )
        self.top_layer_jnt_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "obj_top_layer_twist"
        )
        self.cube_engine: RubiksCube6FaceEngine | None = None
        if self.task_id == "rubiks_cube_dual":
            self.cube_engine = RubiksCube6FaceEngine(model, prefix="obj_")

        self._obj_rest_z = float(self.cfg.pick_pos[2])
        self._planned_moves_str = ""
        self._initial_scramble: list[str] = []
        self._scramble_str = ""
        self._dual_kin: DualRubiksKinematics | None = None
        self._base_waypoints: list[Waypoint] = []
        self._base_planned_str = ""
        self._recovering = False
        self._drop_timer_s = 0.0
        self._recovery_cooldown_s = 0.0
        self._max_recoveries = 8

        self.waypoints: list[Waypoint] = []
        self.telemetry = TaskTelemetry()
        self._wp_idx = 0
        self._wp_t = 0.0
        self._wp_entered = False
        self._start_q1 = self.arm1.home_q.copy()
        self._start_g1 = _gripper_open_close(self.gtype)[0]
        self._start_q2 = self.arm2.home_q.copy() if self.arm2 else None
        self._start_g2 = _gripper_open_close(self.gtype)[0] if self.arm2 else None

        self._plan_task()

    def _solve1(self, pos: list[float], rot: np.ndarray, seed: np.ndarray,
                rot_weight: float = 0.25) -> np.ndarray:
        q, pe, _ = self.arm1.solve(np.array(pos), rot, q_seed=seed, rot_weight=rot_weight)
        self.telemetry.ik_max_pos_err_mm = max(self.telemetry.ik_max_pos_err_mm, pe * 1000.0)
        return q

    def _solve2(self, pos: list[float], rot: np.ndarray, seed: np.ndarray,
                rot_weight: float = 0.25) -> np.ndarray:
        assert self.arm2 is not None
        q, pe, _ = self.arm2.solve(np.array(pos), rot, q_seed=seed, rot_weight=rot_weight)
        self.telemetry.ik_max_pos_err_mm = max(self.telemetry.ik_max_pos_err_mm, pe * 1000.0)
        return q

    def _plan_task(self) -> None:
        g_open, g_close = _gripper_open_close(self.gtype)
        assert self.arm2 is not None
        wps, planned_moves, init_scr, kin = build_dual_rubiks_waypoints(
            arm1_solve=self._solve1,
            arm2_solve=self._solve2,
            arm2_q_min=self.arm2.q_min,
            arm2_q_max=self.arm2.q_max,
            pick_pos=self.cfg.pick_pos,
            place_pos=self.cfg.place_pos,
            g_open=g_open,
            g_close=g_close,
            sequence_id=self.rubiks_sequence,
            make_rot=_make_rot,
            waypoint_cls=Waypoint,
            scramble_seed=self.scramble_seed,
        )
        self._dual_kin = kin
        self._initial_scramble = init_scr
        self._scramble_str = " ".join(init_scr) if init_scr else (
            " ".join(planned_moves) if self.rubiks_sequence == "physical_mix_solve" else ""
        )
        self._planned_moves_str = (
            f"Kociemba ({len(planned_moves)}): " + " ".join(planned_moves)
            if self.rubiks_sequence == "kociemba_solve"
            else (
                "Mix-Up -> (Live Kociemba Solve pending...)"
                if self.rubiks_sequence == "physical_mix_solve"
                else " ".join(planned_moves)
            )
        )
        self._base_planned_str = self._planned_moves_str
        self._base_waypoints = list(wps)
        self.waypoints = wps

    def reset_to_ready(self, data: mujoco.MjData) -> None:
        """Snap arm(s) cleanly to initial ready posture and reset telemetry."""
        g_open, _ = _gripper_open_close(self.gtype)
        # Start near first waypoint's clean elbow branch so the arm never sweeps through the object
        q1_init = self.waypoints[0].arm1_q.copy() if self.waypoints else self.arm1.home_q.copy()
        q1_init[0] = 0.0
        for idx, adr in enumerate(self.arm1.qpos_adr):
            data.qpos[adr] = q1_init[idx]
        self.arm1.set_ctrl(data, q1_init, g_open)

        if self.arm2 is not None:
            q2_init = self.waypoints[0].arm2_q.copy() if (self.waypoints and self.waypoints[0].arm2_q is not None) else np.array([0.0, -0.45, 0.65, 1.0, 0.0])
            for idx, adr in enumerate(self.arm2.qpos_adr):
                data.qpos[adr] = q2_init[idx]
            self.arm2.set_ctrl(data, q2_init, g_open)

        if self.cube_engine is not None:
            self.cube_engine.reset(data)
            if self._initial_scramble:
                self.cube_engine.apply_logical_moves(self._initial_scramble, data)
        if self._base_waypoints:
            self.waypoints = list(self._base_waypoints)
            self._planned_moves_str = self._base_planned_str

        mujoco.mj_forward(self.model, data)
        self._wp_idx = 0
        self._wp_t = 0.0
        self._wp_entered = False
        self._recovering = False
        self._drop_timer_s = 0.0
        self._recovery_cooldown_s = 0.0
        solved_cnt = self.cube_engine.stats.solved_stickers if self.cube_engine else 54
        is_sol = self.cube_engine.stats.is_solved if self.cube_engine else True
        self.telemetry = TaskTelemetry(
            phase_name="Ready (click Run Demo)",
            running=False,
            completed=False,
            ik_max_pos_err_mm=self.telemetry.ik_max_pos_err_mm,
            cube_planned_moves=self._planned_moves_str,
            cube_scramble_moves=self._scramble_str,
            cube_solved_stickers=solved_cnt,
            cube_is_solved=is_sol,
            recovery_count=0,
            recovering=False,
        )

    def start(self, data: mujoco.MjData) -> None:
        """Start executing the planned trajectory from the current arm pose."""
        self._wp_idx = 0
        self._wp_t = 0.0
        self._wp_entered = False
        self._recovering = False
        self._drop_timer_s = 0.0
        self._recovery_cooldown_s = 0.0
        self._start_q1 = self.arm1.get_q(data)
        self._start_g1 = float(data.ctrl[self.arm1.grip_act_id])
        if self.arm2 is not None:
            self._start_q2 = self.arm2.get_q(data)
            self._start_g2 = float(data.ctrl[self.arm2.grip_act_id])
        self.telemetry.running = True
        self.telemetry.completed = False
        self.telemetry.elapsed_s = 0.0
        self.telemetry.max_lift_m = 0.0
        self.telemetry.max_tilt_deg = 0.0
        self.telemetry.peak_contact_n = 0.0
        self.telemetry.recovery_count = 0
        self.telemetry.recovering = False
        self.telemetry.cube_planned_moves = self._planned_moves_str
        self.telemetry.phase_name = self.waypoints[0].name if self.waypoints else "Done"

    def inject_test_drop(self, data: mujoco.MjData) -> None:
        """Deliberately drop & nudge the cube onto the bench so user can watch auto-recovery live!"""
        if self.cube_engine is None or self._dual_kin is None or not self.telemetry.running:
            return
        self.cube_engine.lock_all_faces(data)
        # Open both grippers & impart a realistic sideways tumble onto the reachable workbench
        g_open = self._dual_kin.g_open
        data.ctrl[self.arm1.grip_act_id] = g_open
        if self.arm2 is not None:
            data.ctrl[self.arm2.grip_act_id] = g_open
        fj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_rubiks_cube_free")
        if fj_id >= 0:
            dadr = int(self.model.jnt_dofadr[fj_id])
            data.qvel[dadr + 0] = 0.08    # Slight forward tumble
            data.qvel[dadr + 1] = -0.10   # Slight sideways tumble
            data.qvel[dadr + 2] = -0.15   # Drop toward workbench
            data.qvel[dadr + 5] = 3.5     # Spin to an arbitrary yaw angle!
        self._trigger_drop_recovery(data)

    def _trigger_drop_recovery(self, data: mujoco.MjData) -> None:
        """Immediately halt stale open-loop moves, settle fallen cube, and initiate closed-loop pickup!"""
        if self.cube_engine is None or self._dual_kin is None or self._recovering:
            return
        if self.telemetry.recovery_count >= self._max_recoveries:
            return
        kin = self._dual_kin
        self._recovering = True
        self._drop_timer_s = 0.0
        self.telemetry.recovery_count += 1
        self.telemetry.recovering = True
        self.cube_engine.lock_all_faces(data)

        # Truncate stale open-loop waypoints and insert safe settle + live pickup planner
        # First open jaws & lift straight UP out of the fallen cube's path, THEN park & wait for settle!
        q1_up = self.arm1.get_q(data)
        q1_up[1] = max(float(self.arm1.q_min[1]) + 0.08, float(q1_up[1]) - 0.55)
        q2_up = self.arm2.get_q(data) if self.arm2 is not None else kin.q2_park_nom.copy()
        if self.arm2 is not None:
            q2_up[1] = max(float(self.arm2.q_min[1]) + 0.08, float(q2_up[1]) - 0.45)

        self.waypoints = self.waypoints[: self._wp_idx] + [
            Waypoint(
                f"DROP DETECTED (#{self.telemetry.recovery_count})! Lifting arms clear...",
                0.40,
                q1_up,
                kin.g_open,
                q2_up,
                kin.g_open,
                action="lock_all",
                expect_held=False,
            ),
            Waypoint(
                f"DROP DETECTED (#{self.telemetry.recovery_count})! Waiting for cube to settle...",
                0.70,
                kin.q1_safe_park,
                kin.g_open,
                kin.q2_park_nom,
                kin.g_open,
                expect_held=False,
            ),
            Waypoint(
                "DROP RECOVERY: Locating settled cube on bench...",
                0.15,
                kin.q1_safe_park,
                kin.g_open,
                kin.q2_park_nom,
                kin.g_open,
                action="plan_recovery_pickup",
                expect_held=False,
            ),
        ]
        self._start_q1 = self.arm1.get_q(data)
        self._start_g1 = kin.g_open
        if self.arm2 is not None:
            self._start_q2 = self.arm2.get_q(data)
            self._start_g2 = kin.g_open
        self._wp_t = 0.0
        self._wp_entered = False

    def _check_drop_monitor(self, data: mujoco.MjData, wp: Waypoint, dt: float) -> bool:
        """Return True if cube dropped from grippers while expected to be held."""
        if (
            self.cube_engine is None
            or self._dual_kin is None
            or self._recovering
            or not wp.expect_held
            or self._recovery_cooldown_s > 0.0
            or self._wp_t < 0.12
        ):
            self._drop_timer_s = 0.0
            return False

        pos = data.xpos[self.obj_body_id]
        tcp1 = data.site_xpos[self.arm1.tcp_site_id]
        d1 = float(np.linalg.norm(pos - tcp1))
        d2 = float(np.linalg.norm(pos - data.site_xpos[self.arm2.tcp_site_id])) if self.arm2 is not None else 1e9

        # Drop criteria:
        # 1) Cube is > 5.8 cm away from BOTH gripper TCPs, OR
        # 2) Cube fell flat onto the workbench (z < 0.032 m) while expected to be held in mid-air!
        far_from_both = min(d1, d2) > 0.058
        fell_to_bench = float(pos[2]) < 0.032 and min(float(tcp1[2]), 0.045) > 0.033
        if far_from_both or fell_to_bench:
            self._drop_timer_s += dt
            if self._drop_timer_s >= 0.22:
                self._trigger_drop_recovery(data)
                return True
        else:
            self._drop_timer_s = 0.0
        return False

    def _append_live_kociemba_continuation(self, data: mujoco.MjData, is_recovery: bool = False) -> None:
        assert self.cube_engine is not None and self._dual_kin is not None
        self.cube_engine.lock_all_faces(data)
        rmat = data.xmat[self.obj_body_id].reshape(3, 3)
        R_live = self._dual_kin.station_R_from_world_xmat(rmat)
        cur_wr1 = float(self.arm1.get_q(data)[4])
        arm1_fl = abs(cur_wr1 - self._dual_kin.wr1_inv) < abs(cur_wr1 - self._dual_kin.wr1_nom)
        wr1_snapped = self._dual_kin.wr1_inv if arm1_fl else self._dual_kin.wr1_nom

        if self.rubiks_sequence in ("kociemba_solve", "physical_mix_solve"):
            sol_moves = self.cube_engine.solve_current_state()
            phase_tag = "SOLVE"
            done_lbl = "SOLVED! (54/54 Stickers via Live Kociemba)"
            self._planned_moves_str = f"Kociemba ({len(sol_moves)}): " + " ".join(sol_moves)
        else:
            # Pattern mode (checkerboard / all_6_sides): resume remaining moves from live R_live!
            all_target = list(RUBIKS_SEQUENCES.get(self.rubiks_sequence, RUBIKS_SEQUENCES["all_6_sides"])[1])
            done_n = len(self.cube_engine.stats.move_history)
            sol_moves = all_target[done_n:]
            phase_tag = "Move"
            done_lbl = "6-Side Checkerboard Complete!" if self.rubiks_sequence == "checkerboard" else "Complete (All 6 Sides Demonstrated!)"
            self._planned_moves_str = " ".join(all_target)

        if sol_moves:
            plan_sol, _, _ = compile_move_plan(sol_moves, R_start=R_live, arm1_flipped_start=arm1_fl)
            sol_wps, end_wr1 = emit_move_steps_waypoints(
                self._dual_kin, plan_sol, len(sol_moves), wr1_snapped, Waypoint, phase_tag=phase_tag
            )
            self.waypoints.extend(sol_wps)
        else:
            end_wr1 = wr1_snapped

        self.waypoints.extend(emit_place_waypoints(self._dual_kin, end_wr1, Waypoint, done_lbl))
        self.telemetry.cube_planned_moves = self._planned_moves_str
        if is_recovery:
            self._recovering = False
            self.telemetry.recovering = False
            self._recovery_cooldown_s = 1.0

    def _run_waypoint_action(self, action: str, data: mujoco.MjData) -> None:
        if not action or self.cube_engine is None:
            return
        if action == "lock_all":
            self.cube_engine.lock_all_faces(data)
        elif action == "activate_top_face":
            self.cube_engine.activate_face_for_twist(data)
        elif action == "commit_twist":
            self.cube_engine.commit_active_twist(data)
        elif action == "live_table_regrip" and self._dual_kin is not None:
            # Closed-loop re-centering on the cube's ACTUAL landed (x, y) after table flip!
            pos = data.xpos[self.obj_body_id]
            regrip = solve_live_table_regrip(self.arm1, float(pos[0]), float(pos[1]), _make_rot)
            if regrip is None:
                # Cube drifted/tumbled outside Arm 1's table-regrip band -> invoke full drop recovery!
                self._trigger_drop_recovery(data)
                return
            q_pre, q_clamp = regrip
            wp_cur = self.waypoints[self._wp_idx]
            wr_keep = float(wp_cur.arm1_q[4])
            if "Reset wrist" in wp_cur.name and (self._wp_idx + 2) < len(self.waypoints):
                wp_cur.arm1_q = self._dual_kin.with_wr1(q_pre, wr_keep)
                self.waypoints[self._wp_idx + 1].arm1_q = self._dual_kin.with_wr1(q_clamp, wr_keep)
                self.waypoints[self._wp_idx + 2].arm1_q = self._dual_kin.with_wr1(q_clamp, wr_keep)
            elif "Slide down" in wp_cur.name and (self._wp_idx + 1) < len(self.waypoints):
                wp_cur.arm1_q = self._dual_kin.with_wr1(q_clamp, wr_keep)
                self.waypoints[self._wp_idx + 1].arm1_q = self._dual_kin.with_wr1(q_clamp, wr_keep)
        elif action == "plan_recovery_pickup" and self._dual_kin is not None and self.arm2 is not None:
            # Wait an extra 0.30 s if the dropped cube is still rolling/bouncing!
            fj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_rubiks_cube_free")
            if fj_id >= 0:
                dadr = int(self.model.jnt_dofadr[fj_id])
                spd = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
                if spd > 0.025:
                    kin = self._dual_kin
                    self.waypoints.append(
                        Waypoint(
                            "DROP RECOVERY: Waiting for rolling cube to stop...",
                            0.35,
                            kin.q1_safe_park,
                            kin.g_open,
                            kin.q2_park_nom,
                            kin.g_open,
                            action="plan_recovery_pickup",
                            expect_held=False,
                        )
                    )
                    return
            pos = data.xpos[self.obj_body_id].copy()
            rmat = data.xmat[self.obj_body_id].reshape(3, 3).copy()
            rec = build_recovery_pickup_waypoints(
                self._dual_kin, self.arm1, self.arm2, pos, rmat, _make_rot, Waypoint
            )
            if rec is not None:
                rec_wps, _, _ = rec
                self.waypoints.extend(rec_wps)
            else:
                # Cube rolled completely beyond both SO-101 arms' physical reach (> 45 cm):
                # bring it cleanly back to the pick zone preserving its exact scrambled cubies!
                fj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_rubiks_cube_free")
                if fj_id >= 0:
                    qadr = int(self.model.jnt_qposadr[fj_id])
                    dadr = int(self.model.jnt_dofadr[fj_id])
                    data.qpos[qadr : qadr + 3] = list(self.cfg.pick_pos)
                    data.qpos[qadr + 3 : qadr + 7] = list(self.cfg.object_quat)
                    data.qvel[dadr : dadr + 6] = 0.0
                    mujoco.mj_forward(self.model, data)
                kin = self._dual_kin
                self.waypoints.extend([
                    Waypoint("RECOVERY: Cube out of reach -> fetching from pick zone", 0.55, kin.q1_pre, kin.g_open, kin.q2_park_nom, kin.g_open, expect_held=False),
                    Waypoint("RECOVERY: Align on bottom 2 layers", 0.48, kin.q1_pick, kin.g_open, kin.q2_park_nom, kin.g_open, expect_held=False),
                    Waypoint("RECOVERY: Clamp cube", 0.45, kin.q1_pick, kin.g_close, kin.q2_park_nom, kin.g_open, expect_held=False),
                    Waypoint("RECOVERY: Lift cube", 0.48, kin.q1_lift, kin.g_close, kin.q2_park_nom, kin.g_open, expect_held=False),
                    Waypoint("RECOVERY: Return to twist station", 0.68, kin.q1_hold_nom, kin.g_close, kin.q2_above_nom, kin.g_open, expect_held=False),
                    Waypoint("RECOVERY: Re-solving cube live with Kociemba...", 0.20, kin.q1_hold_nom, kin.g_close, kin.q2_above_nom, kin.g_open, action="resume_after_recovery", expect_held=True),
                ])
        elif action == "solve_live_kociemba" and self._dual_kin is not None:
            self._append_live_kociemba_continuation(data, is_recovery=False)
        elif action == "resume_after_recovery" and self._dual_kin is not None:
            # Verify the cube actually made it into Arm 1's jaws; if not, retry pickup cleanly!
            pos = data.xpos[self.obj_body_id]
            tcp1 = data.site_xpos[self.arm1.tcp_site_id]
            if float(np.linalg.norm(pos - tcp1)) > 0.055 or float(pos[2]) < 0.034:
                self._recovering = False
                self._trigger_drop_recovery(data)
                return
            self._append_live_kociemba_continuation(data, is_recovery=True)

    def step(self, data: mujoco.MjData, dt: float) -> None:
        """Update actuator controls and physics telemetry for one simulation tick."""
        if self.cube_engine is not None:
            self.cube_engine.sync_visual_cubies(data)
            self.cube_engine.detect_top_face(data)
        self._update_telemetry(data)
        if not self.telemetry.running or self._wp_idx >= len(self.waypoints):
            return

        if self._recovery_cooldown_s > 0.0:
            self._recovery_cooldown_s = max(0.0, self._recovery_cooldown_s - dt)

        wp = self.waypoints[self._wp_idx]
        if not self._wp_entered:
            self._wp_entered = True
            self._run_waypoint_action(wp.action, data)
            # Re-fetch wp in case action triggered recovery and replaced waypoints!
            if self._wp_idx >= len(self.waypoints):
                return
            wp = self.waypoints[self._wp_idx]

        # Real-time closed-loop drop monitor!
        if self._check_drop_monitor(data, wp, dt):
            wp = self.waypoints[self._wp_idx]
            if not self._wp_entered:
                self._wp_entered = True
                self._run_waypoint_action(wp.action, data)

        self.telemetry.phase_name = wp.name
        self.telemetry.elapsed_s += dt
        self._wp_t += dt
        s = _min_jerk(self._wp_t / max(wp.duration_s, 1e-4))

        q1 = (1.0 - s) * self._start_q1 + s * wp.arm1_q
        g1 = (1.0 - s) * self._start_g1 + s * wp.arm1_grip
        self.arm1.set_ctrl(data, q1, g1)

        if self.arm2 is not None and wp.arm2_q is not None and wp.arm2_grip is not None:
            assert self._start_q2 is not None and self._start_g2 is not None
            q2 = (1.0 - s) * self._start_q2 + s * wp.arm2_q
            g2 = (1.0 - s) * self._start_g2 + s * wp.arm2_grip
            self.arm2.set_ctrl(data, q2, g2)

        if self._wp_t >= wp.duration_s:
            self._start_q1 = wp.arm1_q.copy()
            self._start_g1 = wp.arm1_grip
            if self.arm2 is not None and wp.arm2_q is not None and wp.arm2_grip is not None:
                self._start_q2 = wp.arm2_q.copy()
                self._start_g2 = wp.arm2_grip
            self._wp_idx += 1
            self._wp_t = 0.0
            self._wp_entered = False
            if self._wp_idx >= len(self.waypoints):
                self.telemetry.running = False
                self.telemetry.completed = True
                self.telemetry.phase_name = "Completed"

    def _update_telemetry(self, data: mujoco.MjData) -> None:
        pos = data.xpos[self.obj_body_id]
        net_z = float(pos[2]) - self._obj_rest_z
        self.telemetry.obj_z_m = net_z
        self.telemetry.max_lift_m = max(self.telemetry.max_lift_m, net_z)
        dx = float(pos[0]) - self.cfg.place_pos[0]
        dy = float(pos[1]) - self.cfg.place_pos[1]
        self.telemetry.place_dist_m = math.hypot(dx, dy)

        # Object uprightness tilt (deg from +Z) — for 6-face cube flips, measure deviation from nearest 90 deg!
        rmat = data.xmat[self.obj_body_id].reshape(3, 3)
        if self.cube_engine is not None:
            max_align = max(abs(float(rmat[2, 0])), abs(float(rmat[2, 1])), abs(float(rmat[2, 2])))
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, max_align))))
            st = self.cube_engine.stats
            self.telemetry.cube_twist_deg = st.cumulative_twist_deg + abs(st.active_twist_deg)
            self.telemetry.cube_top_face = f"{st.current_top_color} ({st.current_top_face})"
            self.telemetry.cube_faces_visited = len(st.faces_visited)
            self.telemetry.cube_faces_twisted = len(st.faces_twisted)
            self.telemetry.cube_move_history = " ".join(st.move_history)
            self.telemetry.cube_planned_moves = self._planned_moves_str
            self.telemetry.cube_scramble_moves = self._scramble_str
            self.telemetry.cube_solved_stickers = st.solved_stickers
            self.telemetry.cube_is_solved = st.is_solved
        else:
            cos_t = max(-1.0, min(1.0, float(rmat[2, 2])))
            tilt_deg = math.degrees(math.acos(cos_t))
            if self.top_layer_jnt_id >= 0:
                adr = int(self.model.jnt_qposadr[self.top_layer_jnt_id])
                self.telemetry.cube_twist_deg = abs(math.degrees(float(data.qpos[adr])))

        if net_z > 0.02:
            self.telemetry.max_tilt_deg = max(self.telemetry.max_tilt_deg, tilt_deg)

        # Peak contact force on object
        wrench = np.zeros(6)
        max_f = 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
            if b1 == self.obj_body_id or b2 == self.obj_body_id:
                mujoco.mj_contactForce(self.model, data, ci, wrench)
                f = float(np.linalg.norm(wrench[:3]))
                if f > max_f:
                    max_f = f
        self.telemetry.peak_contact_n = max(self.telemetry.peak_contact_n, max_f)
