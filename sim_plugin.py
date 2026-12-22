"""Simulation-side MuJoCo Studio plugin for the Dual-Arm SO-101 Rubik's Cube Solver.

Builds the side-by-side dual SO-101 workbench (1 ft / 305 mm center-to-center, both arms
facing +X with Cube Claw v2 and official top-mounted SO-101 wrist cameras) via MjSpec and
executes physics-grounded 6-face Kociemba solving with 100% in-air dual-arm handoffs and
automatic closed-loop drop recovery.
"""
from __future__ import annotations

import importlib
import os
import sys

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin

import sim.gripper_models as _gm
import sim.rubiks_cube_6face as _rc6
import sim.rubiks_dual_planner as _rdp
import sim.scene_builder as _sb
import sim.controllers as _ct
importlib.reload(_gm)
importlib.reload(_rc6)
importlib.reload(_rdp)
importlib.reload(_sb)
importlib.reload(_ct)
from sim.controllers import PickPlaceController
from sim.scene_builder import TASK_CONFIGS, build_workbench_spec


class SimPlugin(plugin.SimPlugin):
    """Builds the dual-arm SO-101 Rubik's Cube workbench and runs live looping physics solves."""

    task_id: str = "rubiks_cube_dual"
    use_stock_gripper: bool = False
    rubiks_sequence: str = "kociemba_solve"
    scramble_seed: int = 42
    auto_run: bool = True
    loop_demo: bool = True

    spec: mujoco.MjSpec | None = None
    controller: PickPlaceController | None = None
    reset_requested: bool = True
    settle_steps_left: int = 0
    loop_wait_steps: int = 0
    total_duration_s: float = 1.0
    step_counter: int = 0

    def _reset_and_arm(self, model: mujoco.MjModel, data: mujoco.MjData, start_now: bool) -> None:
        if self.controller is None:
            return
        mujoco.mj_resetData(model, data)
        self.controller.reset_to_ready(data)
        self.total_duration_s = max(
            0.1, sum(w.duration_s for w in self.controller.waypoints)
        )
        self.loop_wait_steps = 0
        self.settle_steps_left = 50 if start_now else 0
        self._publish_telemetry()

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self.spec = build_workbench_spec(
            task_id=self.task_id,
            use_stock_gripper=self.use_stock_gripper,
        )
        watch_dir = os.path.join(WORKSPACE_DIR, "assets", "grippers", "cube_claw")
        watch_files = [
            os.path.join(watch_dir, f)
            for f in ("base.stl", "slave_spacer.stl", "jaw_left.stl", "jaw_right.stl")
            if os.path.isfile(os.path.join(watch_dir, f))
        ]
        self.handle.set_model(self.spec, watch=watch_files)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self.controller = PickPlaceController(
            event.model,
            task_id=self.task_id,
            use_stock_gripper=self.use_stock_gripper,
            rubiks_sequence=self.rubiks_sequence,
            scramble_seed=self.scramble_seed,
        )
        self.total_duration_s = max(
            0.1, sum(w.duration_s for w in self.controller.waypoints)
        )
        if self.reset_requested:
            self.reset_requested = False
            self._reset_and_arm(event.model, event.data, start_now=self.auto_run)
        self.step_counter = 0
        self._publish_telemetry()

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        model = self.handle.model
        data = self.handle.data
        if model is not None and data is not None:
            self._reset_and_arm(model, data, start_now=self.auto_run)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.reset_requested = True
            self.handle.reload()

    @messages.handler
    def on_config(self, snapshot: user_messages.WorkbenchConfig) -> None:
        need_reload = (
            snapshot.task_id != self.task_id
            or snapshot.use_stock_gripper != self.use_stock_gripper
        )
        plan_changed = (
            snapshot.rubiks_sequence != self.rubiks_sequence
            or snapshot.scramble_seed != self.scramble_seed
        )
        was_looping = self.loop_demo
        self.task_id = snapshot.task_id
        self.use_stock_gripper = snapshot.use_stock_gripper
        self.rubiks_sequence = snapshot.rubiks_sequence
        self.scramble_seed = snapshot.scramble_seed
        self.auto_run = snapshot.auto_run
        self.loop_demo = snapshot.loop_demo
        if need_reload:
            self.reset_requested = True
            self.handle.reload()
        elif plan_changed and self.task_id == "rubiks_cube_dual":
            model = self.handle.model
            data = self.handle.data
            if model is not None and data is not None:
                self.controller = PickPlaceController(
                    model,
                    task_id=self.task_id,
                    use_stock_gripper=self.use_stock_gripper,
                    rubiks_sequence=self.rubiks_sequence,
                    scramble_seed=self.scramble_seed,
                )
                self._reset_and_arm(model, data, start_now=True)
        elif self.loop_demo and not was_looping:
            if self.controller is not None and self.controller.telemetry.completed:
                self.loop_wait_steps = 10
        self._publish_telemetry()

    @messages.handler
    def on_run_demo(self, event: user_messages.RunDemoEvent) -> None:
        del event
        model = self.handle.model
        data = self.handle.data
        if model is not None and data is not None:
            self._reset_and_arm(model, data, start_now=True)

    @messages.handler
    def on_test_drop(self, event: user_messages.TestDropEvent) -> None:
        del event
        data = self.handle.data
        if self.controller is not None and data is not None:
            self.controller.inject_test_drop(data)
            self._publish_telemetry()

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        if self.controller is None:
            return
        if self.settle_steps_left > 0:
            if self.controller.cube_engine is not None:
                self.controller.cube_engine.sync_visual_cubies(event.data)
            self.settle_steps_left -= 1
            if self.settle_steps_left == 0:
                self.controller.start(event.data)
            return

        dt = float(event.model.opt.timestep)
        was_completed = self.controller.telemetry.completed
        prev_n_wps = len(self.controller.waypoints)
        self.controller.step(event.data, dt)
        # Recompute progress denominator when live Kociemba solve appends waypoints!
        if len(self.controller.waypoints) != prev_n_wps:
            self.total_duration_s = max(
                0.1, sum(w.duration_s for w in self.controller.waypoints)
            )

        # Continuous loop: hold settled solved cube for ~2.5 s, then replay cleanly
        if self.controller.telemetry.completed:
            if not was_completed and self.loop_demo:
                self.loop_wait_steps = 1250
            elif self.loop_demo and self.loop_wait_steps > 0:
                self.loop_wait_steps -= 1
                if self.loop_wait_steps == 0:
                    self._reset_and_arm(event.model, event.data, start_now=True)

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        if self.controller is not None and self.controller.cube_engine is not None:
            self.controller.cube_engine.sync_visual_cubies(event.data)
        self.step_counter += 1
        if self.step_counter % 10 == 0:
            self._publish_telemetry()

    def _publish_telemetry(self) -> None:
        cfg = TASK_CONFIGS.get(self.task_id)
        gname = "stock" if self.use_stock_gripper else (cfg.gripper_type if cfg else "custom")
        if self.controller is None:
            return
        t = self.controller.telemetry
        prog = 1.0 if t.completed else min(1.0, max(0.0, t.elapsed_s / max(self.total_duration_s, 0.1)))
        self.handle.send_to_viewer(
            user_messages.WorkbenchTelemetry(
                task_id=self.task_id,
                gripper_name=gname,
                use_stock_gripper=self.use_stock_gripper,
                rubiks_sequence=self.rubiks_sequence,
                scramble_seed=self.scramble_seed,
                loop_demo=self.loop_demo,
                phase_name=t.phase_name,
                running=t.running,
                completed=t.completed,
                progress=prog,
                elapsed_s=t.elapsed_s,
                max_lift_cm=t.max_lift_m * 100.0,
                place_dist_cm=t.place_dist_m * 100.0,
                max_tilt_deg=t.max_tilt_deg,
                cube_twist_deg=t.cube_twist_deg,
                peak_contact_n=t.peak_contact_n,
                ik_max_err_mm=t.ik_max_pos_err_mm,
                cube_top_face=t.cube_top_face,
                cube_faces_visited=t.cube_faces_visited,
                cube_faces_twisted=t.cube_faces_twisted,
                cube_move_history=t.cube_move_history,
                cube_planned_moves=t.cube_planned_moves,
                cube_scramble_moves=t.cube_scramble_moves,
                cube_solved_stickers=t.cube_solved_stickers,
                cube_is_solved=t.cube_is_solved,
                recovery_count=t.recovery_count,
                recovering=t.recovering,
            )
        )
