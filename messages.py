"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""
from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class WorkbenchConfig(messages.Snapshot):
    """UI -> sim: selected task, gripper, & Rubik's cube sequence; changes rebuild MjSpec."""

    task_id: str = "rubiks_cube_dual"
    use_stock_gripper: bool = False
    rubiks_sequence: str = "kociemba_solve"
    scramble_seed: int = 42
    auto_run: bool = True
    loop_demo: bool = True


@dataclasses.dataclass(frozen=True)
class RunDemoEvent(messages.Event):
    """UI -> sim: reset object & arm(s) cleanly and execute the pick-and-place demo."""


@dataclasses.dataclass(frozen=True)
class TestDropEvent(messages.Event):
    """UI -> sim: deliberately drop & tumble cube mid-solve to verify live pickup recovery."""


@dataclasses.dataclass(frozen=True)
class WorkbenchTelemetry(messages.Snapshot):
    """sim -> UI: latest-wins live physics metrics for the active SO-101 gripper task."""

    task_id: str = "rubiks_cube_dual"
    gripper_name: str = "cube_claw"
    use_stock_gripper: bool = False
    rubiks_sequence: str = "kociemba_solve"
    scramble_seed: int = 42
    loop_demo: bool = True
    phase_name: str = "Ready"
    running: bool = False
    completed: bool = False
    progress: float = 0.0
    elapsed_s: float = 0.0
    max_lift_cm: float = 0.0
    place_dist_cm: float = 0.0
    max_tilt_deg: float = 0.0
    cube_twist_deg: float = 0.0
    peak_contact_n: float = 0.0
    ik_max_err_mm: float = 0.0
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
