"""End-to-end physics verification for the Dual-Arm SO-101 Cube Claw v2 Rubik's Cube Solver.

Verifies:
1. Multi-seed random 16-move scrambles solved 54/54 via Kociemba using 100% in-air dual-arm
   handoffs (asserts ZERO cube-table touches between pick & place, ZERO camera-table contacts
   on both arms, and ZERO drops).
2. Physical Mix-Up (10 moves) -> Live Kociemba Solve (54/54).
3. Forced mid-solve drop injection -> Closed-loop auto-pickup & live re-solve (54/54).
"""
from __future__ import annotations

import struct
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from sim.controllers import PickPlaceController
from sim.scene_builder import build_workbench_spec


def _write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag: bytes, b: bytes) -> bytes:
        return struct.pack(">I", len(b)) + tag + b + struct.pack(">I", zlib.crc32(tag + b) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def run_episode(
    model: mujoco.MjModel,
    sequence_id: str,
    seed: int = 42,
    inject_drop_at_step: int | None = None,
    capture_handoff_path: Path | None = None,
) -> dict:
    data = mujoco.MjData(model)
    ctrl = PickPlaceController(
        model,
        task_id="rubiks_cube_dual",
        use_stock_gripper=False,
        rubiks_sequence=sequence_id,
        scramble_seed=seed,
    )
    mujoco.mj_resetData(model, data)
    ctrl.reset_to_ready(data)
    for _ in range(50):
        if ctrl.cube_engine:
            ctrl.cube_engine.sync_visual_cubies(data)
        mujoco.mj_step(model, data)
    ctrl.start(data)

    cam_gids = {
        i for i in range(model.ngeom)
        if "camera_box" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
    }
    cube_gids = {
        i for i in range(model.ngeom)
        if "obj_" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
    }
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "workbench_top")

    renderer = mujoco.Renderer(model, height=360, width=480) if capture_handoff_path else None
    handoff_frames: list[np.ndarray] = []
    handoff_targets = [
        "Roll cube -90 deg in mid-air",
        "Arm 2 clamp cube solidly in mid-air",
        "Arm 1 release (Arm 2 holds cube!)",
        "Arm 1 retract clear in mid-air",
        "Arm 1 reset upright",
        "Arm 1 re-clamp",
    ]
    captured_tags: set[str] = set()

    dt = float(model.opt.timestep)
    cam_table_hits = 0
    midair_cube_table_hits = 0
    t0 = time.time()

    for step in range(320000):
        if inject_drop_at_step is not None and step == inject_drop_at_step:
            ctrl.inject_test_drop(data)
        ctrl.step(data, dt)
        mujoco.mj_step(model, data)
        if ctrl.cube_engine:
            ctrl.cube_engine.sync_visual_cubies(data)

        wp = ctrl.waypoints[ctrl._wp_idx] if ctrl._wp_idx < len(ctrl.waypoints) else None
        # Count mid-air cube->table contacts strictly after initial pickup liftoff (wp_idx >= 4)
        is_airborne = bool(wp is not None and wp.expect_held and ctrl._wp_idx >= 4)

        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == floor_gid and g2 in cam_gids) or (g2 == floor_gid and g1 in cam_gids):
                cam_table_hits += 1
            if is_airborne and ((g1 == floor_gid and g2 in cube_gids) or (g2 == floor_gid and g1 in cube_gids)):
                midair_cube_table_hits += 1

        if renderer is not None and len(captured_tags) < len(handoff_targets):
            ph = ctrl.telemetry.phase_name
            for tgt in handoff_targets:
                if tgt in ph and tgt not in captured_tags and ctrl._wp_t > 0.25:
                    renderer.update_scene(data, camera="grasp_closeup")
                    handoff_frames.append(renderer.render().copy())
                    captured_tags.add(tgt)

        if ctrl.telemetry.completed:
            break

    if renderer is not None:
        renderer.close()
        if len(handoff_frames) == 6 and capture_handoff_path is not None:
            sheet = np.concatenate([
                np.concatenate(handoff_frames[:3], axis=1),
                np.concatenate(handoff_frames[3:6], axis=1),
            ], axis=0)
            _write_png(capture_handoff_path, sheet)

    tel = ctrl.telemetry
    return {
        "seq": sequence_id,
        "seed": seed,
        "completed": tel.completed,
        "solved": tel.cube_solved_stickers,
        "is_solved": tel.cube_is_solved,
        "recoveries": tel.recovery_count,
        "place_err_cm": round(tel.place_dist_m * 100.0, 2),
        "cam_table_hits": cam_table_hits,
        "midair_cube_table_hits": midair_cube_table_hits,
        "sim_s": round(float(data.time), 1),
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> None:
    spec = build_workbench_spec("rubiks_cube_dual", use_stock_gripper=False)
    model = spec.compile()

    handoff_img = (
        Path(__file__).resolve().parents[1] / "docs" / "images" / "inair_handoff_sequence.png"
    )
    tests = [
        ("kociemba_solve", 42, None, handoff_img),
        ("kociemba_solve", 7, None, None),
        ("kociemba_solve", 10, None, None),
        ("kociemba_solve", 99, None, None),
        ("kociemba_solve", 123, None, None),
        ("physical_mix_solve", 42, None, None),
        ("kociemba_solve", 42, 8500, None),  # Forced drop mid-solve -> auto-recovery!
    ]

    all_ok = True
    for seq, seed, drop_step, cap_path in tests:
        res = run_episode(model, seq, seed=seed, inject_drop_at_step=drop_step, capture_handoff_path=cap_path)
        tag = f"{seq}(seed={seed}" + (f",drop@{drop_step}" if drop_step else "") + ")"
        ok = (
            res["completed"]
            and res["is_solved"]
            and res["solved"] == 54
            and res["cam_table_hits"] == 0
            and (res["recoveries"] >= 1 if drop_step else (res["recoveries"] == 0 and res["midair_cube_table_hits"] == 0))
        )
        all_ok = all_ok and ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] {tag:34s} | solved={res['solved']}/54 | "
            f"rec={res['recoveries']} | err={res['place_err_cm']:.2f}cm | "
            f"cam_hits={res['cam_table_hits']} | air_tbl={res['midair_cube_table_hits']} | "
            f"sim={res['sim_s']}s ({res['wall_s']}s)"
        )
    if not all_ok:
        sys.exit(1)
    print("\nALL DUAL-ARM IN-AIR HANDOFF & RECOVERY CHECKS PASSED!")


if __name__ == "__main__":
    main()
