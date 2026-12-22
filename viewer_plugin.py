"""Viewer-side Dear ImGui Studio HUD for the Dual-Arm SO-101 Rubik's Cube Solver."""
from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui
ux = app_plugins.ux

RUBIKS_PRESETS: tuple[tuple[str, str], ...] = (
    ("kociemba_solve",     "Random Mix-Up -> Kociemba Solve!"),
    ("physical_mix_solve", "Physical Mix-Up (10) -> Live Kociemba Solve"),
    ("checkerboard",       "6-Side Checkerboard (U2 D2 L2 R2 F2 B2)"),
    ("all_6_sides",        "All 6 Sides Combo (9 Moves)"),
)

_COL_ACTIVE = imgui.Vec4(0.16, 0.52, 0.82, 1.0)
_COL_ACTIVE_HOV = imgui.Vec4(0.22, 0.60, 0.90, 1.0)
_COL_ACTIVE_ACT = imgui.Vec4(0.12, 0.44, 0.72, 1.0)
_COL_GREEN = imgui.Vec4(0.16, 0.58, 0.36, 1.0)
_COL_GREEN_HOV = imgui.Vec4(0.20, 0.68, 0.42, 1.0)
_COL_GREEN_ACT = imgui.Vec4(0.12, 0.48, 0.30, 1.0)
_COL_AMBER = imgui.Vec4(0.76, 0.48, 0.10, 1.0)
_COL_AMBER_HOV = imgui.Vec4(0.86, 0.56, 0.14, 1.0)
_COL_AMBER_ACT = imgui.Vec4(0.64, 0.38, 0.08, 1.0)
_COL_PURPLE = imgui.Vec4(0.50, 0.26, 0.76, 1.0)
_COL_PURPLE_HOV = imgui.Vec4(0.60, 0.34, 0.86, 1.0)
_COL_PURPLE_ACT = imgui.Vec4(0.40, 0.20, 0.64, 1.0)


class ViewerPlugin(plugin.ViewerPlugin):
    """Dual-Arm SO-101 Cube Claw v2 Kociemba Solver & Dual Wrist Camera HUD."""

    task_id: str = "rubiks_cube_dual"
    use_stock_gripper: bool = False
    rubiks_sequence: str = "kociemba_solve"
    scramble_seed: int = 42
    auto_run: bool = True
    loop_demo: bool = True
    active_cam: int = 0
    telemetry: user_messages.WorkbenchTelemetry = user_messages.WorkbenchTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.WorkbenchTelemetry) -> None:
        self.telemetry = snapshot

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.WorkbenchConfig(
                task_id="rubiks_cube_dual",
                use_stock_gripper=self.use_stock_gripper,
                rubiks_sequence=self.rubiks_sequence,
                scramble_seed=self.scramble_seed,
                auto_run=self.auto_run,
                loop_demo=self.loop_demo,
            )
        )

    def _set_camera(self, cam_idx: int) -> None:
        self.active_cam = cam_idx
        new_idx = ux.set_camera(self.viewer.model, self.viewer.camera, cam_idx)
        self.viewer.camera_index = new_idx
        reg = getattr(self.viewer, "plugins", None)
        plist = getattr(reg, "plugins", ()) if reg is not None else ()
        for p in plist:
            st = getattr(p, "ux_state", None)
            if st is not None and hasattr(st, "camera_index"):
                st.camera_index = new_idx

    def _accent_button(self, label: str, active: bool, width: float = -1.0, height: float = 0.0,
                       green: bool = False, amber: bool = False, purple: bool = False) -> bool:
        if active:
            if green:
                c0, c1, c2 = _COL_GREEN, _COL_GREEN_HOV, _COL_GREEN_ACT
            elif amber:
                c0, c1, c2 = _COL_AMBER, _COL_AMBER_HOV, _COL_AMBER_ACT
            elif purple:
                c0, c1, c2 = _COL_PURPLE, _COL_PURPLE_HOV, _COL_PURPLE_ACT
            else:
                c0, c1, c2 = _COL_ACTIVE, _COL_ACTIVE_HOV, _COL_ACTIVE_ACT
            imgui.PushStyleColor(imgui.Col.Button, c0)
            imgui.PushStyleColor(imgui.Col.ButtonHovered, c1)
            imgui.PushStyleColor(imgui.Col.ButtonActive, c2)
        try:
            return bool(imgui.Button(label, imgui.Vec2(width, height)))
        finally:
            if active:
                imgui.PopStyleColor(3)

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        imgui.SetNextWindowPos(imgui.Vec2(14.0, 44.0), imgui.Cond.FirstUseEver)
        imgui.SetNextWindowSize(imgui.Vec2(375.0, 680.0), imgui.Cond.FirstUseEver)
        imgui.SetNextWindowCollapsed(False, imgui.Cond.FirstUseEver)
        expanded, self.window_open = imgui.Begin(
            "SO-101 Dual-Arm Cube Solver###SO101GripperWorkbench", self.window_open
        )
        try:
            if not expanded:
                return

            imgui.TextWrapped(
                "Two side-by-side SO-101s (1 ft apart) with Cube Claw v2 & top-mounted stock SO-101 wrist cameras — true in-air dual-arm handoffs (zero table drops!)."
            )
            imgui.Separator()

            imgui.TextUnformatted("Solver & Pattern Modes:")
            for sid, slabel in RUBIKS_PRESETS:
                is_seq = self.rubiks_sequence == sid
                plabel = f"* {slabel}##seq_{sid}" if is_seq else f"{slabel}##seq_{sid}"
                if self._accent_button(plabel, active=is_seq, width=-1.0, height=25.0, amber=True):
                    if sid != self.rubiks_sequence:
                        self.rubiks_sequence = sid
                        self._send_config()
                    else:
                        self.viewer.send_to_sim(user_messages.RunDemoEvent())

            if self._accent_button(
                f"Mix Up New Random Cube! (Seed #{self.scramble_seed})##new_mix",
                active=True, width=-1.0, height=26.0, purple=True,
            ):
                self.rubiks_sequence = "kociemba_solve"
                self.scramble_seed += 1
                self._send_config()

            if self._accent_button(
                "Drop Cube Now (Test Auto-Pickup Recovery!)##test_drop",
                active=self.telemetry.recovering, width=-1.0, height=24.0, amber=True,
            ):
                self.viewer.send_to_sim(user_messages.TestDropEvent())

            imgui.Separator()
            imgui.TextUnformatted("Gripper Hardware:")
            half_w = max(80.0, (imgui.GetContentRegionAvail().x - 8.0) * 0.5)
            if self._accent_button("Cube Claw v2##mode_custom", active=(not self.use_stock_gripper),
                                   width=half_w, height=24.0, green=True):
                if self.use_stock_gripper:
                    self.use_stock_gripper = False
                    self._send_config()
            imgui.SameLine()
            if self._accent_button("Stock SO-101 Jaw##mode_stock", active=self.use_stock_gripper,
                                   width=half_w, height=24.0):
                if not self.use_stock_gripper:
                    self.use_stock_gripper = True
                    self._send_config()

            imgui.TextUnformatted("Camera Angle:")
            third_w = max(60.0, (imgui.GetContentRegionAvail().x - 16.0) / 3.0)
            if self._accent_button("Overview##cam0", active=(self.active_cam == 0), width=third_w, height=24.0):
                self._set_camera(0)
            imgui.SameLine()
            if self._accent_button("Close-Up##cam1", active=(self.active_cam == 1), width=third_w, height=24.0):
                self._set_camera(1)
            imgui.SameLine()
            if self._accent_button("Free Orbit##camf", active=(self.active_cam == ux.TUMBLE_CAMERA_IDX),
                                   width=third_w, height=24.0):
                self._set_camera(ux.TUMBLE_CAMERA_IDX)

            if not self.use_stock_gripper:
                if self._accent_button("Arm 1 Wrist Cam##cam2", active=(self.active_cam == 2),
                                       width=half_w, height=24.0, purple=True):
                    self._set_camera(2)
                imgui.SameLine()
                if self._accent_button("Arm 2 Wrist Cam##cam3", active=(self.active_cam == 3),
                                       width=half_w, height=24.0, purple=True):
                    self._set_camera(3)

            imgui.Separator()
            if self._accent_button("Restart Demo Now##run_btn", active=True, width=half_w, height=24.0, green=True):
                self.viewer.send_to_sim(user_messages.RunDemoEvent())
            imgui.SameLine()
            loop_changed, new_loop = imgui.Checkbox("Loop continuously##loop_chk", self.loop_demo)
            if loop_changed:
                self.loop_demo = new_loop
                self._send_config()

            t = self.telemetry
            imgui.ProgressBar(t.progress, imgui.Vec2(-1.0, 20.0), t.phase_name)
            status_str = "SOLVED! (54/54 stickers)" if t.cube_is_solved else f"SCRAMBLED ({t.cube_solved_stickers}/54 stickers aligned)"
            imgui.TextWrapped(f"Cube State: {status_str}")
            if t.cube_scramble_moves:
                imgui.TextWrapped(f"Scramble:   {t.cube_scramble_moves}")
            imgui.TextWrapped(f"Plan:       {t.cube_planned_moves}")
            executed = t.cube_move_history if t.cube_move_history else "(starting...)"
            imgui.TextWrapped(f"Executed:   {executed}")

            if imgui.BeginTable("MetricsTable", 2):
                try:
                    rows = [
                        ("Active Gripper", "Stock SO-101 Jaw" if t.use_stock_gripper else "Cube Claw v2"),
                        ("Cycle Time", f"{t.elapsed_s:.1f} s"),
                        ("Target Error", f"{t.place_dist_cm:.2f} cm"),
                        ("Peak Contact", f"{t.peak_contact_n:.1f} N"),
                        ("Top Face Now", t.cube_top_face or "-"),
                        ("Solved Stickers", f"{t.cube_solved_stickers} / 54"),
                        ("Faces Twisted", f"{t.cube_faces_twisted} / 6"),
                        ("Drop Recoveries", f"{t.recovery_count} ({'RECOVERING' if t.recovering else 'OK'})"),
                        ("Max IK Error", f"{t.ik_max_pos_err_mm:.2f} mm"),
                    ]
                    for label, val in rows:
                        imgui.TableNextRow()
                        imgui.TableNextColumn()
                        imgui.TextUnformatted(label)
                        imgui.TableNextColumn()
                        imgui.TextUnformatted(val)
                finally:
                    imgui.EndTable()
        finally:
            imgui.End()
