# Rubiks Cube Claw

**Autonomous Dual-Arm SO-ARM101 Rubik's Cube Solver** — pairing two side-by-side 5-DOF **SO-ARM101** robot arms (`12.0 in / 305 mm` apart on one workbench edge, both with top-mounted official wrist cameras) with a Kociemba two-phase solver, **100% in-air bimanual 6-face reorientation**, closed-loop drop recovery, and the custom 3D-printable **Cube Claw v2** parallel gripper engineered for single-layer Rubik's Cube twists.

<p align="center">
  <img src="docs/images/dual_arm_workbench.png" alt="Dual-Arm SO-ARM101 Rubik's Cube Solver Workbench" width="760" />
</p>

---

## Core Solver Capabilities

- **True 6-Face Physical Solving (Kociemba Two-Phase):** Extracts the live 54-sticker Western (BOY) facelet state (`U=+Z Yellow, D=-Z White, F=+X Red, B=-X Orange, R=+Y Blue, L=-Y Green`), computes an optimal WCA move sequence via `kociemba`, and compiles it into collision-free dual-arm joint trajectories.
- **100% In-Air Dual-Arm Handoffs (Zero Table Drops):** Standard light Rubik's cubes (`65–85 g`) can snag or tip if dropped back onto a table to roll. Instead, all 24 cube orientations are reached in mid-air using two camera-safe primitives at the shared Twist Station `(0.240, -0.160, 0.0475 m)`:
  - **`ROLL_N90` (In-Air Handoff):** Arm 1 rolls `-90°` sideways (eccentricity-compensated `-10 mm` laterally), Arm 2 clamps the rolled cube solidly in mid-air (`0.21 mm` IK error), and Arm 1 releases, retracts (`+5.9 mm` table clearance, zero arm-to-arm contact), rolls upright (camera back on top), and re-clamps the new bottom two layers.
  - **`YAW_CW` / `YAW_CCW` (In-Air Spin):** With all layers locked, Arm 2 holds the cube in mid-air while Arm 1 clears the corners and Arm 2 rotates `±90°`.
- **Top-Mounted Official Wrist Cameras on BOTH Arms:** Both arms reuse the stock SO-ARM101 wrist camera mount oriented facing **UP (`+Z`)** — `0` camera-to-table contacts across all trajectories, giving dual live POVs for sticker scanning and verification.
- **Closed-Loop Arbitrary-Angle Drop Recovery:** Continuously monitors cube custody on every held waypoint (`expect_held=True`). If the cube ever slips or gets knocked loose, both arms lift straight up clear, wait for settle, execute a 2-tier arbitrary-yaw pickup (Arm 2 top-down `360°` pickup in inner reach, Arm 1 horizontal side pickup in outer reach), return to the twist station, and re-solve live from the cube's actual orientation and 54-sticker state.

<p align="center">
  <img src="docs/images/inair_handoff_sequence.png" alt="6-Frame In-Air Dual-Arm Handoff Sequence in MuJoCo" width="760" />
</p>

### Verified End-to-End Physics Benchmark (`sim/verify_cube_solver.py`)

| Scenario | Final State | Drops | Mid-Air Table Touches | Wrist Cam Table Hits | Place Error |
|---|---|---:|---:|---:|---:|
| 5× Random 16-Move Kociemba Scrambles (Seeds `#42, #7, #10, #99, #123`) | **54/54 Solved (5/5)** | `0` | `0` | `0` | `0.25–0.26 cm` |
| Physical 10-Move Mix-Up → Live Kociemba Re-Solve | **54/54 Solved** | `0` | `0` | `0` | `0.26 cm` |
| Forced Mid-Solve Drop (`step 8500`) → Auto Pickup & Re-Solve | **54/54 Solved** | `1` *(injected, recovered)* | `0` | `0` | `0.26 cm` |

---

## Custom Gripper Hardware & Assembly Manual

Stock SO-ARM101 pinching jaws cannot grip a single `19 mm` Rubik's Cube layer parallel without colliding with adjacent rows or slipping during `90°`/`180°` twists. This repo includes the complete CAD, bed-flat supports-OFF print STLs, and illustrated build guide for **Cube Claw v2** (a geared 4-bar parallel gripper reusing each arm's stock 12 V Feetech STS3215 servo and stock SO-ARM101 wrist camera mount with zero heat-set inserts or specialty bearings):

- **[14-Page LEGO / IKEA Style Assembly Manual (PDF)](docs/Rubiks_Cube_Claw_Assembly_Manual.pdf)** — visual step-by-step instructions with per-step parts boxes, magnified gear-timing & captive-nut zoom loupes, torque/¼-turn back-off badges, dual-arm workbench spacing diagram, and a **1:1 actual-size millimeter screw gauge** on Page 14 (print at `100% / Actual Size`).
- **[Bill of Materials & 3D-Print Checklist](BOM.md)** — hardware quantities for `1×` and `2×` claws (`M3×6`, short `M3×16` [any `12–20` fits], `M3×12`, stock `M2×6`, `M3` nylocs or plain hex nuts, and `24 × 13.5 × 2 mm` silicone/TPU pads).
- **[Ready-to-Slice Print STLs](cad/STL/cube_claw_print_pack/)** — 10 bed-flat, supports-OFF STLs (`79.4 g` PLA+/PETG per claw; `158.8 g` for both arms) + parametric [build123d CAD source](cad/src/cube_claw.py) and [STEP assembly](cad/STEP/cube_claw.step).

---

## Quick Start (Linux & macOS)

### 1. Clone & Set Up Python Environment

```bash
git clone <your-repo-url> "Rubiks Cube Claw"
cd "Rubiks Cube Claw"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the 7-Episode Physics Verification Suite

Runs 5 random Kociemba solves, a physical mix-up → live Kociemba re-solve, and a forced mid-solve drop recovery test in headless MuJoCo:

```bash
python sim/verify_cube_solver.py
```

*(On headless Linux servers without a display, prefix with `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.)*

### 3. Launch Interactive MuJoCo Studio Simulation (Optional)

With `mujoco>=4.0.1` and `mujoco-studio-wasm` installed (`pip install ".[studio]"`), the workspace loads directly into MuJoCo Studio via [sim_plugin.py](sim_plugin.py) and [viewer_plugin.py](viewer_plugin.py), including live scramble-seed selection, **Test Drop Recovery**, and 1-click **Arm 1 Wrist Cam** / **Arm 2 Wrist Cam** POVs.

---

## Deploying to Physical SO-ARM101 Hardware on Linux

When moving this repo onto your Linux robot laptop:

1. **Install Hardware Serial & Camera Dependencies:**
   ```bash
   pip install ".[hardware]"
   sudo usermod -aG dialout,video "$USER"   # Log out & back in for /dev/ttyACM* & /dev/video* access
   ```
2. **Physical Workbench Alignment (Matches Simulation Exactly):**
   - Clamp **Arm 1 (Left / Holder)** and **Arm 2 (Right / Twister)** on the **same front edge** of your workbench, both facing forward (`+X`), spaced **`12.0 in` (`305 mm`) center-to-center** (`Y = +152.5 mm` and `Y = -152.5 mm`).
   - Confirm both **official SO-ARM101 wrist camera mounts** ride on **TOP (`+Z`)** of each wrist at neutral pose, and calibrate both gripper servos so neutral (`2048`) holds both crank arms vertical (`12:00`, `57.0 mm` pad-to-pad span).
3. **Reuse the Core Solver Modules Directly on Hardware:**
   - **Canonical Cube State & Kociemba Solver:** [sim/rubiks_cube_6face.py](sim/rubiks_cube_6face.py) (`cubies_to_kociemba_facelets`, `solve_cubies_kociemba`) works identically when fed 54 sticker colors scanned from your two wrist cameras.
   - **In-Air Dual-Arm Trajectory Planner:** [sim/rubiks_dual_planner.py](sim/rubiks_dual_planner.py) (`compile_move_plan`, `compute_dual_rubiks_kinematics`, `build_recovery_pickup_waypoints`) compiles any WCA move sequence into camera-safe `ROLL_N90`, `YAW_CW/CCW`, and `TWIST` primitives.
   - **5-DOF Damped-Least-Squares IK & Controller:** [sim/controllers.py](sim/controllers.py) (`SO101ArmIK`, `PickPlaceController`) maps Cartesian Twist Station targets to joint angles (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) while accounting for SO-ARM101's `+38.8 mm` shoulder anchor offset.

---

## Repository Structure

| Path | Description |
|---|---|
| `sim/rubiks_cube_6face.py` | 26-cubie all-6-faces physically twistable MuJoCo cube + WCA/Kociemba 54-sticker state engine |
| `sim/rubiks_dual_planner.py` | 24-orientation shortest-path BFS planner (100% in-air `ROLL_N90` & `YAW`), Kociemba compiler, & 2-tier drop recovery |
| `sim/controllers.py` | 5-DOF Jacobian IK (`SO101ArmIK`), closed-loop custody/drop monitor, & live Kociemba re-planning |
| `sim/scene_builder.py` | Side-by-side dual SO-ARM101 workbench `MjSpec` builder (`305 mm` spacing, top-mounted wrist cameras) |
| `sim/gripper_models.py` | MuJoCo `MjSpec` attachment for Cube Claw v2 (or stock SO-101 jaw) preserving official camera mounts |
| `sim/verify_cube_solver.py` | Automated 7-episode physics, clearance, & drop-recovery verification suite |
| `sim_plugin.py` / `viewer_plugin.py` / `messages.py` | Interactive MuJoCo Studio live solver simulation & HUD plugins |
| `docs/Rubiks_Cube_Claw_Assembly_Manual.pdf` | **14-page LEGO / IKEA style assembly manual PDF** (includes 1:1 screw gauge on Page 14) |
| `BOM.md` | Complete fastener, grip pad, & 3D-print bill of materials (`1×` & `2×` claws) |
| `cad/src/cube_claw.py` & `cad/lib/so101_interface.py` | Parametric `build123d` CAD source for Cube Claw v2 and verified SO-ARM101 wrist/STS3215 interfaces |
| `cad/STL/cube_claw_print_pack/` | 10 bed-flat, supports-OFF STLs ready for FDM slicing |
| `cad/STEP/cube_claw.step` | Validated B-Rep STEP assembly |
| `assets/grippers/cube_claw/` | Watertight meter-scale simulation STLs for Cube Claw v2 |
| `assets/robotstudio_so101/` | Base SO-ARM101 MuJoCo model & official meshes (see `assets/robotstudio_so101/LICENSE`) |

### Regenerating CAD, STLs, or the PDF Manual

```bash
# 1. Rebuild STEP, sim meshes, and bed-flat print STLs (requires build123d)
python cad/src/cube_claw.py
python cad/export_sim_meshes.py
python cad/export_cube_claw_print_stls.py

# 2. Regenerate the 14-page LEGO/IKEA PDF manual (requires mujoco + pillow)
python cad/render_cube_claw_assembly_guide.py
python cad/annotate_cube_claw_assembly_guide.py
```

---

## Credits

- Base robot kinematics, MJCF, and wrist camera mount mesh adapted from [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0, see [assets/robotstudio_so101/LICENSE](assets/robotstudio_so101/LICENSE)).
- Two-phase 3×3 Rubik's Cube optimal solver powered by Herbert Kociemba's algorithm via [`kociemba`](https://pypi.org/project/kociemba/).
