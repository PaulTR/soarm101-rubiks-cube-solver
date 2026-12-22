# Rubiks Cube Claw — Bill of Materials & 3D-Print Checklist

To enable reliable single-layer Rubik's Cube manipulation on two **SO-ARM101** arms, this project uses the custom **Cube Claw v2** geared 4-bar parallel gripper:

- **100% FDM 3D-printable (Supports OFF)** in PLA+ or PETG (`79.4 g` per claw; `158.8 g` for both arms).
- **Zero extra motors or wiring:** Reuses each arm's stock 12 V Feetech STS3215 servo and dual aluminum horns (`25T` spline + rear idler).
- **Zero specialty inserts or bearings:** Uses **16 built-in captive M3 nut slots** accepting everyday **`M3 × 16 mm`** bolts (any `M3 × 12` to `M3 × 20 mm` fits) — no `M3 × 55 mm` bolts, no brass heat-set inserts, no `683ZZ` bearings.
- **Official SO-ARM101 Wrist Camera Mount on BOTH arms:** An integral `-Y` boss pad mounts the stock `wrist_roll_follower_so101_camera_mount.stl` directly on top of both wrists.

> **Step-by-Step Illustrated Instructions:** Download or print the **[14-Page LEGO / IKEA Assembly Manual (PDF)](docs/Rubiks_Cube_Claw_Assembly_Manual.pdf)** (includes a **1:1 actual-size millimeter screw gauge** on Page 14).

---

## Hardware Bill of Materials (`1×` Claw vs. `2×` Dual-Arm Setup)

| Category | Item | Spec | Qty (`1×` Claw) | Qty (`2×` Dual-Arm) | Approx. Cost | Where Used |
|---|---|---|---:|---:|---:|---|
| **Actuator (Stock)** | Feetech STS3215 12V Servo + Dual 25T/Idler Aluminum Horns | 30 kg·cm, 12V serial bus | 1 *(reuse)* | 2 *(reuse)* | \$0 (stock) | Reused directly from your two SO-ARM101 wrists |
| **Screws (Stock)** | `PA2.0 × 6 mm` (or `M2 × 6 mm`) Servo Case Screws | Included w/ STS3215 | 4 *(reuse)* | 8 *(reuse)* | \$0 (stock) | Secures STS3215 into open-front U-cradle (`4×` rear holes) |
| **Bolts (M3 short)** | **`M3 × 6 mm` SHCS / BHCS** | ISO 4762 / ISO 7380 | 12 | 24 | ~\$2 | `4×` wrist flange + `8×` dual aluminum horns per claw |
| **Bolts (M3 pivot)** | **`M3 × 16 mm` SHCS** *(any `M3 × 12`–`20 mm` fits)* | ISO 4762 | 16 | 32 | ~\$3 | `2×` slave spacer (snug) + `14×` moving 4-bar pivots (back off 1/4 turn) |
| **Bolts (Camera)** | **`M3 × 12 mm` SHCS** *(any `M3 × 10`–`16 mm` fits)* | ISO 4762 | 2 | 4 | ~\$1 | Bolts stock SO-ARM101 camera mount onto `-Y` base boss pad |
| **Locknuts (M3)** | **M3 Nylon-Insert Locknuts (Nyloc)**\* | DIN 985 (`5.5 mm` AF) | 16 | 32 | ~\$3 | Drops into the 16 captive pivot & spacer nut slots (blue ring INWARD) |
| **Hex Nuts (M3)** | **Standard M3 Hex Nuts** | DIN 934 (`5.5 mm` AF, `2.4 mm` thick) | 2 | 4 | <\$1 | Drops into the 2 captive `-Y` camera boss nut slots |
| **Washers (Optional)** | `M3 × 7 × 0.5 mm` Flat Washers | DIN 125 | 14 | 28 | ~\$2 | Optional under moving pivot bolt heads for smoother linkage sweep |
| **Grip Pads** | **Shore 30A–40A Silicone Sheet (`2.0 mm`) + 3M 467MP** | Cut to `24.0 × 13.5 mm` | 2 pads | 4 pads | ~\$6 | Recessed `0.8 mm` jaw pockets *(or print `10_optional_tpu_pad_x2.stl` in TPU)* |
| **Wrist Camera (Stock)** | Official SO-ARM101 Camera Mount + `32 × 32 mm` UVC Camera | `wrist_roll_follower_so101_camera_mount.stl` | 1 *(reuse/print)* | 2 *(reuse/print)* | \$0 (stock) | Reuses stock SO-101 mount on both arms; mounts camera-side **UP** |

*\*Don't have M3 DIN 985 nylocs on hand? Standard M3 plain hex nuts (DIN 934) drop straight into every slot — tighten Step 4 (spacer) and Step 9 (camera mount) snug as-is, and on the 14 moving pivot bolts (Steps 5–7, backed off ¼ turn) add 1–2 turns of PTFE plumber's tape / dental floss on the threads or a tiny dab of clear nail polish on the exposed nut/bolt tip after adjusting (avoid pooling liquid Loctite directly onto PLA/PETG).*

**Total non-stock fastener & pad cost for BOTH arms: ~\$10–\$16.**

---

## 3D-Printed Parts Checklist (Print 2 Sets for Dual-Arm)

All ready-to-slice STLs are in [cad/STL/cube_claw_print_pack/](cad/STL/cube_claw_print_pack/), pre-oriented dead-flat on `Z = 0` for **Supports OFF** (`0.20 mm` layer height, `4` perimeters, `30%` gyroid infill, PLA+ or PETG):

| STL File | Qty / Claw | Qty (2 Arms) | Mass / Claw | Notes |
|---|---:|---:|---:|---|
| [01_base_cradle_x1.stl](cad/STL/cube_claw_print_pack/01_base_cradle_x1.stl) | 1 | 2 | 47.7 g | Includes 6 captive M3 pivot slots + `-Y` stock SO-101 camera boss |
| [02_master_crank_front_x1.stl](cad/STL/cube_claw_print_pack/02_master_crank_front_x1.stl) | 1 | 2 | 2.0 g | Raised `Ø21 mm` horn boss faces INWARD |
| [03_master_crank_rear_x1.stl](cad/STL/cube_claw_print_pack/03_master_crank_rear_x1.stl) | 1 | 2 | 2.0 g | Flat counterbored side faces OUTWARD |
| [04_slave_crank_front_x1.stl](cad/STL/cube_claw_print_pack/04_slave_crank_front_x1.stl) | 1 | 2 | 2.0 g | Rectangular key pocket faces INWARD |
| [05_slave_crank_rear_x1.stl](cad/STL/cube_claw_print_pack/05_slave_crank_rear_x1.stl) | 1 | 2 | 2.0 g | Rectangular key pocket faces INWARD |
| [06_slave_spacer_x1.stl](cad/STL/cube_claw_print_pack/06_slave_spacer_x1.stl) | 1 | 2 | 2.2 g | Tall anti-twist pegs + 2 top captive M3 nut slots |
| [07_idler_link_x4.stl](cad/STL/cube_claw_print_pack/07_idler_link_x4.stl) | **4** | **8** | 3.2 g | 4 identical outer parallel links per claw |
| [08_jaw_left_x1.stl](cad/STL/cube_claw_print_pack/08_jaw_left_x1.stl) | 1 | 2 | 9.2 g | Identical twin of `09_jaw_right`; point recessed pad pocket INWARD |
| [09_jaw_right_x1.stl](cad/STL/cube_claw_print_pack/09_jaw_right_x1.stl) | 1 | 2 | 9.2 g | 2 top-drop + 2 side-slide captive M3 nut slots per jaw |
| [10_optional_tpu_pad_x2.stl](cad/STL/cube_claw_print_pack/10_optional_tpu_pad_x2.stl) *(optional)* | 2 | 4 | 1.6 g | Shore 85A–95A TPU (skip if cutting `2.0 mm` Shore 30A silicone sheet) |
| **Stock SO-101 Camera Mount** *(if needed)* | 1 | 2 | ~8.5 g | [wrist_roll_follower_so101_camera_mount.stl](assets/robotstudio_so101/assets/wrist_roll_follower_so101_camera_mount.stl) |

---

## Key Mechanical Dimensions

- **Nominal Parallel Span (`12:00` neutral):** `57.0 mm` inner pad-to-pad (`39–75 mm` dead-parallel travel).
- **Single-Layer Pad Footprint:** `14.0 mm` (Z approach) × `26.0 mm` (Y width) — clamps a single `19 mm` layer cleanly with `+2.5 mm/side` clearance from adjacent rotating rows.
- **Wrist Pedestal:** Verified SO-ARM101 `Ø24.0 × 5.0 mm` pedestal + open `Ø22.6 mm` top bolt well + unobstructed `-Y` Molex `5264-3P` bus cable cutout ([cad/lib/so101_interface.py](cad/lib/so101_interface.py)).
