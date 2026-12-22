"""Cube Claw v2: Geared 4-Bar Parallelogram Single-Layer Rubik's Cube Gripper.

100% real-world FDM 3D-printable (supports OFF, 0.4 mm nozzle, PLA+/PETG),
driven by 1x stock Feetech STS3215 servo using ONLY M3/M2 bolts + locknuts
(zero brass heat-set inserts, zero 683ZZ bearings):

- Standard SO-ARM101 Ø24.0 mm cylindrical wrist_roll pedestal (Z = 0..5.0 mm)
  clearing wrist_roll_pitch_so101_v2 across ±160° roll, with an open Ø22.6 mm
  vertical bolt-access well so all 4x M3x6 wrist bolts drop in before servo install.
- Vertical open-top STS3215 U-cradle (shaft at X=+18.10, Y=-0.70, Z=58.00 mm)
  with 4x recessed PA2.0/M2x6 rear side screws, sticker/wire-block pockets, and
  100% unobstructed -Y Molex 5264-3P bus cable window below the rear idler horn.
- Dead-concentric (X=0, Y=0) dual-shear geared 4-bar parallelogram drive:
  * Offset Y_SERVO = -0.70 mm centers the asymmetric (+18.95 / -17.55 mm)
    STS3215 front+rear aluminum horns to exact ±18.25 mm!
  * Master Geared Cranks (+18.10, 58.0) bolt directly to BOTH front 25T horn &
    rear idler horn (37.10 mm clevis span, 8x M3x6 on Ø14 mm PCD).
  * Meshed 20-deg involute gear sectors (m=2.0 mm, Z=18, C=36.20 mm, 0.15 mm/flank
    backlash) drive mirrored Slave Geared Cranks (-18.10, 58.0) tied with a
    keyed anti-twist spacer + M3x50 bolt & locknut.
  * Outboard parallel idler links (±36.10, 58.0, L=30.0 mm) keep both jaws dead-
    parallel across a 50..74 mm stroke (tangent-centered at θ=0° for 57.0 mm cube
    grasp -> dZ = 0.00 mm at 57 mm, only 1.23 mm over full 50..74 mm stroke!).
- Precision single-layer Rubik's cube contact pads:
  * 14.0 mm tall x 26.0 mm wide x 6.5 mm thick (0.8 mm recess for 24.0 x 13.5 x
    2.0 mm Shore 30A silicone strips; ZERO proud registration lips).
  * Leaves >= 2.75-3.25 mm margin per side on a 19.0 mm layer, 6.0 mm seam
    clearance on orthogonal 2-layer holds, and R=37.3 mm swept radius strictly
    inside the cube's 40.31 mm rotating corner circle!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadgen import build123d as bd
from cadgen import step
from lib.so101_interface import (
    CLEVIS_ARM_THK,
    CLEVIS_PAD_IDLER,
    CLEVIS_PAD_SPLINE,
    HORN_CENTER_HOLE_D,
    HORN_HOLE_D,
    HORN_PAD_OD,
    HORN_PCD,
    M3_CLEAR,
    M3_HEAD_CBORE,
    M3_PIVOT_SLIP,
    STS_CLEARANCE,
    STS_SHAFT_FROM_REAR,
    STS_WID,
    make_involute_gear_sector,
    make_sts3215_assembly,
    make_sts3215_cradle_cutouts,
    make_sts3215_open_cradle,
    make_teardrop_bore,
    make_wrist_pedestal,
    make_wrist_pedestal_cutouts,
)

# =============================================================================
# Parametric Constants (mm) — Single Source of Truth for CAD & MuJoCo
# =============================================================================
# Gear & 4-bar pivot layout (symmetric around X = 0, Y = 0)
GEAR_MODULE = 2.0
GEAR_TEETH = 18
GEAR_CENTER_DIST = 36.20               # m*Z + 0.20 mm FDM mesh clearance
X_MASTER = +GEAR_CENTER_DIST / 2.0     # +18.10 mm (STS3215 shaft)
X_SLAVE = -GEAR_CENTER_DIST / 2.0      # -18.10 mm (M3x50 slave pivot)
DX_PARALLELOGRAM = 18.00               # Outboard secondary pivot spacing
X_SEC_L = X_MASTER + DX_PARALLELOGRAM  # +36.10 mm
X_SEC_R = X_SLAVE - DX_PARALLELOGRAM   # -36.10 mm

Z_MAIN = 58.00                         # Gear & 4-bar base pivot height
Z_FLOOR = 22.59                        # Servo bay floor (Z_MAIN - STS_SHAFT_FROM_REAR - 0.30)
LINK_LENGTH = 30.00                    # 4-bar crank & idler center-to-center length
Z_JAW_PIV_NOMINAL = Z_MAIN + LINK_LENGTH  # 88.00 mm at θ = 0° (57.0 mm grasp)

# Y-stacking (dead symmetric around Y = 0!)
# Servo midplane offset -0.70 mm centers the +19.25 / -17.85 clevis pads to exact ±18.55 mm!
Y_SERVO = -0.5 * (CLEVIS_PAD_SPLINE + CLEVIS_PAD_IDLER)  # -0.70 mm
Y_PAD_INNER = 0.5 * (CLEVIS_PAD_SPLINE - CLEVIS_PAD_IDLER)  # 18.55 mm (37.10 mm span)
Y_BASE_EAR_HALF = 19.80                # Base pivot tower half-width (39.60 mm)
Y_CHEEK_INNER = 20.20                  # Inner face of rotating gears/cranks/idlers (0.40 mm gap)
CHEEK_THK = 4.00                       # Gear & link cheek thickness (8.00 mm total dual-shear face)
Y_CHEEK_OUTER = Y_CHEEK_INNER + CHEEK_THK  # 24.20 mm (48.40 mm total outer width)
Y_JAW_BRIDGE_HALF = 19.75              # Jaw bridge half-width (0.45 mm/side running clearance)

# Servo cradle cheek wall parameters
CRADLE_CHEEK_THK = 3.20
CRADLE_M2_GRIP = 2.40
CRADLE_BACK_WALL = 3.50
CRADLE_SIDE_WALL = 3.20

# Keyed anti-twist spacer on Slave crank midpoint
SPACER_R_FROM_PIVOT = 15.00
SPACER_Z = Z_MAIN + SPACER_R_FROM_PIVOT  # 73.00 mm
SPACER_SIZE = 10.00                    # 10x10 mm bar (2.15 mm walls flanking M3 captive nut slots)
SPACER_KEY_W = 4.60
SPACER_KEY_H = 5.60
SPACER_KEY_DEPTH = 1.60
SPACER_KEY_CLEAR = 0.15

# Captive M3 nut traps at Y = ±14.45 mm (eliminates hard-to-find M3x55 through-bolts!)
# Works with everyday M3x12..M3x20 SHCS + DIN 985 Nylocs (M3x16 recommended) from both sides,
# while still keeping full through-bores open if longer bolts are ever desired.
Y_NUT_CENTER = 14.45                   # 3.15-3.50 mm solid bearing wall outboard of nut slot
NUT_SLOT_THK = 4.35                    # Fits 4.0 mm DIN 985 Nyloc or 2.4 mm plain hex nut
NUT_SLOT_AF = 5.70                     # 5.50 mm M3 nut across-flats + 0.20 mm FDM slip clearance
NUT_CORNER_R = NUT_SLOT_AF / math.sqrt(3.0)  # 3.29 mm hex circumradius

# Official SO-ARM101 Wrist Camera Mount Interface (drop-in for wrist_roll_follower_so101_camera_mount.stl!)
# Zero custom bracket piece needed: integral 45°-ramped boss pad on -Y at exact stock Y = -24.17 mm
# with exact measured 2-hole pattern (-4.492, +3.084 mm @ Z = 24.30 mm) + 2x captive M3 hex nut slots.
SO101_CAM_Y_FACE = -24.17              # Exact mating plane of official SO-101 camera mount STL
SO101_CAM_X1 = -4.492                  # Measured left mounting hole center
SO101_CAM_X2 = +3.084                  # Measured right mounting hole center (7.576 mm pitch)
SO101_CAM_Z = 24.302                   # Measured mounting hole Z height (9+ mm clear below gears!)
SO101_CAM_NUT_Y = -20.80               # Captive M3 hex nut center (2.80 mm slot, accepts M3x10..16!)
SO101_CAM_NUT_THK = 2.80               # Standard DIN 934 M3 hex nut (2.4 mm) + 0.4 mm slip clearance

# Single-layer Rubik's cube jaw paddle geometry (nominal grasp = 57.0 mm at θ = 0°)
CUBE_HALF_NOMINAL = 28.50              # 57.0 mm standard 3x3 Rubik's cube
JAW_BRIDGE_Z_MIN = 83.00               # Flat print bottom of jaw paddle (6.0 mm clear of spacer)
JAW_BRIDGE_Z_MAX = 93.00               # Top of jaw pivot bridge
NECK_STEP_OUT_X = 4.00                 # Radial relief behind pad (X_neck = 32.50 mm @ 57 mm)
PAD_Z_START = 104.00                   # 2.0 mm below cube top face (Z_cube_top = 102.0 mm)
PAD_HEIGHT_Z = 14.00                   # 14.0 mm backing (leaves >= 2.5-3.0 mm seam margin!)
PAD_Z_END = PAD_Z_START + PAD_HEIGHT_Z  # 118.00 mm total gripper tip length
PAD_WIDTH_Y = 26.00                    # Narrow single-layer/2-layer-safe paddle width
PAD_THK_X = 6.50                       # Rigid pad thickness (37.3 mm swept R < 40.31 mm cube corner!)
SILICONE_W_Y = 24.00                   # 24.0 x 13.5 x 2.0 mm Shore 30A silicone pad recess
SILICONE_H_Z = 13.50
SILICONE_RECESS_X = 0.80

SHAFT_POS = (X_MASTER, Y_SERVO, Z_MAIN)

# Visual colors (plain RGB tuples so module import stays lazy — zero kernel load!)
COL_BASE = (0.84, 0.86, 0.89)
COL_MASTER = (0.95, 0.45, 0.12)
COL_SLAVE = (0.88, 0.36, 0.10)
COL_IDLER = (0.24, 0.52, 0.82)
COL_SPACER = (0.26, 0.28, 0.32)
COL_JAW_L = (0.96, 0.50, 0.14)
COL_JAW_R = (0.90, 0.40, 0.10)


def _xz_gear_to_world(
    gear_xy: bd.Part,
    cx: float,
    cz: float,
    y_min: float,
) -> bd.Part:
    """Map an XY-plane gear (extruded Z=0..thk) onto the XZ plane at (cx, cz), Y=y_min..y_min+thk.

    Using RotX(+90°): (x, y, z) -> (x, -z, y), so:
    - gear +X -> world +X
    - gear +Y -> world +Z
    - gear Z in [0, thk] -> world Y in [y_min, y_min + thk] when translated by (cx, y_min + thk, cz).
    """
    thk = gear_xy.bounding_box().size.Z
    return gear_xy.moved(bd.Location((cx, y_min + thk, cz), (90.0, 0.0, 0.0)))


def _crank_arm_plate(
    cx: float,
    cz: float,
    y0: float,
    thk: float,
    arm_w: float = 8.6,
    top_r: float = 5.2,
    bot_r: float = 11.5,
) -> bd.Part:
    """Create the vertical crank arm plate in XZ spanning Y = y0 .. y0 + thk."""
    plane = bd.Plane(
        origin=bd.Vector(cx, y0, cz),
        x_dir=bd.Vector(1.0, 0.0, 0.0),
        z_dir=bd.Vector(0.0, 1.0, 0.0),
    )
    # Note: Plane(x=+X, z=+Y) has local y_dir = z x x = +Y x +X = -Z!
    # So to place +Z along local +Y, set x_dir=(-1,0,0), z_dir=(0,1,0) -> y_dir = +Z.
    # Cleaner: use x_dir=(1,0,0), z_dir=(0,-1,0) -> y_dir = (0,-1,0)x(1,0,0) = (0,0,+1) = +Z!
    plane_xz = bd.Plane(
        origin=bd.Vector(cx, y0 + thk, cz),
        x_dir=bd.Vector(1.0, 0.0, 0.0),
        z_dir=bd.Vector(0.0, -1.0, 0.0),
    )
    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane_xz):
            bd.Circle(bot_r)
            with bd.Locations((0.0, LINK_LENGTH)):
                bd.Circle(top_r)
            with bd.Locations((0.0, LINK_LENGTH / 2.0)):
                bd.Rectangle(arm_w, LINK_LENGTH)
        bd.extrude(amount=thk)
    return bp.part


def _make_top_nut_slot(
    cx: float,
    cz: float,
    y_center: float,
    z_top: float,
    slot_thk: float = NUT_SLOT_THK,
) -> bd.Part:
    """Support-free vertical top-drop captive M3 hex/nyloc nut pocket (+Z entry, 0° overhang).

    Bottom 120° V-cradle matches the lower two hex facets of an M3 nut so the nut
    auto-centers dead-on (cx, cz) and locks against rotation.
    """
    hw = NUT_SLOT_AF / 2.0
    r = NUT_CORNER_R
    plane_xz = bd.Plane(
        origin=bd.Vector(0.0, y_center + slot_thk / 2.0, 0.0),
        x_dir=bd.Vector(1.0, 0.0, 0.0),
        z_dir=bd.Vector(0.0, -1.0, 0.0),
    )
    pts = [
        (cx - hw, z_top),
        (cx - hw, cz - r * 0.5),
        (cx, cz - r),
        (cx + hw, cz - r * 0.5),
        (cx + hw, z_top),
    ]
    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane_xz):
            bd.Polygon(*pts, align=None)
        bd.extrude(amount=slot_thk)
    return bp.part


def _make_side_nut_slot(
    cx: float,
    cz: float,
    y_center: float,
    side_x: float,
    x_open: float,
) -> bd.Part:
    """Support-free horizontal side-entry captive M3 nut slot with 45° pitched ceiling roof.

    Slides in along -side_x from the open outer bridge face `x_open` to stop dead-on `cx`,
    locking nut flats top/bottom at cz ± NUT_SLOT_AF/2 with zero >45° overhangs.
    """
    hy = NUT_SLOT_THK / 2.0
    hz = NUT_SLOT_AF / 2.0
    ridge_half = 0.175
    z_bot = cz - hz
    z_top_flat = cz + hz
    z_apex = z_top_flat + (hy - ridge_half)  # Exact 45° roof slopes!

    x_inner = cx - side_x * NUT_CORNER_R
    x_start = min(x_inner, x_open)
    x_len = abs(x_open - x_inner)

    plane_yz = bd.Plane(
        origin=bd.Vector(x_start, 0.0, 0.0),
        x_dir=bd.Vector(0.0, 1.0, 0.0),
        z_dir=bd.Vector(1.0, 0.0, 0.0),
    )
    pts_yz = [
        (y_center - hy, z_bot),
        (y_center + hy, z_bot),
        (y_center + hy, z_top_flat),
        (y_center + ridge_half, z_apex),
        (y_center - ridge_half, z_apex),
        (y_center - hy, z_top_flat),
    ]
    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane_yz):
            bd.Polygon(*pts_yz, align=None)
        bd.extrude(amount=x_len)
    return bp.part


# =============================================================================
# 1. Base Housing (Wrist Pedestal + Open-Top STS3215 U-Cradle + 3 Pivot Towers)
# =============================================================================
def build_base_housing() -> bd.Part:
    """Single-solid base cradle: SO-101 pedestal + open-top STS3215 cradle + 3 pivot towers.

    Prints upright flat on Z = 0 with supports OFF (<= 46° pedestal flare,
    teardrop horizontal M2 & M3 bores, open +Z servo bay & Ø22.6 mm wrist bolt well).
    """
    servo_x_outer = X_MASTER + STS_WID / 2.0 + STS_CLEARANCE  # +30.81 mm
    wing_x_outer = X_SEC_L + 5.50                             # +41.60 mm

    # 1. Standard SO-101 Ø24.0 mm wrist pedestal flaring <= 48° up to Z = Z_FLOOR
    #    68.2 mm X-width matches cradle outer edge (+34.01 mm) with ZERO step overhang!
    pedestal = make_wrist_pedestal(
        flare_to_x=68.2,
        flare_to_y=2.0 * Y_BASE_EAR_HALF,
        z_floor=Z_FLOOR,
        flare_center_x=0.0,
        flare_center_y=0.0,
        fillet_r=4.0,
        z_well_top=80.0,
    )

    # 2. Open-top STS3215 U-cradle (shaft along +Y, body extending along -Z to Z_FLOOR)
    #    Use 0.5 mm overlap into the already-solid 17.6 mm pedestal deck -> ZERO overhanging shelf at Z=19 mm!
    cradle = make_sts3215_open_cradle(
        shaft_pos=SHAFT_POS,
        shaft_axis="+Y",
        body_dir="-Z",
        cheek_thk=CRADLE_CHEEK_THK,
        m2_grip_thk=CRADLE_M2_GRIP,
        back_wall=0.5,
        side_wall=CRADLE_SIDE_WALL,
        side_walls="both",
        include_front_m2=False,
        teardrop_apex="+Z",
    )

    with bd.BuildPart() as bp:
        bd.add(pedestal)
        bd.add(cradle)

        # 3. Left (+X) & Right (-X) outboard secondary idler pivot towers (X = ±36.10, Z = 58.0)
        #    Rise smoothly at <= 25° directly off the pedestal top deck at Z_FLOOR (ZERO flat overhangs!)
        plane_xz = bd.Plane(
            origin=bd.Vector(0.0, Y_BASE_EAR_HALF, 0.0),
            x_dir=bd.Vector(1.0, 0.0, 0.0),
            z_dir=bd.Vector(0.0, -1.0, 0.0),
        )
        for side in (+1.0, -1.0):
            x_piv = side * X_SEC_L
            x_in_bot = side * 26.0
            x_in_top = side * servo_x_outer
            x_out_bot = side * 34.0
            x_out_top = side * wing_x_outer

            pts = [
                (x_in_bot, Z_FLOOR - 1.5),
                (x_out_bot, Z_FLOOR),
                (x_out_top, Z_MAIN - 8.0),
                (x_out_top, Z_MAIN),
                (x_in_top, Z_MAIN),
                (x_in_top, Z_FLOOR),
                (x_in_bot, Z_FLOOR),
            ]
            if side < 0:
                pts = list(reversed(pts))
            with bd.BuildSketch(plane_xz):
                bd.Polygon(*pts, align=None)
                with bd.Locations((x_piv, Z_MAIN)):
                    bd.Circle(5.5)
            bd.extrude(amount=2.0 * Y_BASE_EAR_HALF)

        # 5. Rigid Slave gear pivot tower at (X = -18.10, Z = 58.0), Y = ±19.80 mm
        #    Overlap 1.0 mm into deck below Z_FLOOR for clean manifold boolean union.
        slave_w = 12.6
        with bd.BuildSketch(plane_xz):
            with bd.Locations((X_SLAVE, (Z_FLOOR - 1.0 + Z_MAIN) / 2.0)):
                bd.Rectangle(slave_w, Z_MAIN - (Z_FLOOR - 1.0))
            with bd.Locations((X_SLAVE, Z_MAIN)):
                bd.Circle(slave_w / 2.0)
            # Lower stiffening web bridging Slave tower (-18.1) to -X Idler tower (-36.1)
            with bd.Locations((-27.1, Z_FLOOR + 6.5)):
                bd.Rectangle(18.0, 15.0)
        bd.extrude(amount=2.0 * Y_BASE_EAR_HALF)

        # 6. Front (+Y) and Rear (-Y) lower side rails tying Slave tower to Servo cradle
        #    (keeps central Ø22.6 mm wrist bolt access well 100% unobstructed!)
        for sy in (-1.0, 1.0):
            y_rail_c = sy * (Y_BASE_EAR_HALF - 2.0)
            with bd.Locations((-6.5, y_rail_c, Z_FLOOR + 7.0)):
                bd.Box(24.0, 4.0, 14.0)

        # 6b. Official SO-ARM101 wrist camera mount boss pad on -Y (drop-in for stock
        #     `wrist_roll_follower_so101_camera_mount.stl` at exact Y = -24.17 mm!).
        #     45° underside bevel tapers cleanly into the pedestal flare (supports OFF!),
        #     and stops at X = +6.4 mm (leaving the X = +7.85 rear M2 servo bore unobstructed).
        pad_x0, pad_x1 = -11.50, +6.40
        pad_y_in = -Y_BASE_EAR_HALF + 3.0  # -16.80 mm (overlaps solidly into rear rail)
        pad_z_top = 32.80
        pad_z_flat_bot = 19.40
        pad_z_ramp_bot = pad_z_flat_bot - abs(SO101_CAM_Y_FACE - (-Y_BASE_EAR_HALF))  # ~15.03 mm (45°!)
        plane_yz_cam = bd.Plane(
            origin=bd.Vector(pad_x0, 0.0, 0.0),
            x_dir=bd.Vector(0.0, 1.0, 0.0),
            z_dir=bd.Vector(1.0, 0.0, 0.0),
        )
        with bd.BuildSketch(plane_yz_cam):
            bd.Polygon(
                (SO101_CAM_Y_FACE, pad_z_top),
                (pad_y_in, pad_z_top),
                (pad_y_in, pad_z_ramp_bot),
                (-Y_BASE_EAR_HALF + 1.0, pad_z_ramp_bot),
                (SO101_CAM_Y_FACE, pad_z_flat_bot),
                align=None,
            )
        bd.extrude(amount=pad_x1 - pad_x0)

        # 7. Subtract clean teardrop M3_PIVOT_SLIP (Ø3.25 mm) bores + captive M3 nut traps
        #    through all 3 base pivot towers (accepts standard M3x12..M3x20 + Nylocs from each side!)
        for px in (X_SLAVE, X_SEC_L, X_SEC_R):
            bd.add(
                make_teardrop_bore(
                    radius=M3_PIVOT_SLIP / 2.0,
                    height=2.0 * Y_BASE_EAR_HALF + 6.0,
                    axis="+Y",
                    apex_dir="+Z",
                    center=(px, 0.0, Z_MAIN),
                ),
                mode=bd.Mode.SUBTRACT,
            )
            for sy in (-1.0, +1.0):
                bd.add(
                    _make_top_nut_slot(px, Z_MAIN, sy * Y_NUT_CENTER, Z_MAIN + 8.0),
                    mode=bd.Mode.SUBTRACT,
                )

        # 7b. Exact 2-hole official SO-ARM101 camera mount interface on -Y boss pad
        #     ((-4.492, 24.302) & (+3.084, 24.302) mm) + 2x top-drop captive M3 hex nut slots!
        for cx_cam in (SO101_CAM_X1, SO101_CAM_X2):
            bd.add(
                make_teardrop_bore(
                    radius=M3_CLEAR / 2.0,
                    height=13.0,
                    axis="+Y",
                    apex_dir="+Z",
                    center=(cx_cam, -19.0, SO101_CAM_Z),
                ),
                mode=bd.Mode.SUBTRACT,
            )
            bd.add(
                _make_top_nut_slot(
                    cx_cam,
                    SO101_CAM_Z,
                    SO101_CAM_NUT_Y,
                    pad_z_top + 1.5,
                    slot_thk=SO101_CAM_NUT_THK,
                ),
                mode=bd.Mode.SUBTRACT,
            )

        # 8. Re-subtract exact STS3215 open-bay pocket + boss reliefs + Molex window + M2 holes
        #    so no adjacent tower/deck geometry ever intrudes into the servo bay!
        bd.add(
            make_sts3215_cradle_cutouts(
                shaft_pos=SHAFT_POS,
                shaft_axis="+Y",
                body_dir="-Z",
                cheek_thk=CRADLE_CHEEK_THK,
                m2_grip_thk=CRADLE_M2_GRIP,
                include_front_m2=False,
                open_front_extra=35.0,
                cable_window_depth=14.0,
                teardrop_apex="+Z",
            ),
            mode=bd.Mode.SUBTRACT,
        )

        # 9. Re-subtract canonical SO-101 wrist pedestal bolt holes, chimneys, & Ø22.6 mm access well
        bd.add(
            make_wrist_pedestal_cutouts(
                z_floor=Z_FLOOR,
                z_well_top=80.0,
            ),
            mode=bd.Mode.SUBTRACT,
        )

    part = bp.part
    part.label = "cube_claw_base_cradle"
    part.color = bd.Color(*COL_BASE)
    return part


# =============================================================================
# 2. Master Geared Crank Cheeks (Front +Y & Rear -Y, Dual-Shear STS3215 Horns)
# =============================================================================
def build_master_crank(side: str = "front") -> bd.Part:
    """Build Front (+Y) or Rear (-Y) Master Geared Crank bolted directly to STS3215 horn.

    - Prints dead-flat on XY bed (outer face down, raised Ø21.0 mm horn boss up -> supports OFF!).
    - Raised Ø21.0 mm seating boss at Y = ±18.55 mm (37.10 mm dual-shear span across horns).
    - Stepped outer gear & crank plane at Y = ±20.20 .. ±24.20 mm (4.00 mm thick).
    - 4x Ø3.40 mm holes on Ø14.0 mm PCD with Ø6.20 mm outer counterbores leaving exact
      3.80 mm grip for M3x6 horn bolts + Ø6.20 mm center spline-screw clearance hole.
    """
    is_front = side == "front"
    y_min = Y_CHEEK_INNER if is_front else -Y_CHEEK_OUTER
    y_pad_min = Y_PAD_INNER if is_front else -Y_CHEEK_OUTER
    pad_h = Y_CHEEK_OUTER - Y_PAD_INNER  # 5.65 mm total from horn face to outer cheek face

    # 20-deg involute gear sector centered at 180° (pointing -X toward Slave gear!)
    gear_xy = make_involute_gear_sector(
        module=GEAR_MODULE,
        teeth=GEAR_TEETH,
        thickness=CHEEK_THK,
        sector_deg=110.0,
        center_angle_deg=180.0,
        backlash=0.15,
        phase_half_tooth=False,
        hub_radius=11.5,
        label=f"master_gear_{side}",
    )
    gear_w = _xz_gear_to_world(gear_xy, X_MASTER, Z_MAIN, y_min)
    arm_w = _crank_arm_plate(X_MASTER, Z_MAIN, y_min, CHEEK_THK)

    plane_y = bd.Plane(
        origin=bd.Vector(X_MASTER, y_pad_min, Z_MAIN),
        x_dir=bd.Vector(1.0, 0.0, 0.0),
        z_dir=bd.Vector(0.0, 1.0, 0.0),
    )

    with bd.BuildPart() as bp:
        bd.add(gear_w)
        bd.add(arm_w)

        # Raised Ø21.0 mm aluminum horn seating pad (inner face at Y = ±18.55 mm)
        with bd.BuildSketch(plane_y):
            bd.Circle(HORN_PAD_OD / 2.0)
        bd.extrude(amount=pad_h)

        # Center spline/idler screw clearance hole (Ø6.20 mm through)
        with bd.BuildSketch(plane_y.offset(-1.0)):
            bd.Circle(HORN_CENTER_HOLE_D / 2.0)
        bd.extrude(amount=pad_h + 2.0, mode=bd.Mode.SUBTRACT)

        # 4x M3 horn bolt clearance holes (Ø3.40 mm) + outer counterbores leaving 3.80 mm grip
        cb_depth = pad_h - CLEVIS_ARM_THK  # 5.65 - 3.80 = 1.85 mm
        y_cb_start = (Y_CHEEK_OUTER - cb_depth) if is_front else -Y_CHEEK_OUTER - 0.5
        plane_cb = bd.Plane(
            origin=bd.Vector(X_MASTER, y_cb_start, Z_MAIN),
            x_dir=bd.Vector(1.0, 0.0, 0.0),
            z_dir=bd.Vector(0.0, 1.0, 0.0),
        )
        for deg in (45.0, 135.0, 225.0, 315.0):
            rad = math.radians(deg)
            hx = (HORN_PCD / 2.0) * math.cos(rad)
            hz = (HORN_PCD / 2.0) * math.sin(rad)
            with bd.BuildSketch(plane_y.offset(-1.0)):
                with bd.Locations((hx, -hz)):
                    bd.Circle(HORN_HOLE_D / 2.0)
            bd.extrude(amount=pad_h + 2.0, mode=bd.Mode.SUBTRACT)

            if cb_depth > 0.2:
                with bd.BuildSketch(plane_cb):
                    with bd.Locations((hx, -hz)):
                        bd.Circle(M3_HEAD_CBORE / 2.0)
                bd.extrude(amount=cb_depth + 0.6, mode=bd.Mode.SUBTRACT)

        # Upper parallelogram jaw pivot bore (Ø3.25 mm slip fit at Z = Z_MAIN + L)
        plane_top = bd.Plane(
            origin=bd.Vector(X_MASTER, y_min - 1.0, Z_JAW_PIV_NOMINAL),
            x_dir=bd.Vector(1.0, 0.0, 0.0),
            z_dir=bd.Vector(0.0, 1.0, 0.0),
        )
        with bd.BuildSketch(plane_top):
            bd.Circle(M3_PIVOT_SLIP / 2.0)
        bd.extrude(amount=CHEEK_THK + 2.0, mode=bd.Mode.SUBTRACT)

    part = bp.part
    part.label = f"cube_claw_master_crank_{side}"
    part.color = bd.Color(*COL_MASTER)
    return part


# =============================================================================
# 3. Slave Geared Crank Cheeks (Front +Y & Rear -Y) + Keyed Anti-Twist Spacer
# =============================================================================
def build_slave_crank(side: str = "front") -> bd.Part:
    """Build Front (+Y) or Rear (-Y) Slave Geared Crank (meshed with Master at C=36.20 mm).

    - Prints dead-flat on XY bed (outer face down, inner key pocket facing up -> supports OFF!).
    - Plain Ø3.25 mm (M3_PIVOT_SLIP) base & upper pivot bores (zero bearings).
    - Inner rectangular anti-twist key pocket at Z = 73.0 mm + M3 tie-bolt hole locks
      Front & Rear Slave cheeks solidly to `slave_spacer`.
    """
    is_front = side == "front"
    y_min = Y_CHEEK_INNER if is_front else -Y_CHEEK_OUTER

    # Phase-shifted (+pi/Z) 20-deg involute gear sector centered at 0° (facing +X toward Master!)
    gear_xy = make_involute_gear_sector(
        module=GEAR_MODULE,
        teeth=GEAR_TEETH,
        thickness=CHEEK_THK,
        sector_deg=110.0,
        center_angle_deg=0.0,
        backlash=0.15,
        phase_half_tooth=True,
        hub_radius=11.5,
        label=f"slave_gear_{side}",
    )
    gear_w = _xz_gear_to_world(gear_xy, X_SLAVE, Z_MAIN, y_min)
    arm_w = _crank_arm_plate(X_SLAVE, Z_MAIN, y_min, CHEEK_THK)

    with bd.BuildPart() as bp:
        bd.add(gear_w)
        bd.add(arm_w)

        # Base pivot bore (Ø3.25 mm slip fit) & Upper jaw pivot bore (Ø3.25 mm slip fit)
        for pz in (Z_MAIN, Z_JAW_PIV_NOMINAL):
            plane_b = bd.Plane(
                origin=bd.Vector(X_SLAVE, y_min - 1.0, pz),
                x_dir=bd.Vector(1.0, 0.0, 0.0),
                z_dir=bd.Vector(0.0, 1.0, 0.0),
            )
            with bd.BuildSketch(plane_b):
                bd.Circle(M3_PIVOT_SLIP / 2.0)
            bd.extrude(amount=CHEEK_THK + 2.0, mode=bd.Mode.SUBTRACT)

        # Midpoint anti-twist M3 tie-bolt bore (Ø3.40 mm) at Z = SPACER_Z
        plane_m = bd.Plane(
            origin=bd.Vector(X_SLAVE, y_min - 1.0, SPACER_Z),
            x_dir=bd.Vector(1.0, 0.0, 0.0),
            z_dir=bd.Vector(0.0, 1.0, 0.0),
        )
        with bd.BuildSketch(plane_m):
            bd.Circle(M3_CLEAR / 2.0)
        bd.extrude(amount=CHEEK_THK + 2.0, mode=bd.Mode.SUBTRACT)

        # Inner-face rectangular anti-twist key pocket (facing toward Y = 0)
        pocket_depth = SPACER_KEY_DEPTH + 0.25
        y_p0 = Y_CHEEK_INNER - 0.1 if is_front else -Y_CHEEK_INNER - pocket_depth
        plane_p = bd.Plane(
            origin=bd.Vector(X_SLAVE, y_p0, SPACER_Z),
            x_dir=bd.Vector(1.0, 0.0, 0.0),
            z_dir=bd.Vector(0.0, 1.0, 0.0),
        )
        with bd.BuildSketch(plane_p):
            bd.Rectangle(
                SPACER_KEY_W + 2.0 * SPACER_KEY_CLEAR,
                SPACER_KEY_H + 2.0 * SPACER_KEY_CLEAR,
            )
        bd.extrude(amount=pocket_depth + 0.1, mode=bd.Mode.SUBTRACT)

    part = bp.part
    part.label = f"cube_claw_slave_crank_{side}"
    part.color = bd.Color(*COL_SLAVE)
    return part


def build_slave_spacer() -> bd.Part:
    """Keyed anti-twist spacer bridging Front & Rear Slave gear cheeks at (-18.1, 73.0).

    Prints flat on its bottom face with both captive M3 nut pockets facing +Z (supports OFF).
    Rectangular lugs engage pockets in both Slave gear cheeks; two short M3x12..M3x20 bolts
    (M3x16 recommended) thread into captive DIN 985 nylocs at Y = ±14.45 mm.
    """
    body_span_y = 2.0 * (Y_CHEEK_INNER - 0.10)  # 40.20 mm (0.10 mm axial slip fit)
    key_span_y = body_span_y + 2.0 * SPACER_KEY_DEPTH  # 43.40 mm across key tips

    with bd.BuildPart() as bp:
        with bd.Locations((X_SLAVE, 0.0, SPACER_Z)):
            bd.Box(SPACER_SIZE, body_span_y, SPACER_SIZE)
            bd.Box(SPACER_KEY_W, key_span_y, SPACER_KEY_H)
            bd.Cylinder(
                radius=M3_CLEAR / 2.0,
                height=key_span_y + 4.0,
                rotation=(90.0, 0.0, 0.0),
                mode=bd.Mode.SUBTRACT,
            )
        for sy in (-1.0, +1.0):
            bd.add(
                _make_top_nut_slot(
                    X_SLAVE,
                    SPACER_Z,
                    sy * Y_NUT_CENTER,
                    SPACER_Z + SPACER_SIZE / 2.0 + 1.0,
                ),
                mode=bd.Mode.SUBTRACT,
            )

    part = bp.part
    part.label = "cube_claw_slave_spacer"
    part.color = bd.Color(*COL_SPACER)
    return part


# =============================================================================
# 4. Secondary Parallel Idler Link (4x Identical Dog-Bone Links)
# =============================================================================
def build_idler_link(
    cx: float = X_SEC_L,
    y_min: float = Y_CHEEK_INNER,
    label: str = "cube_claw_idler_link",
) -> bd.Part:
    """Symmetric dog-bone parallel link (L = 30.0 mm C-to-C, 8.6 x 4.0 mm, prints flat)."""
    arm_w = 8.6
    end_r = 4.5
    plane_xz = bd.Plane(
        origin=bd.Vector(cx, y_min + CHEEK_THK, Z_MAIN),
        x_dir=bd.Vector(1.0, 0.0, 0.0),
        z_dir=bd.Vector(0.0, -1.0, 0.0),
    )
    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane_xz):
            bd.Circle(end_r)
            with bd.Locations((0.0, LINK_LENGTH)):
                bd.Circle(end_r)
            with bd.Locations((0.0, LINK_LENGTH / 2.0)):
                bd.Rectangle(arm_w, LINK_LENGTH)
            bd.Circle(M3_PIVOT_SLIP / 2.0, mode=bd.Mode.SUBTRACT)
            with bd.Locations((0.0, LINK_LENGTH)):
                bd.Circle(M3_PIVOT_SLIP / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=CHEEK_THK)

    part = bp.part
    part.label = label
    part.color = bd.Color(*COL_IDLER)
    return part


# =============================================================================
# 5. Single-Layer Rubik's Cube Jaw Paddle (Left +X & Right -X)
# =============================================================================
def build_jaw_paddle(side: int = 1) -> bd.Part:
    """Build Left (side=+1) or Right (side=-1) parallel Rubik's cube jaw paddle.

    Posed in its nominal θ = 0° (57.0 mm cube grasp) world coordinates:
    - Inner pivot bore at (s * 18.10, Z = 88.0), outer pivot bore at (s * 36.10, Z = 88.0).
    - Fits cleanly inside the ±20.20 mm crank/idler cheeks (bridge width 39.50 mm).
    - Stepped-out relief neck (X_inner = s * 32.50 mm, +4.0 mm clearance behind pad)
      tapers smoothly in Y (39.5 -> 26.0 mm at <= 32°) for 100% support-free upright printing!
    - Single-layer contact pad: 14.0 mm tall (Z = 104.0..118.0) x 26.0 mm wide x 6.5 mm thick,
      inner contact face dead-on X = s * 28.50 mm (57.00 mm gap), with 0.8 mm recess for
      24.0 x 13.5 x 2.0 mm Shore 30A silicone strip and 45° tip relief chamfer.
    """
    s = float(side)
    x_p1 = s * X_MASTER            # ±18.10 mm
    x_p2 = s * X_SEC_L             # ±36.10 mm
    x_bridge_in = s * (X_MASTER - 5.0)    # ±13.10 mm
    x_bridge_out = s * (X_SEC_L + 5.0)    # ±41.10 mm
    x_neck_in = s * (CUBE_HALF_NOMINAL + NECK_STEP_OUT_X)     # ±32.50 mm
    x_neck_out = s * (CUBE_HALF_NOMINAL + NECK_STEP_OUT_X + PAD_THK_X)  # ±39.00 mm
    x_pad_in = s * CUBE_HALF_NOMINAL                          # ±28.50 mm
    x_pad_out = s * (CUBE_HALF_NOMINAL + PAD_THK_X)           # ±35.00 mm

    def _x_box(x_a: float, x_b: float) -> tuple[float, float]:
        return (0.5 * (x_a + x_b), abs(x_b - x_a))

    # Build upright along +Z (flat print base at Z = JAW_BRIDGE_Z_MIN = 83.0 mm!)
    with bd.BuildPart() as bp:
        # 1. Parallelogram dual-pivot bridge (Z = 83.0 .. 93.0 mm, Y = ±19.75 mm)
        cx_b, wx_b = _x_box(x_bridge_in, x_bridge_out)
        with bd.BuildSketch(bd.Plane.XY.offset(JAW_BRIDGE_Z_MIN)):
            with bd.Locations((cx_b, 0.0)):
                bd.RectangleRounded(wx_b, 2.0 * Y_JAW_BRIDGE_HALF, radius=2.0)
        bd.extrude(amount=JAW_BRIDGE_Z_MAX - JAW_BRIDGE_Z_MIN)

        # 2. Smooth 32-deg Y-tapered relief neck loft (Z = 93.0 .. 100.0 mm)
        #    Steps cleanly inward in Y (39.5 -> 26.0 mm) while staying at X = 32.5..39.0 mm
        #    (+4.0 mm radial clearance outside cube face!)
        cx_n0, wx_n0 = _x_box(x_neck_in, x_bridge_out)
        cx_n1, wx_n1 = _x_box(x_neck_in, x_neck_out)
        with bd.BuildSketch(bd.Plane.XY.offset(JAW_BRIDGE_Z_MAX)):
            with bd.Locations((cx_n0, 0.0)):
                bd.RectangleRounded(wx_n0, 2.0 * Y_JAW_BRIDGE_HALF, radius=1.5)
        with bd.BuildSketch(bd.Plane.XY.offset(100.0)):
            with bd.Locations((cx_n1, 0.0)):
                bd.RectangleRounded(wx_n1, PAD_WIDTH_Y, radius=1.5)
        bd.loft()

        # 3. 45-deg support-free inward step-in ramp from relief neck (Z = 100.0) to pad (Z = 104.0)
        cx_p, wx_p = _x_box(x_pad_in, x_pad_out)
        with bd.BuildSketch(bd.Plane.XY.offset(100.0)):
            with bd.Locations((cx_n1, 0.0)):
                bd.RectangleRounded(wx_n1, PAD_WIDTH_Y, radius=1.5)
        with bd.BuildSketch(bd.Plane.XY.offset(PAD_Z_START)):
            with bd.Locations((cx_p, 0.0)):
                bd.RectangleRounded(wx_p, PAD_WIDTH_Y, radius=1.5)
        bd.loft()

        # 4. Single-layer Rubik's cube contact pad (Z = 104.0 .. 116.8 mm)
        #    + 45-deg tip lead-in chamfer (Z = 116.8 .. 118.0 mm) so tip glides past L2 bevels!
        tip_cham = 1.2
        with bd.BuildSketch(bd.Plane.XY.offset(PAD_Z_START)):
            with bd.Locations((cx_p, 0.0)):
                bd.RectangleRounded(wx_p, PAD_WIDTH_Y, radius=1.5)
        bd.extrude(amount=PAD_HEIGHT_Z - tip_cham)

        cx_t, wx_t = _x_box(x_pad_in + s * tip_cham, x_pad_out - s * 0.6)
        with bd.BuildSketch(bd.Plane.XY.offset(PAD_Z_END - tip_cham)):
            with bd.Locations((cx_p, 0.0)):
                bd.RectangleRounded(wx_p, PAD_WIDTH_Y, radius=1.5)
        with bd.BuildSketch(bd.Plane.XY.offset(PAD_Z_END)):
            with bd.Locations((cx_t, 0.0)):
                bd.RectangleRounded(wx_t, PAD_WIDTH_Y - 2.0, radius=1.0)
        bd.loft()

        # 5. Recessed 24.0 x 13.5 x 0.8 mm silicone grip pad pocket on inner contact face
        pad_cz = PAD_Z_START + PAD_HEIGHT_Z / 2.0  # 111.0 mm
        with bd.Locations((x_pad_in + s * (SILICONE_RECESS_X / 2.0 - 0.1), 0.0, pad_cz)):
            bd.Box(SILICONE_RECESS_X + 0.2, SILICONE_W_Y, SILICONE_H_Z, mode=bd.Mode.SUBTRACT)

        # 6. Twin horizontal teardrop M3_PIVOT_SLIP (Ø3.25 mm) pivot bores + captive M3 nut traps
        #    (inner pivot: top-drop +Z pocket; outer pivot: side-entry ±X pocket w/ 45° roof!)
        for px in (x_p1, x_p2):
            bd.add(
                make_teardrop_bore(
                    radius=M3_PIVOT_SLIP / 2.0,
                    height=2.0 * Y_JAW_BRIDGE_HALF + 6.0,
                    axis="+Y",
                    apex_dir="+Z",
                    center=(px, 0.0, Z_JAW_PIV_NOMINAL),
                ),
                mode=bd.Mode.SUBTRACT,
            )
        for sy in (-1.0, +1.0):
            bd.add(
                _make_top_nut_slot(x_p1, Z_JAW_PIV_NOMINAL, sy * Y_NUT_CENTER, JAW_BRIDGE_Z_MAX + 1.5),
                mode=bd.Mode.SUBTRACT,
            )
            bd.add(
                _make_side_nut_slot(x_p2, Z_JAW_PIV_NOMINAL, sy * Y_NUT_CENTER, s, x_bridge_out + s * 1.5),
                mode=bd.Mode.SUBTRACT,
            )

    part = bp.part
    part.label = "cube_claw_jaw_left" if side > 0 else "cube_claw_jaw_right"
    part.color = bd.Color(*(COL_JAW_L if side > 0 else COL_JAW_R))
    return part


# =============================================================================
# Public Part Builder & Posed STEP Assembly
# =============================================================================
def build_cube_claw_parts() -> dict[str, bd.Part]:
    """Return every printable solid part in its nominal θ = 0° (57.0 mm grasp) assembly frame."""
    return {
        "base": build_base_housing(),
        "master_crank_front": build_master_crank("front"),
        "master_crank_rear": build_master_crank("rear"),
        "slave_crank_front": build_slave_crank("front"),
        "slave_crank_rear": build_slave_crank("rear"),
        "slave_spacer": build_slave_spacer(),
        "idler_link": build_idler_link(X_SEC_L, Y_CHEEK_INNER, "cube_claw_idler_link"),
        "jaw_left": build_jaw_paddle(+1),
        "jaw_right": build_jaw_paddle(-1),
    }


def _pose_assembly(theta_deg: float = 0.0) -> bd.Compound:
    """Build full Cube Claw v2 assembly posed at crank angle `theta_deg` (+opens outward).

    At `theta_deg = 0.0`: 57.00 mm Rubik's cube grasp!
    At `theta_deg = +16.46`: 74.00 mm full open!
    At `theta_deg = -6.70`: 50.00 mm closed!
    """
    parts = build_cube_claw_parts()
    th_rad = math.radians(theta_deg)

    # Rotate helper about Y-axis centered at (px, 0, Z_MAIN):
    # Note: Right-hand rotation about +Y by +alpha maps +Z toward +X (outward for Left +X side!).
    # So Left side (+X) rotates by +theta_deg about +Y; Right side (-X) rotates by -theta_deg about +Y!
    def _rot_about_y(part: bd.Part, px: float, deg: float) -> bd.Part:
        if abs(deg) < 1e-6:
            return part
        return (
            part.moved(bd.Location((-px, 0.0, -Z_MAIN)))
            .moved(bd.Location((0.0, 0.0, 0.0), (0.0, deg, 0.0)))
            .moved(bd.Location((px, 0.0, Z_MAIN)))
        )

    master_f = _rot_about_y(parts["master_crank_front"], X_MASTER, +theta_deg)
    master_r = _rot_about_y(parts["master_crank_rear"], X_MASTER, +theta_deg)
    slave_f = _rot_about_y(parts["slave_crank_front"], X_SLAVE, -theta_deg)
    slave_r = _rot_about_y(parts["slave_crank_rear"], X_SLAVE, -theta_deg)
    spacer = _rot_about_y(parts["slave_spacer"], X_SLAVE, -theta_deg)

    # 4 identical idler links placed at (+36.1, ±Y) and (-36.1, ±Y)
    idler_lf = _rot_about_y(
        build_idler_link(X_SEC_L, Y_CHEEK_INNER, "cube_claw_idler_left_front"),
        X_SEC_L,
        +theta_deg,
    )
    idler_lr = _rot_about_y(
        build_idler_link(X_SEC_L, -Y_CHEEK_OUTER, "cube_claw_idler_left_rear"),
        X_SEC_L,
        +theta_deg,
    )
    idler_rf = _rot_about_y(
        build_idler_link(X_SEC_R, Y_CHEEK_INNER, "cube_claw_idler_right_front"),
        X_SEC_R,
        -theta_deg,
    )
    idler_rr = _rot_about_y(
        build_idler_link(X_SEC_R, -Y_CHEEK_OUTER, "cube_claw_idler_right_rear"),
        X_SEC_R,
        -theta_deg,
    )

    # Pure parallel translation of Left & Right jaws along the 4-bar arc
    dx_jaw = LINK_LENGTH * math.sin(th_rad)
    dz_jaw = LINK_LENGTH * (math.cos(th_rad) - 1.0)
    jaw_l = parts["jaw_left"].moved(bd.Location((+dx_jaw, 0.0, dz_jaw)))
    jaw_r = parts["jaw_right"].moved(bd.Location((-dx_jaw, 0.0, dz_jaw)))

    # Accurate Feetech STS3215 servo assembly (both aluminum horns + Molex ports)
    servo = make_sts3215_assembly(
        shaft_pos=SHAFT_POS,
        shaft_axis="+Y",
        body_dir="-Z",
        include_idler_horn=True,
        horn_angle_deg=-theta_deg,
    )

    return bd.Compound(
        children=[
            parts["base"],
            servo,
            master_f,
            master_r,
            slave_f,
            slave_r,
            spacer,
            idler_lf,
            idler_lr,
            idler_rf,
            idler_rr,
            jaw_l,
            jaw_r,
        ],
        label="cube_claw_v2_assembly",
    )


@step(out="../STEP/cube_claw.step")
def cube_claw() -> bd.Compound:
    """Complete assembled Cube Claw v2 posed at 57.0 mm Rubik's cube grasp (θ = 0°)."""
    return _pose_assembly(theta_deg=0.0)


if __name__ == "__main__":
    cube_claw()
