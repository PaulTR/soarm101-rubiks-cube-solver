"""Verified SO-ARM101 Real-World Mechanical Mounting & Feetech STS3215 CAD Library (v2).

All dimensions in millimeters (mm), measured directly from official `TheRobotStudio/SO-ARM100`
SO-ARM101 STLs (`wrist_roll_follower_so101_v1.stl`, `wrist_roll_pitch_so101_v2.stl`,
`moving_jaw_so101_v1.stl`, `sts3215_03a_v1.stl`, `sts3215_03a_no_horn_v1.stl`),
`so101.xml`, and `ST3215.dxf`.

Coordinate convention (drop-in compatible with physical SO-ARM101 AND `so101.xml`):
- Origin `(0, 0, 0)` sits on the `wrist_roll` joint axis ON THE TOP FACE of the
  `wrist_roll` aluminum horn (`Z_gripper = 0.000 mm` in `so101.xml` under
  `mount.pos = [0, 0, 0]`, `quat = [0, 1, 0, 0]` or `[0, 0, 1, 0]`).
- `+Z` points forward toward the gripper fingertips.
- `Z = 0.00 .. 5.00 mm` MUST stay strictly within `R <= 12.00 mm` (`Ø24.0 mm` pedestal)
  to clear `wrist_roll_pitch_so101_v2` housing (`Z <= +1.30 mm, R >= 14.11 mm`) and
  mechanical roll-stop lug (`Z <= +4.73 mm, R >= 14.93 mm`) across full ±160° roll.

Hardware policy:
- 100% standard M3 / M2 (PA2.0) bolts + hex/nyloc nuts ONLY.
- ZERO brass heat-set inserts, ZERO 683ZZ ball bearings, 100% FDM printable supports OFF.
"""
from __future__ import annotations

import math
from typing import Literal

from cadgen import build123d as bd

# =============================================================================
# 1. Verified Feetech STS3215 / ST3215 Dimensions (mm)
# =============================================================================
STS_LEN = 45.22
STS_WID = 24.72
STS_HGT = 35.00                  # Overall nominal housing height
STS_SHAFT_FROM_FRONT = 10.11     # Output shaft axis from +X_s front face
STS_SHAFT_FROM_REAR = 35.11      # Output shaft axis from -X_s rear face
STS_SHAFT_FROM_CENTER = 12.50    # STS_LEN / 2 - STS_SHAFT_FROM_FRONT
STS_CLEARANCE = 0.35             # FDM slip-fit clearance per side

# M2 (PA2.0) mounting boss planes along servo shaft axis (Z_s; 32.00 mm flat-to-flat)
STS_M2_PLANE_SPLINE = 16.40      # +Z_s (spline / sticker side)
STS_M2_PLANE_IDLER = -15.60      # -Z_s (wire / idler side)
STS_M2_SPLINE_X_FROM_SHAFT = (-8.30, -29.00)   # 20.70 mm pitch
STS_M2_IDLER_X_FROM_SHAFT = (-8.30, -32.75)    # 24.45 mm pitch
STS_M2_Y_HALF_PITCH = 10.25                    # 20.50 mm pitch across width

# Raised bosses & bus sockets on STS3215 faces (servo-local coords from shaft)
STS_STICKER_Z = 17.50            # +Z_s sticker boss peak
STS_STICKER_W = 14.00            # +Z_s sticker boss width (cut 15.00 mm pocket)
STS_STICKER_POCKET_W = 15.00
STS_STICKER_POCKET_Z = 17.80
STS_WIRE_BLOCK_Z = -17.50        # -Z_s rear wire block peak
STS_WIRE_BLOCK_W = 18.48         # -Z_s wire block width (cut 19.30 mm pocket)
STS_WIRE_POCKET_W = 19.30
STS_WIRE_POCKET_Z = -17.80
STS_MOLEX_X_MIN = -17.50         # Twin Molex 5264-3P sockets X range from shaft
STS_MOLEX_X_MAX = -10.50
STS_MOLEX_WINDOW_W = 20.40       # Open cable window width across Y_s

# =============================================================================
# 2. Verified Dual-Shear Aluminum Horns & Clevis Standard (mm)
# =============================================================================
HORN_OD = 20.0
HORN_PAD_OD = 21.0               # Raised circular seating pad OD
HORN_THK_SPLINE = 2.50
HORN_THK_IDLER = 2.00
HORN_PCD = 14.0
HORN_HOLE_D = 3.40               # M3 clearance
HORN_CENTER_HOLE_D = 6.20        # Center spline screw head clearance

# Outer aluminum horn faces along servo shaft axis (Z_s; 36.50 mm nominal span)
HORN_FACE_SPLINE = 18.95
HORN_FACE_IDLER = -17.55

# Recommended FDM dual-shear clevis inner span (+0.60 mm total slip-fit = 37.10 mm)
CLEVIS_PAD_SPLINE = 19.25
CLEVIS_PAD_IDLER = -17.85
CLEVIS_SPAN = CLEVIS_PAD_SPLINE - CLEVIS_PAD_IDLER  # 37.10 mm
CLEVIS_STEP_SPLINE = 20.20       # Stepped-out inner arm face (clears M2 pan heads)
CLEVIS_STEP_IDLER = -19.40
CLEVIS_STEP_SPAN = CLEVIS_STEP_SPLINE - CLEVIS_STEP_IDLER  # 39.60 mm
CLEVIS_ARM_THK = 3.80            # Solid grip thickness at bolt circle for M3x6

# Open U-cradle inner cheek planes along servo shaft axis (32.40 mm slip-fit)
CRADLE_INNER_SPLINE = 16.60
CRADLE_INNER_IDLER = -15.80

# =============================================================================
# 3. Official SO-101 Wrist-Roll Pedestal Standard (mm)
# =============================================================================
PEDESTAL_OD = 24.0               # Strictly R <= 12.0 mm for Z in [0, 5.0]
PEDESTAL_H = 5.0                 # Clears wrist_roll_pitch roll-stop lug (Z <= 4.73)
PEDESTAL_GRIP_Z = 3.20           # M3x6 bolt grip thickness at Z = 0..3.20
PEDESTAL_WELL_Z_START = 9.00     # Open Ø22.6 mm access well starts above flare
PEDESTAL_WELL_OD = 22.60
PEDESTAL_Z_FLOOR = 11.00         # Canonical servo bay floor height

# =============================================================================
# 4. Standard FDM & Fastener Constants (M3/M2 + Locknuts ONLY)
# =============================================================================
WALL_MIN = 3.20
M3_CLEAR = 3.40                  # Free-fit M3 bolt clearance bore
M3_PIVOT_SLIP = 3.25             # Snug-free M3 direct-in-plastic pivot bore
M3_HEAD_CBORE = 6.20             # M3 SHCS / BHCS head clearance bore
M3_NUT_AF = 5.65                 # M3 hex nut across-flats slip trap (nom 5.5)
M3_NUT_THK = 2.60                # M3 standard hex nut pocket depth
M3_NYLOC_THK = 4.20              # M3 nylon locknut depth
M2_CLEAR = 2.20                  # PA2.0 / M2 screw clearance bore
M2_HEAD_CBORE = 4.40             # M2 pan-head counterbore
M2_PILOT = 1.95                  # M2 self-tapping pilot hole

AxisName = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z", "X", "Y", "Z"]

_AXIS_VECS: dict[str, tuple[float, float, float]] = {
    "+X": (1.0, 0.0, 0.0),
    "X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _plane_from_axes(
    origin: tuple[float, float, float],
    x_dir: tuple[float, float, float],
    z_dir: tuple[float, float, float],
) -> bd.Plane:
    return bd.Plane(origin=bd.Vector(*origin), x_dir=bd.Vector(*x_dir), z_dir=bd.Vector(*z_dir))


def servo_frame_plane(
    shaft_pos: tuple[float, float, float],
    shaft_axis: AxisName = "+Y",
    body_dir: AxisName = "-Z",
) -> bd.Plane:
    """Return the canonical right-handed STS3215 local `bd.Plane`.

    Canonical servo-local coordinates:
    - Origin `(0, 0, 0)` = output shaft centerline at servo axial midplane (`Z_s = 0`).
    - `+Z_s` = `shaft_axis` (spline aluminum horn side, `+18.95 mm`).
    - `-Z_s` = wire / idler aluminum horn side (`-17.55 mm`).
    - `-X_s` = `body_dir` (direction from shaft toward rear of servo at `X_s = -35.11 mm`).
    - `+X_s` = `-body_dir` (toward front face of servo at `X_s = +10.11 mm`).
    - `+Y_s` = `Z_s x X_s` (across `24.72 mm` servo width, `Y_s in [-12.36, +12.36]`).

    Example: default `(shaft_axis="+Y", body_dir="-Z")` maps:
      `+X_s -> +Z` (front), `+Y_s -> +X` (width), `+Z_s -> +Y` (spline horn).
    """
    z_vec = _AXIS_VECS[shaft_axis]
    b_vec = _AXIS_VECS[body_dir]
    if abs(_dot(z_vec, b_vec)) > 1e-6:
        raise ValueError(
            f"shaft_axis ({shaft_axis}) and body_dir ({body_dir}) must be orthogonal"
        )
    x_vec = (-b_vec[0], -b_vec[1], -b_vec[2])
    return _plane_from_axes(shaft_pos, x_vec, z_vec)


# =============================================================================
# 5. Teardrop Bore & Hex-Nut Pocket Helpers (FDM Supports OFF)
# =============================================================================
def _teardrop_polygon_pts(radius: float, apex_angle_rad: float = 0.0, n_arc: int = 24) -> list[tuple[float, float]]:
    """Return 2D closed polygon vertices for a 45-deg tangent teardrop of given radius.

    The pointed 45-deg roof apex sits at distance `radius * sqrt(2)` along `apex_angle_rad`.
    """
    r = float(radius)
    # Circle arc spans from +45 deg to +315 deg relative to apex_angle_rad
    pts: list[tuple[float, float]] = []
    start_a = apex_angle_rad + math.pi / 4.0
    end_a = apex_angle_rad + 7.0 * math.pi / 4.0
    for i in range(n_arc + 1):
        a = start_a + (end_a - start_a) * (i / n_arc)
        pts.append((r * math.cos(a), r * math.sin(a)))
    # Apex point at 45-deg tangent intersection
    apex_d = r * math.sqrt(2.0)
    pts.append((apex_d * math.cos(apex_angle_rad), apex_d * math.sin(apex_angle_rad)))
    return pts


def make_teardrop_bore(
    radius: float,
    height: float,
    axis: AxisName = "+Y",
    apex_dir: AxisName = "+Z",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bd.Part:
    """Create a 3D teardrop cutout solid centered at `center` for support-free horizontal FDM bores.

    - Extrusion runs symmetrically `[-height/2, +height/2]` along `axis`.
    - The 45-deg teardrop roof apex points along `apex_dir` (usually `+Z`, the print build axis).
    """
    z_vec = _AXIS_VECS[axis]
    x_vec = _AXIS_VECS[apex_dir]
    if abs(_dot(z_vec, x_vec)) > 1e-6:
        raise ValueError(f"axis ({axis}) and apex_dir ({apex_dir}) must be orthogonal")
    plane = _plane_from_axes(center, x_vec, z_vec)
    pts = _teardrop_polygon_pts(radius, apex_angle_rad=0.0)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane):
            bd.Polygon(*pts, align=None)
        bd.extrude(amount=height / 2.0, both=True)
    part = bp.part
    part.label = "teardrop_bore"
    return part


def make_hex_nut_pocket(
    af: float = M3_NUT_AF,
    depth: float = M3_NUT_THK,
    axis: AxisName = "+Z",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: float = 0.0,
) -> bd.Part:
    """Create a captive hex-nut cutout prism centered at `center` (across-flats `af`)."""
    z_vec = _AXIS_VECS[axis]
    x_ref = (1.0, 0.0, 0.0) if abs(z_vec[0]) < 0.9 else (0.0, 1.0, 0.0)
    y_vec = _cross(z_vec, x_ref)
    x_vec = _cross(y_vec, z_vec)
    plane = _plane_from_axes(center, x_vec, z_vec)
    circum_r = af / math.sqrt(3.0)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane):
            bd.RegularPolygon(radius=circum_r, side_count=6, rotation=rot_deg)
        bd.extrude(amount=depth / 2.0, both=True)
    part = bp.part
    part.label = "hex_nut_pocket"
    return part


# =============================================================================
# 6. Official SO-101 Wrist-Roll Pedestal & Bolt-Access Well
# =============================================================================
def make_wrist_pedestal_cutouts(
    z_floor: float = PEDESTAL_Z_FLOOR,
    z_well_top: float = 40.0,
    grip_z: float = PEDESTAL_GRIP_Z,
    well_z_start: float = PEDESTAL_WELL_Z_START,
    well_od: float = PEDESTAL_WELL_OD,
) -> bd.Part:
    """Return the exact boolean-subtraction solid for SO-101 wrist-horn mounting bolts.

    Subtract this at the end of any base housing build to guarantee 100% unobstructed
    bolt-drop and hex-key access:
    - `Z = -0.5 .. grip_z`: `4x Ø3.40 mm` holes on `Ø14.00 mm` PCD (`45°/135°/225°/315°`)
      + `Ø6.20 mm` center spline-screw clearance hole.
    - `Z = grip_z .. well_z_start`: `4x Ø6.20 mm` individual bolt-head chimneys (keeps
      a solid `1.90 mm` continuous outer wall inside the `Ø24.0 mm` pedestal neck!)
      + `Ø6.20 mm` center bore.
    - `Z = well_z_start .. z_well_top`: open `Ø22.60 mm` top access well so all 4 `M3x6`
      bolts drop straight in from the servo bay before installing the STS3215.
    """
    well_z0 = min(well_z_start, z_floor)
    with bd.BuildPart() as bp:
        # Center spline-screw clearance bore through pedestal
        with bd.Locations((0.0, 0.0, -0.5)):
            bd.Cylinder(
                radius=HORN_CENTER_HOLE_D / 2.0,
                height=well_z0 + 1.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        # 4x M3 bolt through-holes + individual Ø6.20 mm bolt-head chimneys
        for deg in (45.0, 135.0, 225.0, 315.0):
            rad = math.radians(deg)
            hx = (HORN_PCD / 2.0) * math.cos(rad)
            hy = (HORN_PCD / 2.0) * math.sin(rad)
            with bd.Locations((hx, hy, -0.5)):
                bd.Cylinder(
                    radius=HORN_HOLE_D / 2.0,
                    height=grip_z + 1.0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )
            with bd.Locations((hx, hy, grip_z)):
                bd.Cylinder(
                    radius=M3_HEAD_CBORE / 2.0,
                    height=max(well_z0 - grip_z + 0.5, 1.0),
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )
        # Open Ø22.6 mm top bolt-access well above the flare
        if z_well_top > well_z0:
            with bd.Locations((0.0, 0.0, well_z0)):
                bd.Cylinder(
                    radius=well_od / 2.0,
                    height=z_well_top - well_z0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )
    part = bp.part
    part.label = "wrist_pedestal_cutouts"
    return part


def make_wrist_pedestal(
    flare_to_x: float = 42.0,
    flare_to_y: float = 36.0,
    z_floor: float = PEDESTAL_Z_FLOOR,
    flare_center_x: float = 0.0,
    flare_center_y: float = 0.0,
    fillet_r: float = 4.0,
    pedestal_h: float = PEDESTAL_H,
    grip_z: float = PEDESTAL_GRIP_Z,
    well_z_start: float = PEDESTAL_WELL_Z_START,
    z_well_top: float | None = None,
) -> bd.Part:
    """Build the standardized SO-ARM101 wrist_roll mounting pedestal (`Z = 0 .. z_floor`).

    - Strictly `Ø24.0 mm` (`R = 12.0 mm`) cylindrical neck from `Z = 0.00` to `Z = 5.00 mm`
      (dead-flat on `Z = 0` for support-free printing; clears `wrist_roll_pitch_so101_v2`
      housing at `Z <= +1.30 mm, R >= 14.11 mm` and roll-stop lug at `Z <= +4.73 mm,
      R >= 14.93 mm` through the full ±160° wrist_roll stroke).
    - Smooth loft flare from `Ø24.0 mm` at `Z = pedestal_h` up to
      `RectangleRounded(flare_to_x, flare_to_y, fillet_r)` centered at
      `(flare_center_x, flare_center_y)` at `Z = z_floor`. Choose `z_floor` such that
      horizontal overhang from `R = 12 mm` stays `<= 45°` (i.e., `z_floor - 5.0 >= delta_r`).
    - Pre-cut with `4x Ø3.40 mm` bolt holes (`3.20 mm` grip), `4x Ø6.20 mm` chimneys,
      `Ø6.20 mm` center spline-screw hole, and open `Ø22.6 mm` top access well.
    """
    if z_floor <= pedestal_h + 0.5:
        raise ValueError(f"z_floor ({z_floor}) must exceed pedestal_h ({pedestal_h})")

    # Clamp fillet radius safely below half of smallest rectangle side
    eff_r = min(fillet_r, flare_to_x / 2.0 - 0.2, flare_to_y / 2.0 - 0.2)
    eff_well_z = min(well_z_start, z_floor - 0.5)
    # Ensure Ø22.6 mm well only opens once the lofted cross-section is wider than Ø26 mm
    if min(flare_to_x, flare_to_y) < PEDESTAL_WELL_OD + 3.0:
        eff_well_z = z_floor
    well_top = z_floor + 2.0 if z_well_top is None else max(z_well_top, z_floor + 1.0)

    with bd.BuildPart() as bp:
        # 1. Strictly Ø24.0 mm cylindrical clearance neck (Z = 0 .. 5.0 mm)
        with bd.Locations((0.0, 0.0, 0.0)):
            bd.Cylinder(
                radius=PEDESTAL_OD / 2.0,
                height=pedestal_h,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        # 2. Support-free loft flare from Z = pedestal_h to Z = z_floor
        with bd.BuildSketch(bd.Plane.XY.offset(pedestal_h)):
            bd.Circle(PEDESTAL_OD / 2.0)
        with bd.BuildSketch(bd.Plane.XY.offset(z_floor)):
            with bd.Locations((flare_center_x, flare_center_y)):
                bd.RectangleRounded(flare_to_x, flare_to_y, radius=eff_r)
        bd.loft()

        # 3. Subtract exact wrist-bolt pattern + chimneys + top access well
        bd.add(
            make_wrist_pedestal_cutouts(
                z_floor=z_floor,
                z_well_top=well_top,
                grip_z=grip_z,
                well_z_start=eff_well_z,
            ),
            mode=bd.Mode.SUBTRACT,
        )

    part = bp.part
    part.label = "so101_wrist_pedestal"
    return part


# =============================================================================
# 7. Open-Bay STS3215 Servo U-Cradle & Cutout Helpers
# =============================================================================
def make_sts3215_cradle_cutouts(
    shaft_pos: tuple[float, float, float] = (0.0, 0.0, 48.0),
    shaft_axis: AxisName = "+Y",
    body_dir: AxisName = "-Z",
    cheek_thk: float = 3.8,
    m2_grip_thk: float = 2.4,
    include_front_m2: bool = False,
    open_front_extra: float = 25.0,
    cable_window_depth: float = 12.0,
    teardrop_apex: AxisName | None = "+Z",
) -> bd.Part:
    """Return a single solid representing all STS3215 cradle pocket, boss, wire, and M2 cutouts.

    Positioned using `servo_frame_plane(shaft_pos, shaft_axis, body_dir)`:
    - Main servo bay: `32.40 mm` M2 inner cheek span (`Z_s in [-15.80, +16.60]`),
      `25.42 mm` body width (`Y_s in [-12.71, +12.71]`), extending from rear stop
      `X_s = -35.41 mm` out past the front (`+10.11 + open_front_extra`) so the front
      insertion end is 100% open.
    - Spline sticker boss pocket (`+Z_s`): `15.00 mm` wide to `Z_s = +17.80 mm`.
    - Wire block pocket (`-Z_s`): `19.30 mm` wide to `Z_s = -17.80 mm`.
    - Completely open Molex 5264-3P cable window (`-Z_s`): `20.40 mm` wide across
      `X_s in [-18.20, -10.40]` punching all the way out through the `-Z_s` cheek.
    - Recessed `4x PA2.0 / M2x6` rear mounting holes (or `8x` if `include_front_m2=True`):
      `Ø2.20 mm` clearance bore + `Ø4.40 mm` outer counterbore leaving `m2_grip_thk`
      (`2.40 mm`) solid flange thickness. Uses 45-deg teardrop bores when `teardrop_apex`
      is orthogonal to `shaft_axis`.
    """
    plane = servo_frame_plane(shaft_pos, shaft_axis, body_dir)
    z_vec = _AXIS_VECS[shaft_axis]
    use_td = (
        teardrop_apex is not None
        and abs(_dot(z_vec, _AXIS_VECS[teardrop_apex])) < 1e-6
    )

    x_rear = -(STS_SHAFT_FROM_REAR + 0.30)  # -35.41 mm
    x_front = STS_SHAFT_FROM_FRONT + open_front_extra
    bay_len = x_front - x_rear
    bay_cx = (x_rear + x_front) / 2.0
    bay_wid = STS_WID + 2.0 * STS_CLEARANCE  # 25.42 mm

    # M2 hole X positions from shaft
    spline_xs = STS_M2_SPLINE_X_FROM_SHAFT if include_front_m2 else (STS_M2_SPLINE_X_FROM_SHAFT[1],)
    idler_xs = STS_M2_IDLER_X_FROM_SHAFT if include_front_m2 else (STS_M2_IDLER_X_FROM_SHAFT[1],)

    with bd.BuildPart() as bp:
        # 1. Core open-front servo cavity between M2 cheek planes (32.40 mm)
        with bd.BuildSketch(plane.offset(CRADLE_INNER_IDLER)):
            with bd.Locations((bay_cx, 0.0)):
                bd.Rectangle(bay_len, bay_wid)
        bd.extrude(amount=CRADLE_INNER_SPLINE - CRADLE_INNER_IDLER)

        # 2. Spline-side (+Z_s) sticker boss clearance channel (15.00 mm wide to +17.80)
        with bd.BuildSketch(plane.offset(CRADLE_INNER_SPLINE - 0.1)):
            with bd.Locations((bay_cx, 0.0)):
                bd.Rectangle(bay_len, STS_STICKER_POCKET_W)
        bd.extrude(amount=STS_STICKER_POCKET_Z - (CRADLE_INNER_SPLINE - 0.1))

        # 3. Wire/idler-side (-Z_s) rear wire-block clearance channel (19.30 mm wide to -17.80)
        with bd.BuildSketch(plane.offset(STS_WIRE_POCKET_Z)):
            with bd.Locations((bay_cx, 0.0)):
                bd.Rectangle(bay_len, STS_WIRE_POCKET_W)
        bd.extrude(amount=(CRADLE_INNER_IDLER + 0.1) - STS_WIRE_POCKET_Z)

        # 4. Completely open Molex 5264-3P cable window on -Z_s (wire/idler side)
        win_x0 = -18.20
        win_x1 = -10.40 if include_front_m2 else x_front
        win_len = win_x1 - win_x0
        win_cx = (win_x0 + win_x1) / 2.0
        with bd.BuildSketch(plane.offset(CRADLE_INNER_IDLER - cable_window_depth)):
            with bd.Locations((win_cx, 0.0)):
                bd.Rectangle(win_len, STS_MOLEX_WINDOW_W)
        bd.extrude(amount=cable_window_depth + 0.5)

        # 4b. Dual aluminum horn clearance cutout (Ø21.2 mm around shaft on both cheeks)
        # Ensures zero horn interference whenever cheeks extend forward past X_s = -10.6 mm
        horn_clr_r = (HORN_PAD_OD + 0.20) / 2.0  # 10.60 mm
        with bd.BuildSketch(plane.offset(CRADLE_INNER_SPLINE - 0.5)):
            bd.Circle(horn_clr_r)
        bd.extrude(amount=cheek_thk + 8.0)
        with bd.BuildSketch(plane.offset(CRADLE_INNER_IDLER - cheek_thk - 7.5)):
            bd.Circle(horn_clr_r)
        bd.extrude(amount=cheek_thk + 8.0)

        # 5. Recessed M2 (PA2.0x6) mounting holes + outer counterbores on both cheeks
        cb_extra = max(cheek_thk + 6.0, 10.0)
        # Determine teardrop apex angle in servo-local XY plane if teardrops enabled
        td_angle_rad = 0.0
        if use_td:
            apex_w = _AXIS_VECS[teardrop_apex]  # type: ignore[index]
            lx = (plane.x_dir.X, plane.x_dir.Y, plane.x_dir.Z)
            ly = (plane.y_dir.X, plane.y_dir.Y, plane.y_dir.Z)
            td_angle_rad = math.atan2(_dot(apex_w, ly), _dot(apex_w, lx))

        for xs, z_inner, sign in (
            (spline_xs, CRADLE_INNER_SPLINE, +1.0),
            (idler_xs, CRADLE_INNER_IDLER, -1.0),
        ):
            z0 = z_inner - 0.5 * sign
            z_cb = z_inner + sign * m2_grip_thk
            z_end = z_inner + sign * (m2_grip_thk + cb_extra)
            z_min_b, h_b = min(z0, z_end), abs(z_end - z0)
            z_min_c, h_c = min(z_cb, z_end), abs(z_end - z_cb)
            for hx in xs:
                for hy in (-STS_M2_Y_HALF_PITCH, STS_M2_Y_HALF_PITCH):
                    # Clearance shank bore (Ø2.20 mm)
                    with bd.BuildSketch(plane.offset(z_min_b)):
                        if use_td:
                            pts = [
                                (hx + px, hy + py)
                                for px, py in _teardrop_polygon_pts(M2_CLEAR / 2.0, td_angle_rad)
                            ]
                            bd.Polygon(*pts, align=None)
                        else:
                            with bd.Locations((hx, hy)):
                                bd.Circle(M2_CLEAR / 2.0)
                    bd.extrude(amount=h_b)
                    # Outer M2 pan-head counterbore (Ø4.40 mm)
                    with bd.BuildSketch(plane.offset(z_min_c)):
                        if use_td:
                            pts = [
                                (hx + px, hy + py)
                                for px, py in _teardrop_polygon_pts(M2_HEAD_CBORE / 2.0, td_angle_rad)
                            ]
                            bd.Polygon(*pts, align=None)
                        else:
                            with bd.Locations((hx, hy)):
                                bd.Circle(M2_HEAD_CBORE / 2.0)
                    bd.extrude(amount=h_c)

    part = bp.part
    part.label = "sts3215_cradle_cutouts"
    return part


def make_sts3215_open_cradle(
    shaft_pos: tuple[float, float, float] = (0.0, 0.0, 48.0),
    shaft_axis: AxisName = "+Y",
    body_dir: AxisName = "-Z",
    cheek_thk: float = 3.8,
    m2_grip_thk: float = 2.4,
    back_wall: float = 3.5,
    side_wall: float = 3.2,
    side_walls: Literal["both", "+Y_s", "-Y_s", "none"] = "both",
    cheek_x_max: float | None = None,
    include_front_m2: bool = False,
    teardrop_apex: AxisName | None = "+Z",
) -> bd.Part:
    """Build a complete, single-solid open-bay STS3215 U-cradle (100% FDM supports OFF).

    - Completely open on `+X_s` (shaft/front end) for straight drop-in / slide-in servo
      insertion AFTER the wrist pedestal bolts are tightened.
    - Rear backstop wall at `X_s = -35.41 - back_wall .. -35.41 mm`.
    - Dual side cheeks on `+Z_s` (spline) & `-Z_s` (wire/idler) with exact `32.40 mm`
      inner span, `15.0 mm` sticker pocket, `19.3 mm` wire-block pocket, open `20.4 mm`
      Molex 5264-3P cable window, and recessed `PA2.0 / M2x6` teardrop mounting holes.
    - `cheek_x_max` defaults to `-20.5 mm` from shaft when `include_front_m2=False`
      (leaving `R <= 20 mm` around the shaft 100% clear for gears & dual-shear clevises,
      and leaving the twin Molex sockets completely open to air!) or `-3.5 mm` when
      `include_front_m2=True`.
    - `side_walls` controls the optional `±Y_s` body-width containment rails (`"both"`,
      `"+Y_s"`, `"-Y_s"`, or `"none"`).
    """
    plane = servo_frame_plane(shaft_pos, shaft_axis, body_dir)
    x_rear_in = -(STS_SHAFT_FROM_REAR + 0.30)  # -35.41 mm
    x_rear_out = x_rear_in - back_wall
    if cheek_x_max is None:
        x_front_cheek = -3.50 if include_front_m2 else -20.50
    else:
        x_front_cheek = cheek_x_max

    bay_half_y = (STS_WID + 2.0 * STS_CLEARANCE) / 2.0  # 12.71 mm
    y_min = -(bay_half_y + (side_wall if side_walls in ("both", "-Y_s") else 0.0))
    y_max = +(bay_half_y + (side_wall if side_walls in ("both", "+Y_s") else 0.0))
    outer_y = y_max - y_min
    outer_cy = (y_min + y_max) / 2.0

    z_min = CRADLE_INNER_IDLER - cheek_thk
    z_max = CRADLE_INNER_SPLINE + cheek_thk
    outer_z = z_max - z_min

    cradle_len = x_front_cheek - x_rear_out
    cradle_cx = (x_rear_out + x_front_cheek) / 2.0

    with bd.BuildPart() as bp:
        # Solid outer cradle envelope
        with bd.BuildSketch(plane.offset(z_min)):
            with bd.Locations((cradle_cx, outer_cy)):
                bd.Rectangle(cradle_len, outer_y)
        bd.extrude(amount=outer_z)

        # Subtract exact open-bay servo pocket, boss reliefs, Molex window, and M2 holes
        bd.add(
            make_sts3215_cradle_cutouts(
                shaft_pos=shaft_pos,
                shaft_axis=shaft_axis,
                body_dir=body_dir,
                cheek_thk=cheek_thk,
                m2_grip_thk=m2_grip_thk,
                include_front_m2=include_front_m2,
                open_front_extra=max(x_front_cheek + 20.0, 20.0),
                cable_window_depth=cheek_thk + 4.0,
                teardrop_apex=teardrop_apex,
            ),
            mode=bd.Mode.SUBTRACT,
        )

    part = bp.part
    part.label = "sts3215_open_cradle"
    return part


# =============================================================================
# 8. Dual-Shear Horn/Idler Clevis Helpers (37.10 mm Inner Span)
# =============================================================================
def make_horn_bolt_cutouts(
    thickness: float = 12.0,
    axis: AxisName = "+Y",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hole_d: float = HORN_HOLE_D,
    center_hole_d: float = HORN_CENTER_HOLE_D,
    teardrop_apex: AxisName | None = None,
) -> bd.Part:
    """Create the `4x Ø3.40 mm` (`Ø14.0 mm` PCD @ 45°/135°/225°/315°) + `Ø6.20 mm` center cutouts."""
    z_vec = _AXIS_VECS[axis]
    if teardrop_apex is not None and abs(_dot(z_vec, _AXIS_VECS[teardrop_apex])) < 1e-6:
        x_vec = _AXIS_VECS[teardrop_apex]
        use_td = True
    else:
        x_ref = (1.0, 0.0, 0.0) if abs(z_vec[0]) < 0.9 else (0.0, 1.0, 0.0)
        y_vec = _cross(z_vec, x_ref)
        x_vec = _cross(y_vec, z_vec)
        use_td = False
    plane = _plane_from_axes(center, x_vec, z_vec)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane):
            if center_hole_d > 0.0:
                if use_td:
                    pts = _teardrop_polygon_pts(center_hole_d / 2.0, 0.0)
                    bd.Polygon(*pts, align=None)
                else:
                    bd.Circle(center_hole_d / 2.0)
            for deg in (45.0, 135.0, 225.0, 315.0):
                rad = math.radians(deg)
                hx = (HORN_PCD / 2.0) * math.cos(rad)
                hy = (HORN_PCD / 2.0) * math.sin(rad)
                if use_td:
                    pts = [
                        (hx + px, hy + py)
                        for px, py in _teardrop_polygon_pts(hole_d / 2.0, 0.0)
                    ]
                    bd.Polygon(*pts, align=None)
                else:
                    with bd.Locations((hx, hy)):
                        bd.Circle(hole_d / 2.0)
        bd.extrude(amount=thickness / 2.0, both=True)
    part = bp.part
    part.label = "horn_bolt_cutouts"
    return part


def make_horn_ear(
    side: Literal["spline", "idler"] = "spline",
    arm_thk: float = CLEVIS_ARM_THK,
    hub_od: float = 23.0,
    pad_od: float = HORN_PAD_OD,
    step_out: float = 0.95,
    axis: AxisName = "+Y",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    teardrop_apex: AxisName | None = None,
) -> bd.Part:
    """Build one single-solid clevis ear (`spline` at `+19.25 mm` or `idler` at `-17.85 mm`).

    - Raised `Ø21.0 mm` circular horn seating pad faces inward at `+19.25` (spline)
      or `-17.85` (idler) so the pair spans `37.10 mm` (`+0.60 mm` FDM slip-fit).
    - Outer hub ring (`hub_od`) steps outward by `step_out` (default `0.95 mm` on spline,
      `1.55 mm` on idler if matched to `39.60 mm` span) to clear M2 pan-head screws.
    - Pre-drilled with `4x Ø3.40 mm` on `Ø14.00 mm` PCD + `Ø6.20 mm` center relief.
    """
    z_vec = _AXIS_VECS[axis]
    x_ref = (1.0, 0.0, 0.0) if abs(z_vec[0]) < 0.9 else (0.0, 1.0, 0.0)
    y_vec = _cross(z_vec, x_ref)
    x_vec = _cross(y_vec, z_vec)
    plane = _plane_from_axes(center, x_vec, z_vec)

    if side == "spline":
        pad_z = CLEVIS_PAD_SPLINE
        step_z = max(pad_z + step_out, CLEVIS_STEP_SPLINE)
        outer_z = pad_z + arm_thk
        pad_z0, pad_h = pad_z, outer_z - pad_z
        ring_z0, ring_h = step_z, outer_z - step_z
    else:
        pad_z = CLEVIS_PAD_IDLER
        step_z = min(pad_z - step_out, CLEVIS_STEP_IDLER)
        outer_z = pad_z - arm_thk
        pad_z0, pad_h = outer_z, pad_z - outer_z
        ring_z0, ring_h = outer_z, step_z - outer_z

    with bd.BuildPart() as bp:
        # Raised Ø21 mm horn seating pad (full arm_thk grip for M3x6 bolts)
        with bd.BuildSketch(plane.offset(pad_z0)):
            bd.Circle(pad_od / 2.0)
        bd.extrude(amount=pad_h)
        # Stepped outer hub ring if hub_od > pad_od
        if hub_od > pad_od + 0.1 and ring_h > 0.2:
            with bd.BuildSketch(plane.offset(ring_z0)):
                bd.Circle(hub_od / 2.0)
            bd.extrude(amount=ring_h)
        # Subtract 4x M3 on Ø14 mm PCD + Ø6.2 mm center screw hole
        mid_z = (outer_z + pad_z) / 2.0
        hole_center = (
            center[0] + z_vec[0] * mid_z,
            center[1] + z_vec[1] * mid_z,
            center[2] + z_vec[2] * mid_z,
        )
        bd.add(
            make_horn_bolt_cutouts(
                thickness=arm_thk + 2.0,
                axis=axis,
                center=hole_center,
                teardrop_apex=teardrop_apex,
            ),
            mode=bd.Mode.SUBTRACT,
        )

    part = bp.part
    part.label = f"horn_clevis_ear_{side}"
    return part


def make_dual_horn_clevis_hub(
    arm_thk: float = CLEVIS_ARM_THK,
    hub_od: float = 23.0,
    bridge_len: float = 19.5,
    bridge_width: float = 12.0,
    bridge_thk: float = 6.0,
    axis: AxisName = "+Y",
    bridge_dir: AxisName = "+Z",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    teardrop_apex: AxisName | None = None,
) -> bd.Part:
    """Build a single-solid dual-shear STS3215 horn clevis (`37.10 mm` inner pad span).

    Bridges the `+19.25 mm` (spline) and `-17.85 mm` (idler) raised `Ø21.0 mm` seating
    pads via stepped outer cheek arms (`39.60 mm` inner clearance span) and a solid
    front bridge bar positioned at `bridge_len` along `bridge_dir` (inner face at
    `bridge_len - bridge_thk/2 >= 16.5 mm` clears the `R = 15.97 mm` servo front corners
    across full ±90° rotation).
    """
    z_vec = _AXIS_VECS[axis]
    x_vec = _AXIS_VECS[bridge_dir]
    if abs(_dot(z_vec, x_vec)) > 1e-6:
        raise ValueError(f"axis ({axis}) and bridge_dir ({bridge_dir}) must be orthogonal")
    plane = _plane_from_axes(center, x_vec, z_vec)

    outer_spline = CLEVIS_PAD_SPLINE + arm_thk   # +23.05
    outer_idler = CLEVIS_PAD_IDLER - arm_thk     # -21.65
    arm_len = bridge_len + bridge_thk / 2.0

    with bd.BuildPart() as bp:
        # 1. Spline & idler stepped cheek arms extending from shaft hub to front bridge
        for z0, h in (
            (CLEVIS_STEP_SPLINE, outer_spline - CLEVIS_STEP_SPLINE),
            (outer_idler, CLEVIS_STEP_IDLER - outer_idler),
        ):
            with bd.BuildSketch(plane.offset(z0)):
                bd.Circle(hub_od / 2.0)
                with bd.Locations((arm_len / 2.0, 0.0)):
                    bd.Rectangle(arm_len, bridge_width)
            bd.extrude(amount=h)

        # 2. Raised Ø21.0 mm horn seating pads (+19.25 / -17.85 mm -> exact 37.10 mm span)
        with bd.BuildSketch(plane.offset(CLEVIS_PAD_SPLINE)):
            bd.Circle(HORN_PAD_OD / 2.0)
        bd.extrude(amount=outer_spline - CLEVIS_PAD_SPLINE)

        with bd.BuildSketch(plane.offset(outer_idler)):
            bd.Circle(HORN_PAD_OD / 2.0)
        bd.extrude(amount=CLEVIS_PAD_IDLER - outer_idler)

        # 3. Solid transverse bridge tying both cheeks together cleanly in double shear
        with bd.BuildSketch(plane.offset(outer_idler)):
            with bd.Locations((bridge_len, 0.0)):
                bd.Rectangle(bridge_thk, bridge_width)
        bd.extrude(amount=outer_spline - outer_idler)

        # 4. Subtract 4x M3 on Ø14 mm PCD + Ø6.2 mm center holes through both ears
        for pad_z, out_z in ((CLEVIS_PAD_SPLINE, outer_spline), (CLEVIS_PAD_IDLER, outer_idler)):
            mid_z = (pad_z + out_z) / 2.0
            hc = (
                center[0] + z_vec[0] * mid_z,
                center[1] + z_vec[1] * mid_z,
                center[2] + z_vec[2] * mid_z,
            )
            bd.add(
                make_horn_bolt_cutouts(
                    thickness=arm_thk + 2.0,
                    axis=axis,
                    center=hc,
                    teardrop_apex=teardrop_apex,
                ),
                mode=bd.Mode.SUBTRACT,
            )

    part = bp.part
    part.label = "dual_horn_clevis_hub"
    return part


# =============================================================================
# 9. True Mathematical 20-deg Involute Spur Gear Sector (FDM-Validated)
# =============================================================================
def _involute_tooth_points(
    tooth_center_rad: float,
    r_b: float,
    r_a: float,
    r_f: float,
    theta_b: float,
    n_flank: int = 10,
) -> list[tuple[float, float]]:
    """Return CCW 2D points for one involute tooth from right root to left root."""
    pts: list[tuple[float, float]] = []
    # Right root point (below base circle if r_f < r_b)
    if r_f < r_b:
        a_rf = tooth_center_rad - theta_b
        pts.append((r_f * math.cos(a_rf), r_f * math.sin(a_rf)))

    r_start = max(r_b, r_f)
    # Right involute flank (r_start -> r_a)
    for i in range(n_flank + 1):
        r = r_start + (r_a - r_start) * (i / n_flank)
        phi = math.acos(min(1.0, r_b / r))
        inv_phi = math.tan(phi) - phi
        a = tooth_center_rad - (theta_b - inv_phi)
        pts.append((r * math.cos(a), r * math.sin(a)))

    # Left involute flank (r_a -> r_start)
    for i in range(n_flank, -1, -1):
        r = r_start + (r_a - r_start) * (i / n_flank)
        phi = math.acos(min(1.0, r_b / r))
        inv_phi = math.tan(phi) - phi
        a = tooth_center_rad + (theta_b - inv_phi)
        pts.append((r * math.cos(a), r * math.sin(a)))

    if r_f < r_b:
        a_lf = tooth_center_rad + theta_b
        pts.append((r_f * math.cos(a_lf), r_f * math.sin(a_lf)))

    return pts


def make_involute_gear_sector(
    module: float = 2.0,
    teeth: int = 18,
    thickness: float = 6.25,
    sector_deg: float = 110.0,
    center_angle_deg: float = 180.0,
    backlash: float = 0.15,
    phase_half_tooth: bool = False,
    pressure_angle_deg: float = 20.0,
    bore_d: float = 0.0,
    tip_relief: float = 0.15,
    hub_radius: float = 11.5,
    label: str = "involute_gear_sector",
) -> bd.Part:
    """Build a mathematically exact 20-deg involute spur gear or gear sector in the XY plane.

    Extrudes from `Z = 0` to `Z = thickness`.
    - `module * teeth / 2` = pitch radius (`m=2.0, Z=18 -> r_p = 18.00 mm`).
    - `backlash`: circular tooth thinning per flank (`0.15 mm` per flank = `0.30 mm`
      total circular backlash per tooth at the pitch circle) for crisp FDM meshing.
    - `phase_half_tooth=False` places a **tooth center** at `center_angle_deg`;
      `phase_half_tooth=True` places a **tooth valley** at `center_angle_deg` (`+pi/Z`),
      so a `False` gear at `(+C/2, 0)` with `center_angle_deg=180` meshes directly
      with a `True` gear at `(-C/2, 0)` with `center_angle_deg=0` at `C = m*Z` (or `m*Z + 0.2`).
    - When `sector_deg < 360`, a solid circular hub of `hub_radius` is unioned around
      `(0, 0)` so horn/pivot bolt holes never breach the sector boundary.
    """
    r_p = module * teeth / 2.0
    alpha = math.radians(pressure_angle_deg)
    r_b = r_p * math.cos(alpha)
    r_a = r_p + module - tip_relief
    r_f = r_p - 1.30 * module  # Extra root clearance for 0.4 mm FDM nozzle
    inv_alpha = math.tan(alpha) - alpha

    # Half-tooth angle at pitch circle, thinned by `backlash` per flank
    psi_p = math.pi / (2.0 * teeth) - backlash / r_p
    if psi_p <= 0.0:
        raise ValueError("backlash too large for tooth size")
    theta_b = psi_p + inv_alpha

    pitch_ang = 2.0 * math.pi / teeth
    c_rad = math.radians(center_angle_deg)
    full_gear = sector_deg >= 359.0

    # Select tooth indices k in ascending angular order
    if full_gear:
        offset = 0.5 * pitch_ang if phase_half_tooth else 0.0
        tooth_angles = [c_rad + offset + k * pitch_ang for k in range(teeth)]
    else:
        half_sec = math.radians(sector_deg) / 2.0
        offset = 0.5 * pitch_ang if phase_half_tooth else 0.0
        # Find all k whose tooth center falls within the sector arc
        k_max = int(math.ceil((half_sec + pitch_ang) / pitch_ang)) + 1
        tooth_angles = []
        for k in range(-k_max, k_max + 1):
            ang = offset + k * pitch_ang
            if abs(ang) <= half_sec - 0.15 * pitch_ang:
                tooth_angles.append(c_rad + ang)
        if not tooth_angles:
            raise ValueError(f"sector_deg ({sector_deg}) too small to hold any teeth")

    # Assemble closed 2D outline
    outline: list[tuple[float, float]] = []
    for idx, tc in enumerate(tooth_angles):
        t_pts = _involute_tooth_points(tc, r_b, r_a, r_f, theta_b, n_flank=8)
        if idx > 0:
            # Smooth root-circle arc between previous tooth left root and this tooth right root
            prev_a = math.atan2(outline[-1][1], outline[-1][0])
            curr_a = math.atan2(t_pts[0][1], t_pts[0][0])
            da = (curr_a - prev_a) % (2.0 * math.pi)
            if da > 1e-4 and da < math.pi:
                for step in (0.33, 0.67):
                    am = prev_a + da * step
                    outline.append((r_f * math.cos(am), r_f * math.sin(am)))
        outline.extend(t_pts)

    if full_gear:
        # Close root arc from last tooth back to first tooth
        prev_a = math.atan2(outline[-1][1], outline[-1][0])
        curr_a = math.atan2(outline[0][1], outline[0][0])
        da = (curr_a - prev_a) % (2.0 * math.pi)
        if da > 1e-4 and da < math.pi:
            for step in (0.33, 0.67):
                am = prev_a + da * step
                outline.append((r_f * math.cos(am), r_f * math.sin(am)))
    else:
        # Extend slightly past last/first tooth along root circle and close to origin
        a_end = math.atan2(outline[-1][1], outline[-1][0]) + 0.12 * pitch_ang
        a_start = math.atan2(outline[0][1], outline[0][0]) - 0.12 * pitch_ang
        outline.append((r_f * math.cos(a_end), r_f * math.sin(a_end)))
        outline.append((0.0, 0.0))
        outline.insert(0, (r_f * math.cos(a_start), r_f * math.sin(a_start)))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*outline, align=None)
            if not full_gear and hub_radius > 0.0:
                bd.Circle(hub_radius)
            if bore_d > 0.0:
                bd.Circle(bore_d / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=thickness)

    part = bp.part
    part.label = label
    return part


# =============================================================================
# 10. Accurate Multi-Part Visual STS3215 Assembly (for STEP Verification)
# =============================================================================
def make_sts3215_assembly(
    shaft_pos: tuple[float, float, float] = (0.0, 0.0, 48.0),
    shaft_axis: AxisName = "+Y",
    body_dir: AxisName = "-Z",
    include_idler_horn: bool = True,
    horn_angle_deg: float = 0.0,
) -> bd.Compound:
    """Build an accurate multi-part Feetech STS3215 visual Compound for STEP assemblies.

    Shows:
    - Dark charcoal servo body (`45.22 x 24.72 x 32.00 mm` properly offset `-12.50 mm`
      from shaft) with raised spline sticker boss (`+17.50 mm`) and rear wire block
      (`-17.50 mm`).
    - Ivory twin Molex 5264-3P bus connector sockets on the `-Z_s` rear wire face.
    - Bright aluminum front 25T spline horn (`Ø20.0 x 2.50 mm` at `+18.95 mm`) with
      `4x Ø3.0 mm` tapped holes on `Ø14.0 mm` PCD and center spline screw.
    - Bright aluminum rear idler horn (`Ø20.0 x 2.00 mm` at `-17.55 mm`) with
      `4x Ø3.0 mm` tapped holes on `Ø14.0 mm` PCD and center idler screw.
    """
    plane = servo_frame_plane(shaft_pos, shaft_axis, body_dir)

    # 1. Servo main body + sticker boss + wire block
    with bd.BuildPart() as body_bp:
        # Main shell (32.00 mm across M2 boss planes: Z_s in [-15.60, +16.40])
        with bd.BuildSketch(plane.offset(STS_M2_PLANE_IDLER)):
            with bd.Locations((-STS_SHAFT_FROM_CENTER, 0.0)):
                bd.RectangleRounded(STS_LEN, STS_WID, radius=1.2)
        bd.extrude(amount=STS_M2_PLANE_SPLINE - STS_M2_PLANE_IDLER)

        # Spline-side (+Z_s) raised sticker boss (14.00 mm wide to +17.50)
        with bd.BuildSketch(plane.offset(STS_M2_PLANE_SPLINE)):
            with bd.Locations((-18.5, 0.0)):
                bd.Rectangle(25.5, STS_STICKER_W)
        bd.extrude(amount=STS_STICKER_Z - STS_M2_PLANE_SPLINE)

        # Wire/idler-side (-Z_s) raised rear wire block (18.48 mm wide to -17.50)
        with bd.BuildSketch(plane.offset(STS_WIRE_BLOCK_Z)):
            with bd.Locations((-21.5, 0.0)):
                bd.Rectangle(18.0, STS_WIRE_BLOCK_W)
        bd.extrude(amount=STS_M2_PLANE_IDLER - STS_WIRE_BLOCK_Z)

        # Spline shaft shoulder boss (Ø9.0 mm around shaft)
        with bd.BuildSketch(plane.offset(STS_M2_PLANE_SPLINE)):
            bd.Circle(4.5)
        bd.extrude(amount=0.8)

    body = body_bp.part
    body.label = "sts3215_body"
    body.color = bd.Color(0.14, 0.14, 0.16)

    # 2. Twin Molex 5264-3P bus socket block on -Z_s face (single solid)
    with bd.BuildPart() as molex_bp:
        with bd.BuildSketch(plane.offset(STS_WIRE_BLOCK_Z - 0.5)):
            with bd.Locations((-14.1, 0.0)):
                bd.Rectangle(6.2, 17.8)
        bd.extrude(amount=2.4)
        with bd.BuildSketch(plane.offset(STS_WIRE_BLOCK_Z - 0.6)):
            for sy in (-4.4, 4.4):
                with bd.Locations((-14.1, sy)):
                    bd.Rectangle(4.0, 6.8)
        bd.extrude(amount=1.2, mode=bd.Mode.SUBTRACT)
    molex = molex_bp.part
    molex.label = "sts3215_molex_ports"
    molex.color = bd.Color(0.88, 0.86, 0.80)

    def _build_horn(z_outer: float, thk: float, screw_protrude: float, label: str) -> bd.Part:
        sign = 1.0 if z_outer > 0 else -1.0
        z_start = z_outer - thk if sign > 0 else z_outer
        with bd.BuildPart() as hbp:
            with bd.BuildSketch(plane.offset(z_start)):
                bd.Circle(HORN_OD / 2.0)
                for deg in (45.0, 135.0, 225.0, 315.0):
                    rad = math.radians(deg + horn_angle_deg)
                    with bd.Locations((
                        (HORN_PCD / 2.0) * math.cos(rad),
                        (HORN_PCD / 2.0) * math.sin(rad),
                    )):
                        bd.Circle(1.5)  # M3 tapped bore visual
            bd.extrude(amount=thk)
            # Center spline/idler screw head
            z_scr = z_outer if sign > 0 else z_outer - screw_protrude
            with bd.BuildSketch(plane.offset(z_scr)):
                bd.Circle(2.7)
            bd.extrude(amount=screw_protrude)
        hp = hbp.part
        hp.label = label
        hp.color = bd.Color(0.78, 0.80, 0.84)
        return hp

    spline_horn = _build_horn(HORN_FACE_SPLINE, HORN_THK_SPLINE, 1.3, "sts3215_spline_horn")
    children = [body, molex, spline_horn]
    if include_idler_horn:
        idler_horn = _build_horn(HORN_FACE_IDLER, HORN_THK_IDLER, 0.8, "sts3215_idler_horn")
        children.append(idler_horn)

    return bd.Compound(children=children, label="feetech_sts3215_assembly")
