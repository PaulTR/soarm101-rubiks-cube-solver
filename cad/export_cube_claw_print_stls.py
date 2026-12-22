"""Export print-bed-oriented, supports-OFF individual FDM STLs for Cube Claw v2.

Outputs 9 unique structural STLs (12 printed pieces per gripper; 24 for dual-arm)
plus 1 optional ribbed TPU 85A/95A grip pad STL, all flat on Z = 0, centered at
X = 0, Y = 0, with fine mesh resolution (0.03 mm linear / 5 deg angular) so involute
m=2.0 gear teeth and Ø3.25 mm pivot bores slice crisply.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

CAD_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CAD_ROOT))

from cadgen import build123d as bd
from src.cube_claw import (
    SILICONE_H_Z,
    SILICONE_W_Y,
    build_cube_claw_parts,
)

OUT_DIR = CAD_ROOT / "STL" / "cube_claw_print_pack"
SKILL_STL_DIR = Path.home() / ".agents" / "skills" / "rubikscube" / "resources" / "print_stls"


def _drop_to_bed(part: bd.Part) -> bd.Part:
    """Center part in XY around (0, 0) and rest its lowest face dead-flat on Z = 0.000."""
    bb = part.bounding_box()
    cx = 0.5 * (bb.min.X + bb.max.X)
    cy = 0.5 * (bb.min.Y + bb.max.Y)
    return part.moved(bd.Location((-cx, -cy, -bb.min.Z)))


def build_optional_tpu_pad() -> bd.Part:
    """Build 23.6 x 13.1 x 2.2 mm printable TPU grip pad with 0.5 mm micro-grip ribs.

    Fits inside the 24.0 x 13.5 x 0.8 mm recessed pocket on `jaw_left` / `jaw_right`
    with 0.20 mm perimeter clearance and protrudes 1.40 mm proud for compliant grip.
    Print flat on Z = 0 in Shore 85A (recommended) or 95A TPU (15% gyroid infill).
    """
    pad_w = SILICONE_W_Y - 0.40   # 23.60 mm
    pad_h = SILICONE_H_Z - 0.40   # 13.10 mm
    base_thk = 1.70               # 1.70 mm solid compliant base
    rib_h = 0.50                  # +0.50 mm raised grip ribs -> 2.20 mm total thickness
    rib_w = 1.20
    rib_pitch = 2.60

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RectangleRounded(pad_w, pad_h, radius=0.8)
        bd.extrude(amount=base_thk)

        # Raised traction ribs on +Z contact face (cross-ribbed for both lift & twist torque!)
        with bd.BuildSketch(bd.Plane.XY.offset(base_thk)):
            n_ribs_x = int((pad_w - 2.4) // rib_pitch)
            for i in range(-n_ribs_x // 2, n_ribs_x // 2 + 1):
                with bd.Locations((i * rib_pitch, 0.0)):
                    bd.Rectangle(rib_w, pad_h - 1.6)
            for y_off in (-3.6, 0.0, +3.6):
                with bd.Locations((0.0, y_off)):
                    bd.Rectangle(pad_w - 2.0, rib_w)
        bd.extrude(amount=rib_h)

    part = bp.part
    part.label = "cube_claw_optional_tpu_pad"
    return _drop_to_bed(part)


def orient_for_print(parts: dict[str, bd.Part]) -> list[tuple[str, int, str, bd.Part]]:
    """Orient every Cube Claw v2 part onto its optimal supports-OFF flat build-plate face.

    Returns list of (filename, qty_per_gripper, material_note, oriented_part).
    """
    def _rx(p: bd.Part, deg: float) -> bd.Part:
        return p.moved(bd.Location((0.0, 0.0, 0.0), (deg, 0.0, 0.0)))

    return [
        # 1. Base cradle: upright on Z=0 wrist pedestal (teardrop bores apex +Z, <=48 deg flare)
        ("01_base_cradle_x1.stl", 1, "PLA+/PETG", _drop_to_bed(parts["base"])),
        # 2. Master crank front (+Y outer face down on Z=0, raised Ø21 horn boss facing UP!)
        ("02_master_crank_front_x1.stl", 1, "PLA+/PETG", _drop_to_bed(_rx(parts["master_crank_front"], -90.0))),
        # 3. Master crank rear (-Y outer face down on Z=0, raised Ø21 horn boss facing UP!)
        ("03_master_crank_rear_x1.stl", 1, "PLA+/PETG", _drop_to_bed(_rx(parts["master_crank_rear"], +90.0))),
        # 4. Slave crank front (+Y outer face down on Z=0, inner key pocket facing UP!)
        ("04_slave_crank_front_x1.stl", 1, "PLA+/PETG", _drop_to_bed(_rx(parts["slave_crank_front"], -90.0))),
        # 5. Slave crank rear (-Y outer face down on Z=0, inner key pocket facing UP!)
        ("05_slave_crank_rear_x1.stl", 1, "PLA+/PETG", _drop_to_bed(_rx(parts["slave_crank_rear"], +90.0))),
        # 6. Slave anti-twist spacer: flat on side face (40.2 mm span along bed for max bending strength)
        ("06_slave_spacer_x1.stl", 1, "PLA+/PETG", _drop_to_bed(parts["slave_spacer"])),
        # 7. Parallel idler link: dead-flat 4.0 mm plate (print 4x per gripper, 8x dual-arm!)
        ("07_idler_link_x4.stl", 4, "PLA+/PETG", _drop_to_bed(_rx(parts["idler_link"], -90.0))),
        # 8. Left jaw paddle: upright on flat Z=83 bridge base (teardrop bores apex +Z, <=45 deg ramps)
        ("08_jaw_left_x1.stl", 1, "PLA+/PETG", _drop_to_bed(parts["jaw_left"])),
        # 9. Right jaw paddle: upright on flat Z=83 bridge base
        ("09_jaw_right_x1.stl", 1, "PLA+/PETG", _drop_to_bed(parts["jaw_right"])),
        # 10. Optional 3D-printable ribbed TPU grip pad (print 2x per gripper in 85A/95A TPU)
        ("10_optional_tpu_pad_x2.stl", 2, "TPU 85A/95A (optional)", build_optional_tpu_pad()),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SKILL_STL_DIR.mkdir(parents=True, exist_ok=True)

    parts = build_cube_claw_parts()
    oriented = orient_for_print(parts)

    print(f"Exporting {len(oriented)} print-bed-oriented STLs to {OUT_DIR} ...")
    total_vol_cm3 = 0.0
    for fname, qty, mat, part in oriented:
        out_path = OUT_DIR / fname
        bd.export_stl(part, str(out_path), tolerance=0.03, angular_tolerance=0.08)
        shutil.copy2(out_path, SKILL_STL_DIR / fname)
        bb = part.bounding_box()
        vol_cm3 = float(part.volume) / 1000.0
        mass_g = vol_cm3 * (0.85 if "TPU" in mat else 0.65)
        if "TPU" not in mat:
            total_vol_cm3 += vol_cm3 * qty
        print(
            f"  {fname:30s} | qty={qty}x (dual={qty*2}x) | "
            f"size={bb.size.X:5.1f} x {bb.size.Y:5.1f} x {bb.size.Z:5.1f} mm | "
            f"z_min={bb.min.Z:+.4f} | mass={mass_g:4.1f}g ea | {mat}"
        )

    print(f"\nTotal rigid printed PLA+/PETG mass per gripper (12 pieces): {total_vol_cm3 * 0.65:.1f} g (dual-arm 24 pieces: {total_vol_cm3 * 1.30:.1f} g)")
    print(f"Copied all STLs to {SKILL_STL_DIR}")


if __name__ == "__main__":
    main()
