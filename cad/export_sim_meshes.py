"""Export watertight visual meshes (in meters) and mechanical metrics for MuJoCo simulation.

Validates single-solid B-Rep integrity of every v2 printable CAD part, computes realistic
FDM printed PLA+/PETG masses (~0.65 g/cm^3 effective density @ 4 perimeters + 30% gyroid
infill), exports pivot-aligned MuJoCo visual STLs (including the real STS3215 body & dual
aluminum horns in each gripper's exact CAD pose), and writes `assets/grippers/gripper_metrics.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))
sys.path.insert(0, str(ROOT / "cad" / "src"))

import build123d as bd
import trimesh

from lib.so101_interface import make_sts3215_assembly
import cube_claw

OUT_DIR = ROOT / "assets" / "grippers"
EFFECTIVE_FDM_DENSITY_G_CM3 = 0.65  # PLA+/PETG ~1.25 g/cm^3 at 4 walls + ~30% gyroid infill
STEEL_DENSITY_G_CM3 = 7.90
STS3215_MASS_G = 55.0


def _export_shape_m(shape: bd.Shape | bd.Compound, out_stl: Path,
                    shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
                    tol: float = 0.08) -> tuple[bool, list[float], list[list[float]], int]:
    """Export a build123d shape (shifted by shift_mm) to a meter-scale STL."""
    shifted = shape.moved(bd.Location(shift_mm)) if shift_mm != (0.0, 0.0, 0.0) else shape
    tmp = out_stl.with_name(out_stl.stem + "_mm_tmp.stl")
    bd.export_stl(shifted, str(tmp), tolerance=tol, angular_tolerance=0.15)
    mesh = trimesh.load(str(tmp), force="mesh")
    wt = bool(mesh.is_watertight)
    extents_mm = [round(float(x), 2) for x in mesh.extents]
    bounds_mm = [
        [round(float(x), 2) for x in mesh.bounds[0]],
        [round(float(x), 2) for x in mesh.bounds[1]],
    ]
    mesh.apply_scale(0.001)
    mesh.export(str(out_stl))
    tmp.unlink(missing_ok=True)
    return wt, extents_mm, bounds_mm, int(len(mesh.faces))


def _export_sts3215_visuals(gdir: Path, shaft_pos: tuple[float, float, float],
                            shaft_axis: str = "+Y", body_dir: str = "-Z") -> None:
    """Export real STS3215 body+Molex and dual silver aluminum horns in gripper CAD frame."""
    asm = make_sts3215_assembly(shaft_pos=shaft_pos, shaft_axis=shaft_axis, body_dir=body_dir)
    body_parts = [c for c in asm.children if "horn" not in (c.label or "").lower()]
    horn_parts = [c for c in asm.children if "horn" in (c.label or "").lower()]
    _export_shape_m(bd.Compound(children=body_parts), gdir / "sts3215_body.stl", tol=0.12)
    _export_shape_m(bd.Compound(children=horn_parts), gdir / "sts3215_horns.stl", tol=0.12)


def export_all() -> dict:
    # Quantity multipliers & hardware flags for accurate BOM mass accounting
    part_specs = {
        "cube_claw": {
            "builder": cube_claw.build_cube_claw_parts,
            "qty": {"idler_link": 4},
            "non_printed": set(),
            "fasteners_g": 18.0,
            "servo": (cube_claw.SHAFT_POS, "+Y", "-Z"),
        },
    }

    report: dict = {}

    for gname, cfg in part_specs.items():
        gdir = OUT_DIR / gname
        gdir.mkdir(parents=True, exist_ok=True)
        # Clean stale v1 STLs
        for old in gdir.glob("*.stl"):
            old.unlink()

        parts = cfg["builder"]()
        g_info: dict = {
            "parts": {},
            "printed_vol_cm3": 0.0,
            "printed_mass_g": 0.0,
            "hardware_mass_g": round(STS3215_MASS_G + cfg["fasteners_g"], 1),
            "total_with_servo_g": 0.0,
        }

        # 1. Validate & measure every individual CAD part
        for pname, solid in parts.items():
            qty = int(cfg["qty"].get(pname, 1))
            is_non_printed = pname in cfg["non_printed"]
            n_solids = len(solid.solids())
            is_valid = bool(solid.is_valid)
            vol_cm3 = solid.volume / 1000.0
            density = STEEL_DENSITY_G_CM3 if is_non_printed else EFFECTIVE_FDM_DENSITY_G_CM3
            unit_mass_g = vol_cm3 * density

            # Export individual part STL (check watertightness)
            wt, extents_mm, bounds_mm, faces = _export_shape_m(solid, gdir / f"{pname}.stl")

            g_info["parts"][pname] = {
                "file": str((gdir / f"{pname}.stl").relative_to(ROOT)),
                "qty": qty,
                "printed": not is_non_printed,
                "n_solids": n_solids,
                "is_valid": is_valid,
                "watertight": wt,
                "volume_cm3": round(vol_cm3, 2),
                "unit_mass_g": round(unit_mass_g, 1),
                "total_mass_g": round(unit_mass_g * qty, 1),
                "extents_mm": extents_mm,
                "bounds_mm": bounds_mm,
                "faces": faces,
            }
            if is_non_printed:
                g_info["hardware_mass_g"] = round(g_info["hardware_mass_g"] + unit_mass_g * qty, 1)
            else:
                g_info["printed_vol_cm3"] = round(g_info["printed_vol_cm3"] + vol_cm3 * qty, 2)
                g_info["printed_mass_g"] = round(g_info["printed_mass_g"] + unit_mass_g * qty, 1)

        g_info["total_with_servo_g"] = round(g_info["printed_mass_g"] + g_info["hardware_mass_g"], 1)

        # 2. Export real STS3215 body + dual silver aluminum horns in exact CAD pose
        spos, saxis, bdir = cfg["servo"]
        _export_sts3215_visuals(gdir, spos, saxis, bdir)

        # 3. Export kinematic-frame combined visual meshes for multi-part linkages
        if gname == "cube_claw":
            x_main = cube_claw.X_MASTER
            x_sec = cube_claw.X_SEC_L
            z_main = cube_claw.Z_MAIN
            z_up = cube_claw.Z_JAW_PIV_NOMINAL

            master_cmp = bd.Compound(children=[parts["master_crank_front"], parts["master_crank_rear"]])
            _export_shape_m(master_cmp, gdir / "master_crank_sim.stl", (-x_main, 0.0, -z_main))

            slave_cmp = bd.Compound(children=[
                parts["slave_crank_front"], parts["slave_crank_rear"], parts["slave_spacer"]
            ])
            _export_shape_m(slave_cmp, gdir / "slave_crank_sim.stl", (+x_main, 0.0, -z_main))

            # 4 identical idler links: pair front (+Y) & rear (-Y) on +X and -X outer pivots
            il_front_p = parts["idler_link"]
            il_rear_p = il_front_p.mirror(bd.Plane.XZ)
            idler_left_cmp = bd.Compound(children=[il_front_p, il_rear_p])
            _export_shape_m(idler_left_cmp, gdir / "idler_left_sim.stl", (-x_sec, 0.0, -z_main))

            idler_right_cmp = idler_left_cmp.mirror(bd.Plane.YZ)
            _export_shape_m(idler_right_cmp, gdir / "idler_right_sim.stl", (+x_sec, 0.0, -z_main))

            # Upper jaws shifted to their upper crank pivot frames (±X_MAIN, 0, Z_MAIN + LINK_LENGTH)
            _export_shape_m(parts["jaw_left"], gdir / "jaw_left_sim.stl", (-x_main, 0.0, -z_up))
            _export_shape_m(parts["jaw_right"], gdir / "jaw_right_sim.stl", (+x_main, 0.0, -z_up))

        report[gname] = g_info

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    export_all()
