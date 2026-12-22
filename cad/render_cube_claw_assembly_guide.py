"""Stage 1 (mujoco-studio python): Render crisp LEGO/IKEA ink-outlined 3D CAD assets for Cube Claw v2.

Produces 2x-supersampled cel-shaded technical line-art illustrations using MuJoCo's
RGB + metric Depth + Geom Segmentation passes:
  - Razor-sharp black ink silhouette, part-boundary, and internal normal-crease outlines
  - Pure white IKEA/LEGO paper backdrop (transparent RGBA for isolated part thumbnails)
  - Real 6-sided hexagonal M3 nuts (with visible blue nylon collar on DIN 985 nylocs)
  - Bold crimson 3D LEGO insertion arrows with conical arrowheads
  - 18 isolated part & hardware thumbnails (for LEGO top-left Parts Boxes & Inventory Spread)
  - Cover hero render, Steps 1..10 main illustrations, 4 magnified Zoom Loupes, & Step 11 dual-arm bench!
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import zlib
import mujoco
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

MESH_DIR = WORKSPACE_DIR / "assets/grippers/cube_claw"
SO101_ASSETS = WORKSPACE_DIR / "assets/robotstudio_so101/assets"
OUT_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (WORKSPACE_DIR / "docs" / "_build_manual")
PARTS_DIR = OUT_DIR / "parts"


# =============================================================================
# Fast Pure-Python PNG Writer (RGB or RGBA)
# =============================================================================
def write_png(path: Path, img: np.ndarray) -> None:
    h, w, c = img.shape
    assert c in (3, 4)
    color_type = 2 if c == 3 else 6
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _lookat_quat(pos: list[float], target: list[float], up_vec: list[float] | None = None) -> list[float]:
    p = np.array(pos, dtype=float)
    t = np.array(target, dtype=float)
    z = p - t
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0] if up_vec is None else up_vec, dtype=float)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    else:
        x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q.tolist()


def _quat_from_z_to(vec: np.ndarray) -> list[float]:
    """Quaternion rotating local +Z onto unit vector `vec`."""
    v = np.asarray(vec, dtype=float)
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, v), -1.0, 1.0))
    if dot > 0.999999:
        return [1.0, 0.0, 0.0, 0.0]
    if dot < -0.999999:
        return [0.0, 1.0, 0.0, 0.0]
    axis = np.cross(z, v)
    axis /= np.linalg.norm(axis)
    ang = math.acos(dot)
    return [math.cos(ang / 2.0), *(math.sin(ang / 2.0) * axis).tolist()]


# =============================================================================
# LEGO / IKEA Ink-Line & Cel-Shading Post-Processor (2x Supersampled!)
# =============================================================================
def _dilate3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    out = mask.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def _erode3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.ones_like(mask, dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out &= p[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def _render_lego_ink(
    spec: mujoco.MjSpec,
    cam_pos: list[float],
    cam_tgt: list[float],
    out_path: Path,
    width: int = 1280,
    height: int = 840,
    fovy: float = 36.0,
    transparent: bool = False,
    up_vec: list[float] | None = None,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    crease_deg: float = 32.0,
    depth_jump_m: float = 0.0024,
    bold_outer: bool = True,
    autocrop_rgba: bool = False,
) -> None:
    """Render 2x-supersampled LEGO/IKEA ink-outlined illustration from MuJoCo RGB+Depth+Seg."""
    ss = 2
    rw, rh = width * ss, height * ss
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), rw)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), rh)
    spec.visual.map.znear = 0.006
    spec.visual.map.zfar = 2.5

    c = spec.worldbody.add_camera()
    c.name = "lego_cam"
    c.pos = cam_pos
    c.quat = _lookat_quat(cam_pos, cam_tgt, up_vec=up_vec)
    c.fovy = fovy

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    ren = mujoco.Renderer(model, height=rh, width=rw)
    ren.update_scene(data, camera="lego_cam")
    rgb = ren.render().astype(np.float32)

    ren.enable_depth_rendering()
    ren.update_scene(data, camera="lego_cam")
    depth = ren.render().astype(np.float32)
    ren.disable_depth_rendering()

    ren.enable_segmentation_rendering()
    ren.update_scene(data, camera="lego_cam")
    seg = ren.render()
    ren.disable_segmentation_rendering()
    ren.close()

    gid = seg[:, :, 0]
    fg = gid >= 0

    # 1. Clean bright LEGO/IKEA cel-shading tone curve (lifts dark crevices, keeps pure colors crisp)
    shaded = np.clip(rgb * 1.07 + 10.0, 0.0, 255.0)
    bg_arr = np.array(bg_rgb, dtype=np.float32)
    shaded[~fg] = bg_arr

    # 2. Outer silhouette & inter-geom boundary edges (from exact geom ID map!)
    diff_h = gid[:, :-1] != gid[:, 1:]
    diff_v = gid[:-1, :] != gid[1:, :]
    seg_edge = np.zeros((rh, rw), dtype=bool)
    seg_edge[:, :-1] |= diff_h
    seg_edge[:, 1:] |= diff_h
    seg_edge[:-1, :] |= diff_v
    seg_edge[1:, :] |= diff_v

    # Separate outer contour (fg <-> bg) for slightly bolder LEGO primary silhouette!
    outer_contour = seg_edge & (~fg | (fg & ~_erode3(fg)))
    if bold_outer:
        outer_contour = _dilate3(outer_contour)
    inner_part_edge = seg_edge & fg

    # 3. Internal surface-normal crease edges + self-occlusion depth jumps (pure IKEA line-art look!)
    fy = (rh * 0.5) / math.tan(math.radians(fovy * 0.5))
    ys, xs = np.mgrid[0:rh, 0:rw].astype(np.float32)
    X = (xs - rw * 0.5) * depth / fy
    Y = (ys - rh * 0.5) * depth / fy
    Z = depth

    # Compute surface normals via central differences inside each continuous geom region
    same_x = (gid[:, 2:] == gid[:, :-2]) & (gid[:, 1:-1] >= 0)
    same_y = (gid[2:, :] == gid[:-2, :]) & (gid[1:-1, :] >= 0)
    valid_n = same_x[1:-1, :] & same_y[:, 1:-1]

    dPx = np.stack([
        X[1:-1, 2:] - X[1:-1, :-2],
        Y[1:-1, 2:] - Y[1:-1, :-2],
        Z[1:-1, 2:] - Z[1:-1, :-2],
    ], axis=-1)
    dPy = np.stack([
        X[2:, 1:-1] - X[:-2, 1:-1],
        Y[2:, 1:-1] - Y[:-2, 1:-1],
        Z[2:, 1:-1] - Z[:-2, 1:-1],
    ], axis=-1)
    N_inner = np.cross(dPx, dPy)
    norm_len = np.linalg.norm(N_inner, axis=-1, keepdims=True)
    N_inner = N_inner / np.maximum(norm_len, 1e-12)

    N = np.zeros((rh, rw, 3), dtype=np.float32)
    N[1:-1, 1:-1] = N_inner
    V = np.zeros((rh, rw), dtype=bool)
    V[1:-1, 1:-1] = valid_n

    cos_thresh = math.cos(math.radians(crease_deg))
    dot_h = np.sum(N[:, :-1] * N[:, 1:], axis=-1)
    dot_v = np.sum(N[:-1, :] * N[1:, :], axis=-1)
    pair_h = V[:, :-1] & V[:, 1:] & (gid[:, :-1] == gid[:, 1:])
    pair_v = V[:-1, :] & V[1:, :] & (gid[:-1, :] == gid[1:, :])

    dz_h = np.abs(Z[:, :-1] - Z[:, 1:])
    dz_v = np.abs(Z[:-1, :] - Z[1:, :])
    same_h = (gid[:, :-1] == gid[:, 1:]) & (gid[:, :-1] >= 0)
    same_v = (gid[:-1, :] == gid[1:, :]) & (gid[:-1, :] >= 0)

    crease = np.zeros((rh, rw), dtype=bool)
    ch = (pair_h & (dot_h < cos_thresh)) | (same_h & (dz_h > depth_jump_m))
    cv = (pair_v & (dot_v < cos_thresh)) | (same_v & (dz_v > depth_jump_m))
    crease[:, :-1] |= ch
    crease[:-1, :] |= cv

    # Composite crisp black technical ink (primary contour = rich ink black, creases = crisp charcoal)
    ink_dark = np.array([22.0, 26.0, 32.0], dtype=np.float32)
    ink_crease = np.array([46.0, 52.0, 62.0], dtype=np.float32)

    # Apply subtle crease ink first, then part boundaries, then bold outer contour!
    shaded[crease] = shaded[crease] * 0.28 + ink_crease * 0.72
    shaded[inner_part_edge] = shaded[inner_part_edge] * 0.14 + ink_dark * 0.86
    shaded[outer_contour] = ink_dark

    if transparent:
        alpha = np.where(fg | outer_contour, 255.0, 0.0).astype(np.float32)
        rgba_hi = np.dstack([shaded, alpha])
        # 2x2 supersample downsample!
        rgba = rgba_hi.reshape(height, ss, width, ss, 4).mean(axis=(1, 3))
        out_img = np.clip(rgba, 0, 255).astype(np.uint8)
        if autocrop_rgba:
            ys_nz, xs_nz = np.where(out_img[:, :, 3] > 12)
            if len(ys_nz) > 0:
                pad = 12
                y0 = max(0, int(ys_nz.min()) - pad)
                y1 = min(height, int(ys_nz.max()) + pad + 1)
                x0 = max(0, int(xs_nz.min()) - pad)
                x1 = min(width, int(xs_nz.max()) + pad + 1)
                crop = out_img[y0:y1, x0:x1]
                # Center into a clean square canvas!
                ch_i, cw_i = crop.shape[:2]
                side = max(ch_i, cw_i)
                sq = np.zeros((side, side, 4), dtype=np.uint8)
                oy = (side - ch_i) // 2
                ox = (side - cw_i) // 2
                sq[oy : oy + ch_i, ox : ox + cw_i] = crop
                out_img = sq
        write_png(out_path, out_img)
    else:
        rgb_lo = shaded.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
        write_png(out_path, np.clip(rgb_lo, 0, 255).astype(np.uint8))

    print(f"Rendered {out_path.name}")


# =============================================================================
# Procedural LEGO/IKEA Hardware Meshes (Real 6-Sided Hex Nuts & 3D Arrow Cones!)
# =============================================================================
def _add_procedural_meshes(spec: mujoco.MjSpec) -> None:
    # 1. Real 6-sided hexagonal M3 nut prism (AF = 5.5 mm -> circumradius = 3.175 mm, half-height = 1.25 mm)
    m_hex = spec.add_mesh()
    m_hex.name = "m_hex_m3"
    r_hex, hh = 0.00320, 0.00125
    hv: list[float] = []
    for z in (-hh, +hh):
        for k in range(6):
            a = k * math.pi / 3.0 + math.pi / 6.0  # Flat-to-flat along X for crisp pocket alignment!
            hv.extend([r_hex * math.cos(a), r_hex * math.sin(a), z])
    m_hex.uservert = hv

    # 2. 6-sided slightly thicker hex body for DIN 985 Nyloc (metal section 2.5 mm + blue collar on +Z)
    m_nyl = spec.add_mesh()
    m_nyl.name = "m_nyloc_hex"
    r_n, hn = 0.00320, 0.00135
    nv: list[float] = []
    for z in (-hn, +hn):
        for k in range(6):
            a = k * math.pi / 3.0 + math.pi / 6.0
            nv.extend([r_n * math.cos(a), r_n * math.sin(a), z])
    m_nyl.uservert = nv

    # 3. 3D Conical Arrowhead pointing along +Z (base at Z = 0, radius = 2.6 mm, tip at Z = 6.2 mm)
    m_cone = spec.add_mesh()
    m_cone.name = "m_arrow_cone"
    cv: list[float] = [0.0, 0.0, 0.0062]
    for k in range(16):
        a = k * 2.0 * math.pi / 16.0
        cv.extend([0.0025 * math.cos(a), 0.0025 * math.sin(a), 0.0])
    m_cone.uservert = cv

    # 4. Small 3D Conical Arrowhead (for tight bolts/loupes: radius = 1.8 mm, height = 4.4 mm)
    m_scone = spec.add_mesh()
    m_scone.name = "m_arrow_cone_sm"
    scv: list[float] = [0.0, 0.0, 0.0044]
    for k in range(16):
        a = k * 2.0 * math.pi / 16.0
        scv.extend([0.00175 * math.cos(a), 0.00175 * math.sin(a), 0.0])
    m_scone.uservert = scv


def _base_lego_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    # Clean, bright, even IKEA/LEGO technical-manual lighting (high ambient -> flat clean cel tones!)
    spec.visual.headlight.diffuse = [0.46, 0.46, 0.46]
    spec.visual.headlight.ambient = [0.56, 0.56, 0.58]
    spec.visual.headlight.specular = [0.06, 0.06, 0.07]

    sky = spec.add_texture()
    sky.name = "pure_paper"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [1.0, 1.0, 1.0]
    sky.rgb2 = [1.0, 1.0, 1.0]
    sky.width = 64
    sky.height = 64

    l1 = spec.worldbody.add_light()
    l1.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    l1.pos = [0.3, 0.3, 0.5]
    l1.dir = [-0.45, -0.50, -0.75]
    l1.diffuse = [0.44, 0.44, 0.44]
    l1.castshadow = False

    l2 = spec.worldbody.add_light()
    l2.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    l2.pos = [-0.3, -0.3, 0.4]
    l2.dir = [0.55, 0.50, -0.65]
    l2.diffuse = [0.28, 0.29, 0.31]
    l2.castshadow = False

    # Authentic LEGO/IKEA palette:
    # - Already-installed parts -> crisp IKEA light cool-white/silver (zero visual noise!)
    # - New parts in THIS step -> joyful vivid LEGO instruction colors!
    mats = {
        # Installed (clean IKEA off-white / muted gray-blue so new parts jump off the page!)
        "inst_base":    ([0.85, 0.88, 0.92, 1.0], 0.65, 0.0),
        "inst_servo":   ([0.34, 0.37, 0.43, 1.0], 0.55, 0.05),
        "inst_horn":    ([0.82, 0.85, 0.89, 1.0], 0.35, 0.55),
        "inst_crank":   ([0.92, 0.87, 0.80, 1.0], 0.65, 0.0),
        "inst_slave":   ([0.89, 0.83, 0.77, 1.0], 0.65, 0.0),
        "inst_spacer":  ([0.76, 0.82, 0.84, 1.0], 0.65, 0.0),
        "inst_idler":   ([0.78, 0.86, 0.94, 1.0], 0.65, 0.0),
        "inst_jaw":     ([0.92, 0.85, 0.78, 1.0], 0.65, 0.0),
        "inst_pad":     ([0.62, 0.72, 0.74, 1.0], 0.70, 0.0),
        "inst_cam":     ([0.72, 0.84, 0.82, 1.0], 0.65, 0.0),
        # NEW parts (vivid LEGO instruction colors!)
        "new_base":     ([0.14, 0.50, 0.90, 1.0], 0.55, 0.0),
        "new_servo":    ([0.22, 0.25, 0.30, 1.0], 0.48, 0.08),
        "new_horn":     ([0.88, 0.91, 0.95, 1.0], 0.30, 0.65),
        "new_orange":   ([0.98, 0.50, 0.10, 1.0], 0.52, 0.0),
        "new_red":      ([0.92, 0.26, 0.16, 1.0], 0.52, 0.0),
        "new_blue":     ([0.10, 0.56, 0.96, 1.0], 0.52, 0.0),
        "new_teal":     ([0.06, 0.72, 0.56, 1.0], 0.52, 0.0),
        "new_yellow":   ([0.98, 0.80, 0.12, 1.0], 0.50, 0.0),
        # Hardware & LEGO crimson 3D arrows
        "steel_bolt":   ([0.26, 0.29, 0.35, 1.0], 0.35, 0.65),
        "bolt_silver":  ([0.72, 0.76, 0.81, 1.0], 0.30, 0.72),
        "hex_steel":    ([0.76, 0.80, 0.85, 1.0], 0.30, 0.65),
        "nyloc_ring":   ([0.08, 0.44, 0.96, 1.0], 0.45, 0.0),
        "lego_arrow":   ([0.90, 0.14, 0.20, 1.0], 0.55, 0.0),
        "ghost_wrist":  ([0.66, 0.71, 0.78, 1.0], 0.35, 0.55),
        # Rubik's cube
        "cube_black":   ([0.12, 0.13, 0.15, 1.0], 0.55, 0.0),
        "st_yellow":    ([0.99, 0.85, 0.10, 1.0], 0.45, 0.0),
        "st_white":     ([0.97, 0.97, 0.97, 1.0], 0.45, 0.0),
        "st_red":       ([0.88, 0.14, 0.14, 1.0], 0.45, 0.0),
        "st_orange":    ([0.98, 0.48, 0.08, 1.0], 0.45, 0.0),
        "st_blue":      ([0.10, 0.38, 0.88, 1.0], 0.45, 0.0),
        "st_green":     ([0.10, 0.68, 0.26, 1.0], 0.45, 0.0),
    }
    for name, (rgba, rough, met) in mats.items():
        m = spec.add_material()
        m.name = name
        m.rgba = rgba
        m.roughness = rough
        m.metallic = met

    _add_procedural_meshes(spec)

    meshes = [
        ("m_base", "base.stl"),
        ("m_sts_body", "sts3215_body.stl"),
        ("m_sts_horns", "sts3215_horns.stl"),
        ("m_mf", "master_crank_front.stl"),
        ("m_mr", "master_crank_rear.stl"),
        ("m_sf", "slave_crank_front.stl"),
        ("m_sr", "slave_crank_rear.stl"),
        ("m_sp", "slave_spacer.stl"),
        ("m_idl", "idler_link.stl"),
        ("m_jl", "jaw_left.stl"),
        ("m_jr", "jaw_right.stl"),
    ]
    for mname, fname in meshes:
        mesh = spec.add_mesh()
        mesh.name = mname
        mesh.file = str((MESH_DIR / fname).resolve())

    cam_mesh = spec.add_mesh()
    cam_mesh.name = "m_so101_cam"
    cam_mesh.file = str((SO101_ASSETS / "wrist_roll_follower_so101_camera_mount.stl").resolve())
    return spec


def _add_part(
    spec: mujoco.MjSpec,
    name: str,
    mname: str,
    mat: str,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = mname
    g.material = mat
    g.pos = list(offset)


def _add_3d_arrow(
    spec: mujoco.MjSpec,
    name: str,
    p_start: list[float],
    p_end: list[float],
    small: bool = False,
) -> None:
    """Draw a bold crimson LEGO 3D arrow (cylindrical shaft + conical arrowhead) from p_start -> p_end."""
    a = np.asarray(p_start, dtype=float)
    b = np.asarray(p_end, dtype=float)
    d = b - a
    dist = float(np.linalg.norm(d))
    if dist < 0.0025:
        return
    u = d / dist
    q = _quat_from_z_to(u)
    cone_h = 0.0044 if small else 0.0062
    shaft_r = 0.00075 if small else 0.00105
    cone_mesh = "m_arrow_cone_sm" if small else "m_arrow_cone"

    shaft_len = max(0.001, dist - cone_h)
    mid_s = a + u * (shaft_len * 0.5)
    gs = spec.worldbody.add_geom()
    gs.name = f"{name}_shaft"
    gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    gs.pos = mid_s.tolist()
    gs.quat = q
    gs.size = [shaft_r, shaft_len * 0.5, 0.0]
    gs.material = "lego_arrow"

    cone_base = b - u * cone_h
    gc = spec.worldbody.add_geom()
    gc.name = f"{name}_tip"
    gc.type = mujoco.mjtGeom.mjGEOM_MESH
    gc.meshname = cone_mesh
    gc.pos = cone_base.tolist()
    gc.quat = q
    gc.material = "lego_arrow"


def _add_bolt_y(
    spec: mujoco.MjSpec,
    tag: str,
    x: float,
    z: float,
    length: float,
    head_y: float,
    direction: float = -1.0,
    arrow_to_y: float | None = None,
    radius: float = 0.0015,
    small_arrow: bool = True,
) -> None:
    """Realistic socket-head bolt along Y with optional bold LEGO 3D insertion arrow."""
    qy = [0.7071068, 0.7071068, 0.0, 0.0]
    head_len = 0.0030 if radius >= 0.0014 else 0.0020
    head_r = 0.00275 if radius >= 0.0014 else 0.0019

    gh = spec.worldbody.add_geom()
    gh.name = f"{tag}_head"
    gh.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    gh.pos = [x, head_y - direction * (head_len * 0.5), z]
    gh.quat = qy
    gh.size = [head_r, head_len * 0.5, 0.0]
    gh.material = "steel_bolt"

    gs = spec.worldbody.add_geom()
    gs.name = f"{tag}_shank"
    gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    gs.pos = [x, head_y + direction * (length * 0.5), z]
    gs.quat = qy
    gs.size = [radius, length * 0.5, 0.0]
    gs.material = "bolt_silver"

    if arrow_to_y is not None:
        tip_y = head_y + direction * (length + 0.0015)
        if abs(arrow_to_y - tip_y) > 0.003:
            _add_3d_arrow(spec, f"{tag}_arr", [x, tip_y, z], [x, arrow_to_y, z], small=small_arrow)


def _add_bolt_z(
    spec: mujoco.MjSpec,
    tag: str,
    x: float,
    y: float,
    head_z: float,
    length: float = 0.006,
    arrow_to_z: float | None = None,
) -> None:
    gh = spec.worldbody.add_geom()
    gh.name = f"{tag}_head"
    gh.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    gh.pos = [x, y, head_z + 0.0015]
    gh.size = [0.00275, 0.0015, 0.0]
    gh.material = "steel_bolt"

    gs = spec.worldbody.add_geom()
    gs.name = f"{tag}_shank"
    gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    gs.pos = [x, y, head_z - length * 0.5]
    gs.size = [0.0015, length * 0.5, 0.0]
    gs.material = "bolt_silver"

    if arrow_to_z is not None:
        tip_z = head_z - length - 0.0015
        if abs(tip_z - arrow_to_z) > 0.003:
            _add_3d_arrow(spec, f"{tag}_arr", [x, y, tip_z], [x, y, arrow_to_z], small=True)


def _add_hex_nut(
    spec: mujoco.MjSpec,
    tag: str,
    x: float,
    y: float,
    z: float,
    is_nyloc: bool = True,
    drop_dz: float = 0.0,
    slide_dx: float = 0.0,
    inward_sign: float | None = None,
    arrow_pad: float = 0.0035,
) -> None:
    """Real 6-sided hexagonal M3 nut aligned along Y (optional blue DIN 985 nylon collar facing INWARD!)."""
    qy = [0.7071068, 0.7071068, 0.0, 0.0]  # local Z -> -Y
    inward = (-1.0 if y > 0 else +1.0) if inward_sign is None else inward_sign
    nx, nz = x + slide_dx, z + drop_dz

    gn = spec.worldbody.add_geom()
    gn.name = f"{tag}_hex"
    gn.type = mujoco.mjtGeom.mjGEOM_MESH
    gn.meshname = "m_nyloc_hex" if is_nyloc else "m_hex_m3"
    gn.pos = [nx, y, nz]
    gn.quat = qy
    gn.material = "hex_steel"

    if is_nyloc:
        # Vivid cobalt-blue nylon locking collar clearly visible on the INWARD face!
        gr = spec.worldbody.add_geom()
        gr.name = f"{tag}_nyl"
        gr.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        gr.pos = [nx, y + inward * 0.00165, nz]
        gr.quat = qy
        gr.size = [0.00255, 0.00075, 0.0]
        gr.material = "nyloc_ring"

    if abs(drop_dz) > 0.004:
        sign_z = 1.0 if drop_dz > 0 else -1.0
        _add_3d_arrow(spec, f"{tag}_az", [x, y, nz - sign_z * arrow_pad], [x, y, z + sign_z * 0.0025], small=True)
    if abs(slide_dx) > 0.004:
        sign_x = 1.0 if slide_dx > 0 else -1.0
        _add_3d_arrow(spec, f"{tag}_ax", [nx - sign_x * arrow_pad, y, z], [x + sign_x * 0.003, y, z], small=True)


def _add_short_bolt_pair(
    spec: mujoco.MjSpec,
    tag: str,
    x: float,
    z: float,
    explode_y: float = 0.0,
    length: float = 0.016,
    show_arrow: bool = False,
) -> None:
    head_y = 0.0246 + explode_y
    _add_bolt_y(
        spec, f"{tag}_f", x, z, length=length, head_y=+head_y, direction=-1.0,
        arrow_to_y=(+0.0245 if show_arrow else None),
    )
    _add_bolt_y(
        spec, f"{tag}_r", x, z, length=length, head_y=-head_y, direction=+1.0,
        arrow_to_y=(-0.0245 if show_arrow else None),
    )


def _add_idlers(spec: mujoco.MjSpec, mat: str, y_explode: float = 0.0) -> None:
    for nm, off in [
        ("idl_lf", (0.0,     +y_explode, 0.0)),
        ("idl_lr", (0.0,     -0.0444 - y_explode, 0.0)),
        ("idl_rf", (-0.0722, +y_explode, 0.0)),
        ("idl_rr", (-0.0722, -0.0444 - y_explode, 0.0)),
    ]:
        _add_part(spec, nm, "m_idl", mat, off)


def _add_rubiks_cube(spec: mujoco.MjSpec, center: tuple[float, float, float]) -> None:
    cx0, cy0, cz0 = center
    face_mats = [
        (2, +1, "st_yellow"), (2, -1, "st_white"),
        (0, +1, "st_red"),    (0, -1, "st_orange"),
        (1, +1, "st_blue"),   (1, -1, "st_green"),
    ]
    idx = 0
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if (ix, iy, iz) == (0, 0, 0):
                    continue
                px, py, pz = cx0 + ix * 0.019, cy0 + iy * 0.019, cz0 + iz * 0.019
                gc = spec.worldbody.add_geom()
                gc.name = f"rc_c_{idx}"
                gc.type = mujoco.mjtGeom.mjGEOM_BOX
                gc.pos = [px, py, pz]
                gc.size = [0.0091, 0.0091, 0.0091]
                gc.material = "cube_black"
                for ax, sg, mname in face_mats:
                    if (ix, iy, iz)[ax] == sg:
                        st = spec.worldbody.add_geom()
                        st.name = f"rc_s_{idx}_{ax}_{sg}"
                        st.type = mujoco.mjtGeom.mjGEOM_BOX
                        sp = [px, py, pz]; sp[ax] += sg * 0.00925
                        ss = [0.0077, 0.0077, 0.0077]; ss[ax] = 0.00035
                        st.pos = sp; st.size = ss; st.material = mname
                idx += 1


def _add_completed_claw_installed(spec: mujoco.MjSpec, with_pads: bool = True, with_cam: bool = False) -> None:
    _add_part(spec, "base", "m_base", "inst_base")
    _add_part(spec, "sts_body", "m_sts_body", "inst_servo")
    _add_part(spec, "sts_horns", "m_sts_horns", "inst_horn")
    _add_part(spec, "mf", "m_mf", "inst_crank")
    _add_part(spec, "mr", "m_mr", "inst_crank")
    _add_part(spec, "sf", "m_sf", "inst_slave")
    _add_part(spec, "sr", "m_sr", "inst_slave")
    _add_part(spec, "sp", "m_sp", "inst_spacer")
    _add_idlers(spec, "inst_idler", y_explode=0.0)
    _add_part(spec, "jl", "m_jl", "inst_jaw")
    _add_part(spec, "jr", "m_jr", "inst_jaw")
    for tag, bx, bz in [
        ("b1", -0.0181, 0.073), ("b2", -0.0181, 0.058),
        ("b3", +0.0361, 0.058), ("b4", -0.0361, 0.058),
        ("b5", +0.0361, 0.088), ("b6", +0.0181, 0.088),
        ("b7", -0.0181, 0.088), ("b8", -0.0361, 0.088),
    ]:
        _add_short_bolt_pair(spec, tag, bx, bz, explode_y=0.0)
    if with_pads:
        for side, pname in [(+1, "pad_l"), (-1, "pad_r")]:
            gp = spec.worldbody.add_geom()
            gp.name = pname
            gp.type = mujoco.mjtGeom.mjGEOM_BOX
            gp.pos = [side * 0.0285, 0.0, 0.111]
            gp.size = [0.0010, 0.0120, 0.00675]
            gp.material = "inst_pad"
    if with_cam:
        _add_part(spec, "so101_cam", "m_so101_cam", "inst_cam")


# =============================================================================
# 1. Render All 18 Isolated LEGO/IKEA Part & Hardware Thumbnails (RGBA!)
# =============================================================================
def render_part_thumbnails() -> None:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    sz = 340

    def _thumb(name: str, builder_fn, cam_pos: list[float], cam_tgt: list[float], fovy: float = 34.0) -> None:
        sp = _base_lego_spec()
        builder_fn(sp)
        _render_lego_ink(
            sp, cam_pos, cam_tgt, PARTS_DIR / f"{name}.png",
            width=sz, height=sz, fovy=fovy, transparent=True,
            crease_deg=30.0, depth_jump_m=0.0016, autocrop_rgba=True,
        )

    # Printed parts
    _thumb("part_base", lambda s: _add_part(s, "p", "m_base", "new_base"),
           [0.105, 0.125, 0.105], [0.0, 0.0, 0.032])
    _thumb("part_servo", lambda s: (_add_part(s, "b", "m_sts_body", "new_servo"), _add_part(s, "h", "m_sts_horns", "new_horn")),
           [0.085, 0.070, 0.085], [0.018, 0.0, 0.044])
    _thumb("part_master_f", lambda s: _add_part(s, "p", "m_mf", "new_orange"),
           [0.055, -0.055, 0.092], [0.016, 0.021, 0.068])  # shows raised inner boss!
    _thumb("part_master_r", lambda s: _add_part(s, "p", "m_mr", "new_orange"),
           [0.055, -0.085, 0.092], [0.016, -0.022, 0.068])  # shows counterbored outer side!
    _thumb("part_slave_f", lambda s: _add_part(s, "p", "m_sf", "new_red"),
           [-0.055, -0.055, 0.092], [-0.016, 0.021, 0.068])  # shows inner key pocket!
    _thumb("part_slave_r", lambda s: _add_part(s, "p", "m_sr", "new_red"),
           [-0.055, -0.085, 0.092], [-0.016, -0.022, 0.068])
    _thumb("part_spacer", lambda s: _add_part(s, "p", "m_sp", "new_teal"),
           [0.045, 0.052, 0.115], [-0.018, 0.0, 0.073])
    _thumb("part_idler", lambda s: _add_part(s, "p", "m_idl", "new_blue"),
           [0.072, 0.068, 0.095], [0.036, 0.022, 0.073])
    _thumb("part_jaw", lambda s: _add_part(s, "p", "m_jl", "new_orange"),
           [-0.045, 0.078, 0.135], [0.029, 0.0, 0.100])
    def _build_pad(s: mujoco.MjSpec) -> None:
        gp = s.worldbody.add_geom()
        gp.name = "pad"
        gp.type = mujoco.mjtGeom.mjGEOM_BOX
        gp.pos = [0.0, 0.0, 0.0]
        gp.size = [0.0012, 0.0120, 0.00675]
        gp.material = "new_teal"
    _thumb("part_pad", _build_pad, [0.032, 0.026, 0.022], [0.0, 0.0, 0.0])
    _thumb("part_cam_mount", lambda s: _add_part(s, "p", "m_so101_cam", "new_teal"),
           [-0.072, -0.098, 0.072], [-0.002, -0.045, 0.025])

    # Completed Step 4 Slave Sub-Assembly (for Step 5's LEGO Parts Box!)
    def _build_sub_slave(s: mujoco.MjSpec) -> None:
        _add_part(s, "sf", "m_sf", "new_red")
        _add_part(s, "sr", "m_sr", "new_red")
        _add_part(s, "sp", "m_sp", "new_teal")
        _add_short_bolt_pair(s, "spb", -0.0181, 0.073, explode_y=0.0)
    _thumb("part_sub_slave", _build_sub_slave, [0.072, 0.092, 0.125], [-0.016, 0.0, 0.070])

    # Hardware thumbnails (Bolts + Real 6-Sided Hex Nuts!)
    def _mk_bolt(length: float, radius: float = 0.0015):
        def _fn(s: mujoco.MjSpec) -> None:
            _add_bolt_y(s, "b", 0.0, 0.0, length=length, head_y=+length * 0.5, direction=-1.0, radius=radius)
        return _fn
    _thumb("part_m3x6",  _mk_bolt(0.006, 0.0015),  [0.018, 0.016, 0.014], [0.0, 0.0, 0.0])
    _thumb("part_m3x12", _mk_bolt(0.012, 0.0015),  [0.024, 0.018, 0.016], [0.0, 0.0, 0.0])
    _thumb("part_m3x16", _mk_bolt(0.016, 0.0015),  [0.030, 0.020, 0.018], [0.0, 0.0, 0.0])
    _thumb("part_m2x6",  _mk_bolt(0.006, 0.00105), [0.016, 0.014, 0.012], [0.0, 0.0, 0.0])
    _thumb("part_nyloc",  lambda s: _add_hex_nut(s, "n", 0.0, 0.0, 0.0, is_nyloc=True, inward_sign=+1.0),
           [0.011, 0.011, 0.009], [0.0, 0.0004, 0.0])
    _thumb("part_hexnut", lambda s: _add_hex_nut(s, "n", 0.0, 0.0, 0.0, is_nyloc=False),
           [0.011, 0.011, 0.009], [0.0, 0.0, 0.0])


# =============================================================================
# 2. Render Cover Hero, Steps 1..10, 4 Magnified Zoom Loupes, & Step 11 Bench!
# =============================================================================
def render_manual_steps() -> None:
    W, H = 1240, 820

    # --- COVER HERO: Full Multi-Color Completed Claw (with Official SO-101 Cam!) Holding Cube ---
    sc = _base_lego_spec()
    _add_part(sc, "base", "m_base", "new_base")
    _add_part(sc, "sts_body", "m_sts_body", "new_servo")
    _add_part(sc, "sts_horns", "m_sts_horns", "new_horn")
    _add_part(sc, "mf", "m_mf", "new_orange")
    _add_part(sc, "mr", "m_mr", "new_orange")
    _add_part(sc, "sf", "m_sf", "new_red")
    _add_part(sc, "sr", "m_sr", "new_red")
    _add_part(sc, "sp", "m_sp", "new_teal")
    _add_idlers(sc, "new_blue", y_explode=0.0)
    _add_part(sc, "jl", "m_jl", "new_orange")
    _add_part(sc, "jr", "m_jr", "new_red")
    _add_part(sc, "so101_cam", "m_so101_cam", "new_teal")
    for tag, bx, bz in [
        ("b1", -0.0181, 0.073), ("b2", -0.0181, 0.058),
        ("b3", +0.0361, 0.058), ("b4", -0.0361, 0.058),
        ("b5", +0.0361, 0.088), ("b6", +0.0181, 0.088),
        ("b7", -0.0181, 0.088), ("b8", -0.0361, 0.088),
    ]:
        _add_short_bolt_pair(sc, tag, bx, bz, explode_y=0.0)
    for side, pname in [(+1, "pad_l"), (-1, "pad_r")]:
        gp = sc.worldbody.add_geom()
        gp.name = pname; gp.type = mujoco.mjtGeom.mjGEOM_BOX
        gp.pos = [side * 0.0285, 0.0, 0.111]; gp.size = [0.0010, 0.0120, 0.00675]; gp.material = "new_teal"
    _add_rubiks_cube(sc, (0.0, 0.0, 0.1305))
    _render_lego_ink(sc, [0.118, 0.255, 0.175], [0.0, -0.008, 0.084], OUT_DIR / "raw_cover_hero.png", width=1100, height=840, fovy=36.0)

    # --- STEP 1: Bolt Base Cradle onto SO-101 Wrist Horn (4x M3x6 BEFORE Servo!) ---
    s1 = _base_lego_spec()
    wh = s1.worldbody.add_geom()
    wh.name = "wrist_horn_ref"
    wh.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    wh.pos = [0.0, 0.0, -0.003]
    wh.size = [0.0110, 0.0025, 0.0]
    wh.material = "ghost_wrist"
    _add_part(s1, "base", "m_base", "new_base", (0.0, 0.0, 0.010))
    for i, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        r = 0.0070
        bx, by = r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))
        _add_bolt_z(s1, f"wb_{i}", bx, by, head_z=0.072, length=0.006, arrow_to_z=0.038)
    _add_3d_arrow(s1, "base_dn", [0.0, 0.0, 0.012], [0.0, 0.0, 0.0005], small=True)
    _render_lego_ink(s1, [0.106, 0.146, 0.132], [0.0, 0.0, 0.038], OUT_DIR / "raw_step_01.png", width=W, height=H, fovy=36.0)

    # Loupe 1: Bird's-eye look straight down into Ø22.6 mm bolt-access well!
    l1 = _base_lego_spec()
    _add_part(l1, "base", "m_base", "new_base")
    for i, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        r = 0.0070
        bx, by = r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))
        _add_bolt_z(l1, f"wb_{i}", bx, by, head_z=0.006, length=0.006)
    _render_lego_ink(l1, [0.004, 0.018, 0.132], [0.0, 0.0, 0.012], OUT_DIR / "loupe_01_well.png", width=420, height=420, fovy=28.0)

    # --- STEP 2: Drop STS3215 Servo & Rear 4x M2x6 Screws (REAR -Y VIEW!) ---
    s2 = _base_lego_spec()
    _add_part(s2, "base", "m_base", "inst_base")
    dz_s = 0.028
    _add_part(s2, "sts_body", "m_sts_body", "new_servo", (0.0, 0.0, dz_s))
    _add_part(s2, "sts_horns", "m_sts_horns", "new_horn", (0.0, 0.0, dz_s))
    _add_3d_arrow(s2, "servo_drop", [0.0181, -0.008, 0.028 + dz_s - 0.004], [0.0181, -0.008, 0.026], small=False)
    for i, (sx, sz) in enumerate([
        (0.00785, 0.02525), (0.02835, 0.02525),
        (0.00785, 0.04970), (0.02835, 0.04970),
    ]):
        _add_bolt_y(s2, f"m2_{i}", sx, sz, length=0.006, head_y=-0.040, direction=+1.0,
                    arrow_to_y=-0.021, radius=0.00105, small_arrow=True)
    _render_lego_ink(s2, [0.118, -0.155, 0.116], [0.008, -0.002, 0.050], OUT_DIR / "raw_step_02.png", width=W, height=H, fovy=36.0)

    # --- STEP 3: Bolt Front & Rear Master Geared Cranks (8x M3x6 SHCS) ---
    s3 = _base_lego_spec()
    _add_part(s3, "base", "m_base", "inst_base")
    _add_part(s3, "sts_body", "m_sts_body", "inst_servo")
    _add_part(s3, "sts_horns", "m_sts_horns", "inst_horn")
    dy_m = 0.016
    _add_part(s3, "mf", "m_mf", "new_orange", (0.0, +dy_m, 0.0))
    _add_part(s3, "mr", "m_mr", "new_orange", (0.0, -dy_m, 0.0))
    _add_3d_arrow(s3, "mf_in", [0.0181, +0.036, 0.088], [0.0181, +0.024, 0.088], small=True)
    _add_3d_arrow(s3, "mr_in", [0.0181, -0.036, 0.088], [0.0181, -0.024, 0.088], small=True)
    for i, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        hx = 0.0181 + 0.0070 * math.cos(math.radians(deg))
        hz = 0.0580 + 0.0070 * math.sin(math.radians(deg))
        _add_bolt_y(s3, f"mhf_{i}", hx, hz, length=0.006, head_y=+0.058, direction=-1.0, arrow_to_y=+0.041)
        _add_bolt_y(s3, f"mhr_{i}", hx, hz, length=0.006, head_y=-0.058, direction=+1.0, arrow_to_y=-0.041)
    _render_lego_ink(s3, [0.125, 0.165, 0.120], [0.006, 0.0, 0.056], OUT_DIR / "raw_step_03.png", width=W, height=H, fovy=36.0)

    # --- STEP 4: SUB-ASSEMBLY — Keyed Slave Crank Pair (2x M3x16 + 2x Nylocs SNUG!) ---
    s4 = _base_lego_spec()
    dx4, dz4 = +0.0181, -0.012
    dy_s = 0.014
    _add_part(s4, "sf", "m_sf", "new_red", (dx4, +dy_s, dz4))
    _add_part(s4, "sr", "m_sr", "new_red", (dx4, -dy_s, dz4))
    _add_part(s4, "sp", "m_sp", "new_teal", (dx4, 0.0, dz4))
    for sy, tag in [(+1.0, "sp_nf"), (-1.0, "sp_nr")]:
        _add_hex_nut(s4, tag, 0.0, sy * 0.01445, 0.073 + dz4, is_nyloc=True, drop_dz=0.018)
    _add_short_bolt_pair(s4, "sp_b", 0.0, 0.073 + dz4, explode_y=0.036, length=0.016, show_arrow=True)
    _render_lego_ink(s4, [0.095, 0.125, 0.108], [0.0, 0.0, 0.060], OUT_DIR / "raw_step_04.png", width=W, height=H, fovy=35.0, bg_rgb=(254, 251, 232))

    # Loupe 4: Close-up of 6-sided DIN 985 Nyloc Orientation (BLUE NYLON RING FACES INWARD!)
    l4 = _base_lego_spec()
    _add_part(l4, "sp", "m_sp", "new_teal", (dx4, 0.0, dz4))
    _add_hex_nut(l4, "zoom_nf", 0.0, +0.01445, 0.073 + dz4, is_nyloc=True, drop_dz=0.011, arrow_pad=0.0038)
    _add_bolt_y(l4, "zoom_bf", 0.0, 0.073 + dz4, length=0.016, head_y=+0.039, direction=-1.0, arrow_to_y=+0.021)
    _render_lego_ink(l4, [0.040, 0.024, 0.092], [0.0, 0.014, 0.065], OUT_DIR / "loupe_04_nyloc.png", width=420, height=420, fovy=32.0, bg_rgb=(254, 251, 232))

    # --- STEP 5: Mesh Slave Sub-Assembly onto Center Tower (2x M3x16 + 2x Nylocs, ↺ 1/4 TURN) ---
    s5 = _base_lego_spec()
    _add_part(s5, "base", "m_base", "inst_base")
    _add_part(s5, "sts_body", "m_sts_body", "inst_servo")
    _add_part(s5, "sts_horns", "m_sts_horns", "inst_horn")
    _add_part(s5, "mf", "m_mf", "inst_crank")
    _add_part(s5, "mr", "m_mr", "inst_crank")
    dz5 = 0.026
    _add_part(s5, "sf", "m_sf", "new_red", (0.0, 0.0, dz5))
    _add_part(s5, "sr", "m_sr", "new_red", (0.0, 0.0, dz5))
    _add_part(s5, "sp", "m_sp", "new_teal", (0.0, 0.0, dz5))
    _add_short_bolt_pair(s5, "sp_done", -0.0181, 0.073 + dz5, explode_y=0.0)
    for sy, tag in [(+1.0, "sl_nf"), (-1.0, "sl_nr")]:
        _add_hex_nut(s5, tag, -0.0181, sy * 0.01445, 0.058, is_nyloc=True, drop_dz=0.016)
    _add_short_bolt_pair(s5, "sl_piv", -0.0181, 0.058, explode_y=0.028, length=0.016, show_arrow=True)
    _render_lego_ink(s5, [-0.118, 0.205, 0.132], [-0.005, 0.0, 0.070], OUT_DIR / "raw_step_05.png", width=W, height=H, fovy=36.0)

    # Loupe 5: Dead-Straight Front (+Y) Close-up of Gear Tooth-in-Valley Timing at 12:00!
    l5 = _base_lego_spec()
    _add_part(l5, "base", "m_base", "inst_base")
    _add_part(l5, "sts_body", "m_sts_body", "inst_servo")
    _add_part(l5, "sts_horns", "m_sts_horns", "inst_horn")
    _add_part(l5, "mf", "m_mf", "new_orange")
    _add_part(l5, "sf", "m_sf", "new_red")
    _add_part(l5, "sp", "m_sp", "new_teal")
    _render_lego_ink(l5, [0.0, 0.145, 0.068], [0.0, 0.022, 0.068], OUT_DIR / "loupe_05_gear_mesh.png", width=420, height=420, fovy=28.0)

    # --- STEP 6: Pin All 4 Outer Parallel Idler Links (4x M3x16 + 4x Nylocs, ↺ 1/4 TURN) ---
    s6 = _base_lego_spec()
    _add_part(s6, "base", "m_base", "inst_base")
    _add_part(s6, "sts_body", "m_sts_body", "inst_servo")
    _add_part(s6, "sts_horns", "m_sts_horns", "inst_horn")
    _add_part(s6, "mf", "m_mf", "inst_crank")
    _add_part(s6, "mr", "m_mr", "inst_crank")
    _add_part(s6, "sf", "m_sf", "inst_slave")
    _add_part(s6, "sr", "m_sr", "inst_slave")
    _add_part(s6, "sp", "m_sp", "inst_spacer")
    _add_short_bolt_pair(s6, "sp_done", -0.0181, 0.073, explode_y=0.0)
    _add_short_bolt_pair(s6, "sl_done", -0.0181, 0.058, explode_y=0.0)
    _add_idlers(s6, "new_blue", y_explode=0.015)
    for tag, ix in [("idl_l", +0.0361), ("idl_r", -0.0361)]:
        for sy, stag in [(+1.0, "f"), (-1.0, "r")]:
            _add_hex_nut(s6, f"{tag}_n{stag}", ix, sy * 0.01445, 0.058, is_nyloc=True, drop_dz=0.017)
        _add_short_bolt_pair(s6, tag, ix, 0.058, explode_y=0.038, length=0.016, show_arrow=True)
    _render_lego_ink(s6, [0.092, 0.228, 0.136], [0.0, 0.0, 0.062], OUT_DIR / "raw_step_06.png", width=W, height=H, fovy=36.0)

    # --- STEP 7: Load Jaw Nylocs & Drop In Left & Right Parallel Jaws (8x M3x16 + 8x Nylocs) ---
    s7 = _base_lego_spec()
    _add_part(s7, "base", "m_base", "inst_base")
    _add_part(s7, "sts_body", "m_sts_body", "inst_servo")
    _add_part(s7, "sts_horns", "m_sts_horns", "inst_horn")
    _add_part(s7, "mf", "m_mf", "inst_crank")
    _add_part(s7, "mr", "m_mr", "inst_crank")
    _add_part(s7, "sf", "m_sf", "inst_slave")
    _add_part(s7, "sr", "m_sr", "inst_slave")
    _add_part(s7, "sp", "m_sp", "inst_spacer")
    _add_idlers(s7, "inst_idler", y_explode=0.0)
    for tag, bx, bz in [("b1", -0.0181, 0.073), ("b2", -0.0181, 0.058), ("b3", +0.0361, 0.058), ("b4", -0.0361, 0.058)]:
        _add_short_bolt_pair(s7, tag, bx, bz, explode_y=0.0)
    dz_j = 0.022
    _add_part(s7, "jl", "m_jl", "new_orange", (0.0, 0.0, dz_j))
    _add_part(s7, "jr", "m_jr", "new_red", (0.0, 0.0, dz_j))
    for side, stag in [(+1.0, "l"), (-1.0, "r")]:
        for sy, ytag in [(+1.0, "f"), (-1.0, "r")]:
            _add_hex_nut(s7, f"jn_in_{stag}_{ytag}", side * 0.0181, sy * 0.01445, 0.088 + dz_j, is_nyloc=True, drop_dz=0.014)
            _add_hex_nut(s7, f"jn_out_{stag}_{ytag}", side * 0.0361, sy * 0.01445, 0.088 + dz_j, is_nyloc=True, slide_dx=side * 0.017)
    for i, jx in enumerate((+0.0361, +0.0181, -0.0181, -0.0361)):
        _add_3d_arrow(s7, f"jg_{i}", [jx, 0.0, 0.085 + dz_j], [jx, 0.0, 0.089], small=True)
        _add_short_bolt_pair(s7, f"jb_{i}", jx, 0.088, explode_y=0.028, length=0.016, show_arrow=True)
    _render_lego_ink(s7, [0.082, 0.252, 0.160], [0.0, 0.0, 0.080], OUT_DIR / "raw_step_07.png", width=W, height=H, fovy=36.0)

    # Loupe 7: Single Jaw Close-Up Showing INNER Top-Drop Slots (↓) vs OUTER Side-Slide Slots (→)!
    l7 = _base_lego_spec()
    _add_part(l7, "jl", "m_jl", "new_orange")
    for sy, ytag in [(+1.0, "f"), (-1.0, "r")]:
        _add_hex_nut(l7, f"zi_{ytag}", +0.0181, sy * 0.01445, 0.088, is_nyloc=True, drop_dz=0.015)
        _add_hex_nut(l7, f"zo_{ytag}", +0.0361, sy * 0.01445, 0.088, is_nyloc=True, slide_dx=+0.016)
    _render_lego_ink(l7, [0.095, 0.072, 0.132], [0.032, 0.0, 0.096], OUT_DIR / "loupe_07_jaw_slots.png", width=420, height=420, fovy=34.0)

    # --- STEP 8: Press In 2x High-Friction Grip Pads (24 x 13.5 x 2.0 mm) ---
    s8 = _base_lego_spec()
    _add_completed_claw_installed(s8, with_pads=False, with_cam=False)
    for side, pname in [(+1, "pad_l"), (-1, "pad_r")]:
        gp = s8.worldbody.add_geom()
        gp.name = pname; gp.type = mujoco.mjtGeom.mjGEOM_BOX
        gp.pos = [side * 0.012, 0.0, 0.111]; gp.size = [0.0010, 0.0120, 0.00675]; gp.material = "new_teal"
        _add_3d_arrow(s8, f"{pname}_a1", [side * 0.0135, 0.0, 0.111], [side * 0.0285, 0.0, 0.111], small=True)
    _render_lego_ink(s8, [0.078, 0.208, 0.186], [0.0, 0.0, 0.084], OUT_DIR / "raw_step_08.png", width=W, height=H, fovy=36.0)

    # --- STEP 9: Bolt On Official SO-ARM101 Wrist Camera Mount (REAR -Y VIEW, 2x M3x12 + 2x M3 Hex!) ---
    s9 = _base_lego_spec()
    _add_completed_claw_installed(s9, with_pads=True, with_cam=False)
    _add_part(s9, "so101_cam", "m_so101_cam", "new_teal", (0.0, -0.022, 0.0))
    for cx, tag in [(-0.004492, "cm_n1"), (+0.003084, "cm_n2")]:
        _add_hex_nut(s9, tag, cx, -0.0208, 0.0243, is_nyloc=False, drop_dz=0.018)
        _add_bolt_y(s9, f"{tag}_b", cx, 0.0243, length=0.012, head_y=-0.082, direction=+1.0,
                    arrow_to_y=-0.058, small_arrow=True)
    _render_lego_ink(s9, [-0.150, -0.242, 0.122], [-0.006, -0.036, 0.052], OUT_DIR / "raw_step_09.png", width=W, height=H, fovy=36.0)

    # --- STEP 10: Complete Claw + 57 mm Single-Layer Rubik's Cube Fit Check! ---
    s10 = _base_lego_spec()
    _add_part(s10, "base", "m_base", "new_base")
    _add_part(s10, "sts_body", "m_sts_body", "new_servo")
    _add_part(s10, "sts_horns", "m_sts_horns", "new_horn")
    _add_part(s10, "mf", "m_mf", "new_orange")
    _add_part(s10, "mr", "m_mr", "new_orange")
    _add_part(s10, "sf", "m_sf", "new_red")
    _add_part(s10, "sr", "m_sr", "new_red")
    _add_part(s10, "sp", "m_sp", "new_teal")
    _add_idlers(s10, "new_blue", y_explode=0.0)
    _add_part(s10, "jl", "m_jl", "new_orange")
    _add_part(s10, "jr", "m_jr", "new_red")
    _add_part(s10, "so101_cam", "m_so101_cam", "new_teal")
    for tag, bx, bz in [
        ("b1", -0.0181, 0.073), ("b2", -0.0181, 0.058),
        ("b3", +0.0361, 0.058), ("b4", -0.0361, 0.058),
        ("b5", +0.0361, 0.088), ("b6", +0.0181, 0.088),
        ("b7", -0.0181, 0.088), ("b8", -0.0361, 0.088),
    ]:
        _add_short_bolt_pair(s10, tag, bx, bz, explode_y=0.0)
    for side, pname in [(+1, "pad_l"), (-1, "pad_r")]:
        gp = s10.worldbody.add_geom()
        gp.name = pname; gp.type = mujoco.mjtGeom.mjGEOM_BOX
        gp.pos = [side * 0.0285, 0.0, 0.111]; gp.size = [0.0010, 0.0120, 0.00675]; gp.material = "new_teal"
    _add_rubiks_cube(s10, (0.0, 0.0, 0.1305))
    _render_lego_ink(s10, [0.068, 0.275, 0.160], [0.0, -0.005, 0.086], OUT_DIR / "raw_step_10.png", width=W, height=H, fovy=36.0)

    # --- STEP 11: Dual-Arm SO-ARM101 Workbench Alignment (12.0 in / 305 mm Apart, Both Cameras UP!) ---
    from sim.scene_builder import build_workbench_spec
    from sim.controllers import PickPlaceController

    s11 = build_workbench_spec(task_id="rubiks_cube_dual", use_stock_gripper=False)
    # Give clean white manual studio background & bright neutral lighting!
    s11.visual.headlight.diffuse = [0.50, 0.50, 0.50]
    s11.visual.headlight.ambient = [0.52, 0.52, 0.54]
    s11.visual.headlight.specular = [0.06, 0.06, 0.07]
    s11.visual.global_.offwidth = W * 2
    s11.visual.global_.offheight = H * 2
    s11.visual.map.znear = 0.01
    s11.visual.map.zfar = 3.0

    # Clean pure white IKEA drafting-paper backdrop & crisp light bench tabletop
    for tex in s11.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [1.0, 1.0, 1.0]
            tex.rgb2 = [1.0, 1.0, 1.0]
    for g in s11.worldbody.geoms:
        if g.name == "floor":
            g.material = ""
            g.rgba = [0.97, 0.98, 0.99, 1.0]

    c11 = s11.worldbody.add_camera()
    c11.name = "bench_cam"
    c11.pos = [0.88, 0.32, 0.68]
    c11.quat = _lookat_quat([0.88, 0.32, 0.68], [0.21, -0.01, 0.06])
    c11.fovy = 39.0

    m11 = s11.compile()
    d11 = mujoco.MjData(m11)
    ctrl11 = PickPlaceController(m11, task_id="rubiks_cube_dual", use_stock_gripper=False)
    ctrl11.reset_to_ready(d11)
    # Pose both arms cleanly facing forward with cameras on TOP so user sees exact mounting posture!
    ctrl11.arm1.set_ctrl(d11, ctrl11._dual_kin.q1_pre, 0.25)
    ctrl11.arm2.set_ctrl(d11, ctrl11._dual_kin.q2_above_nom, 0.25)
    for idx, adr in enumerate(ctrl11.arm1.qpos_adr):
        d11.qpos[adr] = ctrl11._dual_kin.q1_pre[idx]
    for idx, adr in enumerate(ctrl11.arm2.qpos_adr):
        d11.qpos[adr] = ctrl11._dual_kin.q2_above_nom[idx]
    mujoco.mj_forward(m11, d11)
    if ctrl11.cube_engine is not None:
        ctrl11.cube_engine.sync_visual_cubies(d11)

    ss = 2
    rw, rh = W * ss, H * ss
    ren = mujoco.Renderer(m11, height=rh, width=rw)
    ren.update_scene(d11, camera="bench_cam")
    rgb = ren.render().astype(np.float32)
    ren.enable_depth_rendering()
    ren.update_scene(d11, camera="bench_cam")
    depth = ren.render().astype(np.float32)
    ren.disable_depth_rendering()
    ren.enable_segmentation_rendering()
    ren.update_scene(d11, camera="bench_cam")
    seg = ren.render()
    ren.disable_segmentation_rendering()
    ren.close()

    gid = seg[:, :, 0]
    # Keep workbench tabletop light & clean, apply crisp ink edges to robots + cube!
    shaded = np.clip(rgb * 1.06 + 10.0, 0.0, 255.0)
    shaded[gid < 0] = 255.0
    diff_h = gid[:, :-1] != gid[:, 1:]
    diff_v = gid[:-1, :] != gid[1:, :]
    se = np.zeros((rh, rw), dtype=bool)
    se[:, :-1] |= diff_h; se[:, 1:] |= diff_h
    se[:-1, :] |= diff_v; se[1:, :] |= diff_v
    shaded[se] = shaded[se] * 0.20 + np.array([26.0, 30.0, 38.0]) * 0.80
    rgb_lo = shaded.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))
    write_png(OUT_DIR / "raw_step_11_bench.png", np.clip(rgb_lo, 0, 255).astype(np.uint8))
    print("Rendered raw_step_11_bench.png")


if __name__ == "__main__":
    render_part_thumbnails()
    render_manual_steps()
    print("All LEGO/IKEA ink-outlined 3D assets rendered successfully!")
