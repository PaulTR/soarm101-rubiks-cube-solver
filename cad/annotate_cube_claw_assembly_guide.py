"""Stage 2 (cadgen/Pillow python): Compose an authentic 14-page LEGO/IKEA PDF manual for Rubiks Cube Claw.

Reads the 2x-supersampled ink-outlined 3D illustrations, 18 part thumbnails, and 4 magnified
zoom loupes rendered by `render_cube_claw_assembly_guide.py` and outputs:
  - 14 high-resolution LEGO/IKEA manual pages (Cover, Parts Inventory, Steps 1..10,
    Step 11 Dual-Arm Bench Setup, and Page 14 Exact 1:1 Millimeter Screw & Nut Gauge)
  - Standalone US Letter Landscape PDF at `docs/Rubiks_Cube_Claw_Assembly_Manual.pdf`
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
PDF_PATH = DOCS_DIR / "Rubiks_Cube_Claw_Assembly_Manual.pdf"

OUT_DIR = DOCS_DIR / "_build_manual"
PARTS_DIR = OUT_DIR / "parts"

_FONT_CANDIDATES = {
    "black": [
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "reg": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
}

PW, PH = 1600, 1060
# Exact US Letter Landscape at 150.0 DPI (11.0 x 8.5 in -> 1650 x 1275 px; 1 mm = 5.9055118 px!)
LETTER_DPI = 150.0
LETTER_W, LETTER_H = 1650, 1275
PX_PER_MM = LETTER_DPI / 25.4

# Palette (Authentic LEGO + IKEA technical booklet)
INK = (24, 29, 36)
MUTED = (90, 100, 114)
PAPER = (255, 255, 255)
CREAM = (254, 251, 232)
BOX_BG = (239, 246, 255)
BOX_BORDER = (30, 58, 95)
IKEA_BLUE = (0, 88, 163)
IKEA_YELLOW = (255, 219, 0)
LEGO_RED = (218, 32, 42)
LEGO_ORANGE = (238, 110, 18)
LEGO_TEAL = (13, 148, 136)
LEGO_GREEN = (22, 148, 76)
BORDER_LIGHT = (214, 222, 232)


def _font(size: int, style: str = "bold") -> ImageFont.FreeTypeFont:
    for cand in _FONT_CANDIDATES.get(style, _FONT_CANDIDATES["bold"]):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _fit_paste(
    canvas: Image.Image,
    img_path: Path,
    box: tuple[int, int, int, int],
    bg_transparent: bool = False,
) -> None:
    """Resize preserving aspect ratio and center inside `box = (x0, y0, x1, y1)`."""
    im = Image.open(img_path).convert("RGBA" if bg_transparent else "RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    scale = min(bw / im.width, bh / im.height)
    nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = box[0] + (bw - nw) // 2
    oy = box[1] + (bh - nh) // 2
    if bg_transparent:
        canvas.paste(im, (ox, oy), im)
    else:
        canvas.paste(im, (ox, oy))


def _text_center(draw: ImageDraw.ImageDraw, cx: int, cy: int, text: str, font, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - tw // 2 - bb[0], cy - th // 2 - bb[1]), text, font=font, fill=fill)


def _draw_page_chrome(
    canvas: Image.Image,
    page_idx: int,
    total_pages: int,
    bg_color: tuple[int, int, int] = PAPER,
    is_subassembly: bool = False,
) -> ImageDraw.ImageDraw:
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, PW, PH], fill=bg_color)

    # Outer IKEA/LEGO manual frame
    m = 22
    if is_subassembly:
        draw.rounded_rectangle([m, m, PW - m, PH - m], radius=18, fill=CREAM, outline=(180, 130, 18), width=4)
        draw.rounded_rectangle([m + 8, m + 8, PW - m - 8, PH - m - 8], radius=13, outline=(228, 186, 62), width=2)
    else:
        draw.rounded_rectangle([m, m, PW - m, PH - m], radius=14, fill=bg_color, outline=INK, width=3)

    # Bottom footer progress dots + page number
    fy = PH - 42
    dot_r = 5
    gap = 20
    start_x = PW // 2 - ((total_pages - 1) * gap) // 2
    for i in range(total_pages):
        cx = start_x + i * gap
        if i == page_idx:
            draw.ellipse([cx - dot_r - 2, fy - dot_r - 2, cx + dot_r + 2, fy + dot_r + 2], fill=IKEA_BLUE, outline=INK, width=2)
        elif i < page_idx:
            draw.ellipse([cx - dot_r, fy - dot_r, cx + dot_r, fy + dot_r], fill=(140, 178, 214))
        else:
            draw.ellipse([cx - dot_r, fy - dot_r, cx + dot_r, fy + dot_r], fill=(224, 230, 238), outline=(170, 180, 192), width=1)

    draw.text((44, PH - 52), "RUBIKS CUBE CLAW  •  DUAL-ARM SO-ARM101 RUBIK'S CUBE SOLVER", font=_font(15, "bold"), fill=MUTED)
    pnum = f"{page_idx + 1} / {total_pages}"
    bb = draw.textbbox((0, 0), pnum, font=_font(18, "black"))
    draw.text((PW - 44 - (bb[2] - bb[0]), PH - 54), pnum, font=_font(18, "black"), fill=INK)
    return draw


# =============================================================================
# Crisp Vector-Drawn IKEA / LEGO Icons
# =============================================================================
def _draw_torque_badge(draw: ImageDraw.ImageDraw, x_right: int, y_top: int, mode: str) -> int:
    """Draw unmistakable IKEA torque stamp in top-right corner. Returns left X edge."""
    if mode == "snug":
        w, h = 250, 74
        x0 = x_right - w
        draw.rounded_rectangle([x0, y_top, x_right, y_top + h], radius=14, fill=(236, 253, 245), outline=LEGO_GREEN, width=3)
        # Checkmark circle icon
        cx, cy = x0 + 36, y_top + h // 2
        draw.ellipse([cx - 21, cy - 21, cx + 21, cy + 21], fill=LEGO_GREEN, outline=INK, width=2)
        draw.line([(cx - 10, cy + 1), (cx - 2, cy + 9), (cx + 11, cy - 8)], fill=(255, 255, 255), width=4)
        draw.text((x0 + 68, y_top + 12), "TIGHTEN SNUG", font=_font(20, "black"), fill=(15, 92, 48))
        draw.text((x0 + 68, y_top + 40), "Firm — do not strip", font=_font(15, "bold"), fill=MUTED)
        return x0

    if mode == "backoff":
        w, h = 382, 82
        x0 = x_right - w
        draw.rounded_rectangle([x0, y_top, x_right, y_top + h], radius=14, fill=(255, 247, 237), outline=LEGO_ORANGE, width=3)
        # Circular 90-deg CCW back-off arrow icon!
        cx, cy, r = x0 + 40, y_top + h // 2, 22
        draw.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3], fill=(255, 255, 255), outline=INK, width=2)
        draw.arc([cx - 15, cy - 15, cx + 15, cy + 15], start=210, end=70, fill=LEGO_RED, width=4)
        # Arrowhead pointing CCW at ~210 deg
        ax, ay = cx - 13, cy - 8
        draw.polygon([(ax - 7, ay + 1), (ax + 5, ay - 6), (ax + 3, ay + 8)], fill=LEGO_RED)
        draw.text((cx - 12, cy - 8), "1/4", font=_font(11, "black"), fill=INK)
        draw.text((x0 + 76, y_top + 10), "SNUG -> BACK OFF 1/4 TURN", font=_font(16, "black"), fill=(180, 56, 10))
        draw.text((x0 + 76, y_top + 37), "Moving pivot: must swing freely!", font=_font(15, "bold"), fill=INK)
        draw.text((x0 + 76, y_top + 58), "(Nyloc ring prevents backing out)", font=_font(13, "reg"), fill=MUTED)
        return x0

    if mode == "press":
        w, h = 250, 74
        x0 = x_right - w
        draw.rounded_rectangle([x0, y_top, x_right, y_top + h], radius=14, fill=(240, 253, 250), outline=LEGO_TEAL, width=3)
        cx, cy = x0 + 36, y_top + h // 2
        draw.ellipse([cx - 21, cy - 21, cx + 21, cy + 21], fill=LEGO_TEAL, outline=INK, width=2)
        draw.line([(cx, cy - 11), (cx, cy + 8)], fill=(255, 255, 255), width=4)
        draw.polygon([(cx - 8, cy + 3), (cx + 8, cy + 3), (cx, cy + 12)], fill=(255, 255, 255))
        draw.text((x0 + 68, y_top + 12), "PRESS FLUSH", font=_font(20, "black"), fill=(12, 102, 92))
        draw.text((x0 + 68, y_top + 40), "Clean pocket w/ IPA first", font=_font(14, "bold"), fill=MUTED)
        return x0

    return x_right


def _draw_flip_badge(draw: ImageDraw.ImageDraw, x_right: int, y_top: int, label: str) -> int:
    """Draw classic IKEA 'Flip Model Over 180 deg' badge."""
    w, h = 262, 74
    x0 = x_right - w
    draw.rounded_rectangle([x0, y_top, x_right, y_top + h], radius=14, fill=(239, 246, 255), outline=IKEA_BLUE, width=3)
    cx, cy = x0 + 36, y_top + h // 2
    draw.arc([cx - 18, cy - 18, cx + 18, cy + 18], start=20, end=165, fill=IKEA_BLUE, width=4)
    draw.arc([cx - 18, cy - 18, cx + 18, cy + 18], start=200, end=345, fill=IKEA_BLUE, width=4)
    draw.polygon([(cx - 22, cy - 2), (cx - 10, cy - 8), (cx - 13, cy + 6)], fill=IKEA_BLUE)
    draw.polygon([(cx + 22, cy + 2), (cx + 10, cy + 8), (cx + 13, cy - 6)], fill=IKEA_BLUE)
    draw.text((x0 + 68, y_top + 13), "TURN MODEL 180°", font=_font(16, "black"), fill=IKEA_BLUE)
    draw.text((x0 + 68, y_top + 39), label, font=_font(15, "bold"), fill=INK)
    return x0


def _draw_tool_pill(draw: ImageDraw.ImageDraw, x0: int, y0: int, text: str) -> None:
    f = _font(15, "bold")
    bb = draw.textbbox((0, 0), text, font=f)
    tw = bb[2] - bb[0]
    w = tw + 46
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + 34], radius=17, fill=(241, 245, 249), outline=(148, 163, 184), width=2)
    # Mini hex-key L-icon
    kx, ky = x0 + 14, y0 + 10
    draw.line([(kx, ky + 14), (kx, ky + 2), (kx + 12, ky + 2)], fill=INK, width=3)
    draw.text((x0 + 34, y0 + 7), text, font=f, fill=INK)


def _draw_lego_parts_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    width: int,
    items: list[tuple[str, str, str]],
    box_bg: tuple[int, int, int] = BOX_BG,
) -> int:
    """Draw authentic LEGO Top-Left Parts Callout Box with real ink-outlined thumbnails!

    `items`: list of (part_png_stem, qty_text e.g. '4×', short_label e.g. 'M3×6 SHCS')
    Returns bottom Y coordinate of the box.
    """
    cols = 2 if len(items) > 1 else 1
    rows = math.ceil(len(items) / cols)
    pad = 14
    cell_w = (width - pad * 2) // cols
    cell_h = 138 if rows <= 2 else 124
    header_h = 30
    total_h = header_h + rows * cell_h + pad

    # Subtle LEGO box drop shadow
    draw.rounded_rectangle([x0 + 5, y0 + 5, x0 + width + 5, y0 + total_h + 5], radius=16, fill=(215, 224, 236))
    draw.rounded_rectangle([x0, y0, x0 + width, y0 + total_h], radius=16, fill=box_bg, outline=BOX_BORDER, width=3)
    # Top mini strip
    draw.rounded_rectangle([x0, y0, x0 + width, y0 + header_h], radius=14, fill=BOX_BORDER)
    draw.rectangle([x0, y0 + header_h - 10, x0 + width, y0 + header_h], fill=BOX_BORDER)
    draw.text((x0 + 16, y0 + 6), "PARTS FOR THIS STEP (1 CLAW)", font=_font(14, "black"), fill=(255, 255, 255))

    for idx, (stem, qty, label) in enumerate(items):
        r = idx // cols
        c = idx % cols
        cx0 = x0 + pad + c * cell_w
        cy0 = y0 + header_h + 6 + r * cell_h
        cx1 = cx0 + cell_w - 6
        cy1 = cy0 + cell_h - 8

        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        thumb_path = PARTS_DIR / f"{stem}.png"
        if thumb_path.exists():
            _fit_paste(canvas, thumb_path, (cx0 + 10, cy0 + 6, cx1 - 10, cy1 - 44), bg_transparent=True)

        # Bold LEGO quantity badge ("4×")
        _text_center(draw, (cx0 + cx1) // 2, cy1 - 31, qty, _font(21, "black"), INK)
        _text_center(draw, (cx0 + cx1) // 2, cy1 - 11, label, _font(13, "bold"), MUTED)

    return y0 + total_h


def _draw_zoom_loupe(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    img_path: Path,
    cx: int,
    cy: int,
    radius: int,
    title: str,
    subtitle: str,
    overlay_gear_lines: bool = False,
) -> None:
    """Draw a magnified circular LEGO/IKEA Zoom Loupe with crisp ink rim & banner."""
    # Shadow
    draw.ellipse([cx - radius + 5, cy - radius + 5, cx + radius + 5, cy + radius + 5], fill=(205, 214, 226))
    # Load & circular-mask loupe image
    im = Image.open(img_path).convert("RGB").resize((radius * 2, radius * 2), Image.Resampling.LANCZOS)
    if overlay_gear_lines:
        ld = ImageDraw.Draw(im)
        # Draw dashed vertical 12:00 alignment lines through Master & Slave crank arms!
        for lx in (int(radius * 0.42), int(radius * 1.58)):
            for yy in range(18, radius * 2 - 20, 14):
                ld.line([(lx, yy), (lx, min(yy + 8, radius * 2 - 20))], fill=IKEA_BLUE, width=3)
        # Highlight tooth-in-valley circle dead center!
        ld.ellipse([radius - 30, radius + 12, radius + 30, radius + 72], outline=LEGO_RED, width=4)
        ld.rounded_rectangle([radius - 42, 12, radius + 42, 38], radius=10, fill=IKEA_BLUE)
        _text_center(ld, radius, 25, "12:00 UP", _font(14, "black"), (255, 255, 255))

    mask = Image.new("L", (radius * 2, radius * 2), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, radius * 2 - 1, radius * 2 - 1], fill=255)
    canvas.paste(im, (cx - radius, cy - radius), mask)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=INK, width=5)

    # Magnifying glass badge at top-right of rim
    bx, by = cx + int(radius * 0.72), cy - int(radius * 0.72)
    draw.ellipse([bx - 18, by - 18, bx + 18, by + 18], fill=IKEA_YELLOW, outline=INK, width=3)
    draw.ellipse([bx - 8, by - 8, bx + 4, by + 4], outline=INK, width=3)
    draw.line([(bx + 3, by + 3), (bx + 10, by + 10)], fill=INK, width=3)

    # Crisp caption card beneath circle
    bw = max(radius * 2 + 24, 300)
    bx0, by0 = cx - bw // 2, cy + radius - 14
    draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 58], radius=12, fill=INK)
    _text_center(draw, cx, by0 + 18, title, _font(15, "black"), IKEA_YELLOW)
    _text_center(draw, cx, by0 + 40, subtitle, _font(13, "bold"), (240, 245, 252))


def _draw_do_dont_mini(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int) -> None:
    """Classic IKEA Do/Don't box for Step 1: Bolt base to wrist horn BEFORE dropping in servo!"""
    h = 94
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=12, fill=(255, 251, 235), outline=(217, 119, 6), width=3)
    half = w // 2
    # Left: X (Don't)
    draw.ellipse([x0 + 14, y0 + 16, x0 + 48, y0 + 50], fill=LEGO_RED, outline=INK, width=2)
    draw.line([(x0 + 24, y0 + 26), (x0 + 38, y0 + 40)], fill=(255, 255, 255), width=4)
    draw.line([(x0 + 38, y0 + 26), (x0 + 24, y0 + 40)], fill=(255, 255, 255), width=4)
    draw.text((x0 + 56, y0 + 14), "DON'T", font=_font(15, "black"), fill=LEGO_RED)
    draw.text((x0 + 56, y0 + 34), "Drop servo in first", font=_font(13, "bold"), fill=INK)
    draw.text((x0 + 56, y0 + 52), "(blocks wrist bolts!)", font=_font(12, "reg"), fill=MUTED)
    # Divider
    draw.line([(x0 + half, y0 + 12), (x0 + half, y0 + h - 12)], fill=(217, 170, 90), width=2)
    # Right: Check (Do)
    rx = x0 + half + 12
    draw.ellipse([rx, y0 + 16, rx + 34, y0 + 50], fill=LEGO_GREEN, outline=INK, width=2)
    draw.line([(rx + 8, y0 + 33), (rx + 15, y0 + 40), (rx + 26, y0 + 25)], fill=(255, 255, 255), width=4)
    draw.text((rx + 40, y0 + 14), "DO FIRST", font=_font(15, "black"), fill=LEGO_GREEN)
    draw.text((rx + 40, y0 + 34), "Bolt horn first", font=_font(13, "bold"), fill=INK)
    draw.text((rx + 40, y0 + 52), "-Y cam boss UP!", font=_font(12, "bold"), fill=IKEA_BLUE)


# =============================================================================
# PAGE 0: ICONIC LEGO / IKEA COVER PAGE
# =============================================================================
def build_cover_page(total_pages: int) -> Path:
    im = Image.new("RGB", (PW, PH), PAPER)
    draw = _draw_page_chrome(im, 0, total_pages)

    # Classic IKEA Blue + Yellow Top Cover Band inside frame
    draw.rounded_rectangle([40, 40, PW - 40, 148], radius=12, fill=IKEA_BLUE)
    draw.rectangle([40, 134, PW - 40, 148], fill=IKEA_YELLOW)

    # Giant "2×" Build-Two Badge (Classic LEGO box-corner badge!)
    draw.rounded_rectangle([PW - 220, 56, PW - 64, 122], radius=12, fill=IKEA_YELLOW, outline=INK, width=3)
    _text_center(draw, PW - 142, 81, "BUILD 2×", _font(24, "black"), INK)
    _text_center(draw, PW - 142, 108, "LEFT & RIGHT ARMS", _font(11, "bold"), INK)

    draw.text((68, 56), "RUBIKS CUBE CLAW", font=_font(40, "black"), fill=(255, 255, 255))
    draw.text((548, 72), "ASSEMBLY MANUAL  •  DUAL-ARM SO-ARM101 SOLVER", font=_font(19, "bold"), fill=(220, 238, 255))

    # Hero 3D Ink-Outlined Claw + Cube on Right Half!
    _fit_paste(im, OUT_DIR / "raw_cover_hero.png", (650, 168, PW - 50, PH - 84))

    # Left Column: Clean IKEA Visual Quick-Facts & Tools Needed
    lx = 64
    draw.text((lx, 188), "Welcome to Your Build!", font=_font(34, "black"), fill=INK)
    draw.text((lx, 236), "Visual step-by-step instructions for assembling", font=_font(19, "reg"), fill=MUTED)
    draw.text((lx, 262), "your 3D-printed geared 4-bar parallel Cube Claws.", font=_font(19, "reg"), fill=MUTED)

    # Highlight badges (zero inserts, short bolts, stock camera mount)
    highlights = [
        (LEGO_GREEN, "ZERO HEAT-SET INSERTS OR BEARINGS", "16 built-in captive M3 nut slots — drop in & bolt!"),
        (IKEA_BLUE, "EVERYDAY SHORT BOLTS (M3×16)", "Accepts any M3×12 to M3×20 SHCS + DIN 985 nylocs."),
        (LEGO_TEAL, "STOCK SO-101 CAMERA MOUNT (BOTH ARMS)", "Bolts straight onto the rear -Y pad — mounts UP!"),
    ]
    hy = 318
    for col, htitle, hsub in highlights:
        draw.rounded_rectangle([lx, hy, lx + 560, hy + 72], radius=12, fill=(248, 250, 252), outline=BORDER_LIGHT, width=2)
        draw.rounded_rectangle([lx, hy, lx + 12, hy + 72], radius=4, fill=col)
        draw.text((lx + 26, hy + 13), htitle, font=_font(16, "black"), fill=INK)
        draw.text((lx + 26, hy + 40), hsub, font=_font(15, "reg"), fill=MUTED)
        hy += 86

    # Tools Needed Box (Classic IKEA Tool Row!)
    ty = 594
    draw.rounded_rectangle([lx, ty, lx + 560, ty + 188], radius=14, fill=CREAM, outline=(194, 152, 24), width=3)
    draw.text((lx + 20, ty + 14), "TOOLS NEEDED AT YOUR WORKBENCH", font=_font(17, "black"), fill=INK)
    tools = [
        ("2.5 mm Hex", "All M3 bolts"),
        ("1.5 mm / PH1", "4× M2×6 rear"),
        ("Tweezers", "Seat M3 nylocs"),
        ("IPA Wipe", "Clean jaw pads"),
    ]
    tw = 124
    for i, (t1, t2) in enumerate(tools):
        tx = lx + 18 + i * (tw + 10)
        draw.rounded_rectangle([tx, ty + 50, tx + tw, ty + 168], radius=10, fill=(255, 255, 255), outline=(218, 198, 128), width=2)
        cx, cy = tx + tw // 2, ty + 88
        draw.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=BOX_BG, outline=INK, width=2)
        if i == 0:  # 2.5mm L-hex key
            draw.line([(cx - 8, cy + 12), (cx - 8, cy - 8), (cx + 10, cy - 8)], fill=INK, width=4)
        elif i == 1:  # Driver
            draw.line([(cx - 10, cy + 10), (cx + 8, cy - 8)], fill=INK, width=4)
            draw.ellipse([cx + 4, cy - 12, cx + 12, cy - 4], fill=LEGO_ORANGE, outline=INK, width=2)
        elif i == 2:  # Tweezers
            draw.line([(cx - 10, cy + 10), (cx + 8, cy - 10)], fill=INK, width=3)
            draw.line([(cx - 4, cy + 12), (cx + 10, cy - 8)], fill=INK, width=3)
        else:  # Wipe / Drop
            draw.polygon([(cx, cy - 12), (cx - 9, cy + 4), (cx + 9, cy + 4)], fill=LEGO_TEAL)
            draw.ellipse([cx - 9, cy - 2, cx + 9, cy + 11], fill=LEGO_TEAL)
        _text_center(draw, cx, ty + 128, t1, _font(14, "black"), INK)
        _text_center(draw, cx, ty + 148, t2, _font(12, "bold"), MUTED)

    # Build time & step count bar
    draw.rounded_rectangle([lx, 804, lx + 560, 882], radius=12, fill=INK)
    draw.text((lx + 24, 818), "10 ASSEMBLY STEPS  +  BENCH MOUNTING", font=_font(18, "black"), fill=IKEA_YELLOW)
    draw.text((lx + 24, 846), "~20 min per claw  •  Print 2 identical sets for Dual-Arm solving", font=_font(15, "bold"), fill=(226, 232, 240))

    out = OUT_DIR / "page_00_cover.png"
    im.save(out)
    print(f"Composed {out.name}")
    return out


# =============================================================================
# PAGE 1: FULL VISUAL PARTS INVENTORY + BOLT LENGTH COMPARISON
# =============================================================================
def build_inventory_page(total_pages: int) -> Path:
    im = Image.new("RGB", (PW, PH), PAPER)
    draw = _draw_page_chrome(im, 1, total_pages)

    draw.text((48, 42), "CHECK YOUR PARTS", font=_font(38, "black"), fill=INK)
    draw.text((48, 88), "Lay everything out before Step 1. Quantities shown as  1× Claw  (and  2× Claws  for both SO-ARM101 arms).", font=_font(17, "bold"), fill=MUTED)

    # LEFT PANEL: 3D-Printed & Stock Mechanical Parts (11 cards in 4x3 grid!)
    px0, py0, px1, py1 = 46, 128, 1028, 980
    draw.rounded_rectangle([px0, py0, px1, py1], radius=14, fill=(248, 250, 252), outline=BOX_BORDER, width=3)
    draw.rounded_rectangle([px0, py0, px1, py0 + 36], radius=12, fill=BOX_BORDER)
    draw.rectangle([px0, py0 + 24, px1, py0 + 36], fill=BOX_BORDER)
    draw.text((px0 + 18, py0 + 8), "3D-PRINTED & STOCK PARTS  (12 RIGID PIECES PER CLAW  •  24 FOR BOTH ARMS)", font=_font(15, "black"), fill=(255, 255, 255))

    printed_items = [
        ("part_base",      "1×  (2×)", "01_base_cradle",       "Has -Y cam boss"),
        ("part_master_f",  "1×  (2×)", "02_master_front",      "Boss faces IN"),
        ("part_master_r",  "1×  (2×)", "03_master_rear",       "Counterbore OUT"),
        ("part_slave_f",   "1×  (2×)", "04_slave_front",       "Key pocket IN"),
        ("part_slave_r",   "1×  (2×)", "05_slave_rear",        "Key pocket IN"),
        ("part_spacer",    "1×  (2×)", "06_slave_spacer",      "2 top nut slots"),
        ("part_idler",     "4×  (8×)", "07_idler_link",        "4 identical links"),
        ("part_jaw",       "2×  (4×)", "08 & 09_jaw_L/R",      "Identical twins!"),
        ("part_pad",       "2×  (4×)", "24×13.5×2 mm Pad",     "Silicone or TPU"),
        ("part_servo",     "1×  (2×)", "STS3215 + Horns",      "Stock SO-101"),
        ("part_cam_mount", "1×  (2×)", "SO-101 Cam Mount",     "Stock on BOTH!"),
    ]
    cols, rows = 4, 3
    cw = (px1 - px0 - 36) // cols
    ch = (py1 - py0 - 62) // rows
    for idx, (stem, qty, nm, note) in enumerate(printed_items):
        r, c = idx // cols, idx % cols
        cx0 = px0 + 14 + c * (cw + 4)
        cy0 = py0 + 48 + r * (ch + 4)
        cx1, cy1 = cx0 + cw - 4, cy0 + ch - 4
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        p = PARTS_DIR / f"{stem}.png"
        if p.exists():
            _fit_paste(im, p, (cx0 + 18, cy0 + 8, cx1 - 18, cy1 - 68), bg_transparent=True)
        # Qty pill top-left
        draw.rounded_rectangle([cx0 + 8, cy0 + 8, cx0 + 96, cy0 + 34], radius=8, fill=IKEA_YELLOW, outline=INK, width=2)
        _text_center(draw, cx0 + 52, cy0 + 21, qty, _font(14, "black"), INK)
        _text_center(draw, (cx0 + cx1) // 2, cy1 - 44, nm, _font(15, "black"), INK)
        _text_center(draw, (cx0 + cx1) // 2, cy1 - 22, note, _font(13, "bold"), MUTED)

    # 12th slot: Handy "Tip" card
    cx0 = px0 + 14 + 3 * (cw + 4)
    cy0 = py0 + 48 + 2 * (ch + 4)
    cx1, cy1 = cx0 + cw - 4, cy0 + ch - 4
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=CREAM, outline=(194, 152, 24), width=2)
    _text_center(draw, (cx0 + cx1) // 2, cy0 + 42, "QUICK TIP", _font(17, "black"), (160, 96, 8))
    for li, line in enumerate([
        "Test-fit 1 nyloc in",
        "a base slot first.",
        "If tight, scrape any",
        "elephant's-foot lip",
        "with a hobby knife.",
    ]):
        _text_center(draw, (cx0 + cx1) // 2, cy0 + 82 + li * 26, line, _font(14, "bold"), INK)

    # RIGHT PANEL: Fasteners + Visual Screw Length Comparison!
    rx0, ry0, rx1, ry1 = 1048, 128, PW - 46, 980
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=14, fill=BOX_BG, outline=BOX_BORDER, width=3)
    draw.rounded_rectangle([rx0, ry0, rx1, ry0 + 36], radius=12, fill=BOX_BORDER)
    draw.rectangle([rx0, ry0 + 24, rx1, ry0 + 36], fill=BOX_BORDER)
    draw.text((rx0 + 18, ry0 + 8), "FASTENERS  (1 CLAW / 2 CLAWS)", font=_font(15, "black"), fill=(255, 255, 255))

    hw_items = [
        ("part_m3x6",   "12×  (24×)", "M3 × 6 mm SHCS",    "Wrist (4) + Horns (8)"),
        ("part_m3x16",  "16×  (32×)", "M3 × 16 mm SHCS*",  "Spacer (2) + Pivots (14)"),
        ("part_m3x12",  "2×   (4×)",  "M3 × 12 mm SHCS",   "SO-101 Camera Mount"),
        ("part_m2x6",   "4×   (8×)",  "PA2.0 / M2 × 6 mm", "Rear Servo Screws"),
        ("part_nyloc",  "16×  (32×)", "M3 DIN 985 Nyloc",  "Blue ring INWARD!"),
        ("part_hexnut", "2×   (4×)",  "M3 DIN 934 Hex",    "Camera boss slots"),
    ]
    hy = ry0 + 48
    for stem, qty, nm, use in hw_items:
        draw.rounded_rectangle([rx0 + 14, hy, rx1 - 14, hy + 88], radius=10, fill=(255, 255, 255), outline=(194, 210, 228), width=2)
        p = PARTS_DIR / f"{stem}.png"
        if p.exists():
            _fit_paste(im, p, (rx0 + 22, hy + 8, rx0 + 96, hy + 80), bg_transparent=True)
        draw.text((rx0 + 110, hy + 10), nm, font=_font(17, "black"), fill=INK)
        draw.text((rx0 + 110, hy + 36), use, font=_font(14, "bold"), fill=MUTED)
        draw.rounded_rectangle([rx1 - 134, hy + 24, rx1 - 24, hy + 62], radius=10, fill=IKEA_YELLOW, outline=INK, width=2)
        _text_center(draw, rx1 - 79, hy + 43, qty, _font(16, "black"), INK)
        hy += 96

    # Visual Bolt Length Comparison Box at Bottom Right!
    gy0 = hy + 4
    draw.rounded_rectangle([rx0 + 14, gy0, rx1 - 14, ry1 - 12], radius=12, fill=(255, 255, 255), outline=INK, width=2)
    draw.text((rx0 + 28, gy0 + 10), "BOLT LENGTH COMPARISON  (*M3×12–20 ALL FIT!)", font=_font(14, "black"), fill=IKEA_BLUE)
    # Draw proportional bolt silhouettes (11.5 px per mm!)
    px_per_mm = 11.2
    bx_base = rx0 + 128
    for bi, (blbl, mm_len, col, is_m2) in enumerate([
        ("M2 × 6",  6.0,  (100, 116, 139), True),
        ("M3 × 6",  6.0,  INK, False),
        ("M3 × 12", 12.0, LEGO_TEAL, False),
        ("M3 × 16", 16.0, LEGO_ORANGE, False),
        ("M3 × 20", 20.0, (148, 163, 184), False),
    ]):
        by = gy0 + 42 + bi * 28
        draw.text((rx0 + 28, by - 8), blbl, font=_font(14, "black"), fill=INK)
        hw = 22 if not is_m2 else 16
        hh = 9 if not is_m2 else 7
        sh = 5 if not is_m2 else 4
        # Head
        draw.rounded_rectangle([bx_base - hw, by - hh, bx_base, by + hh], radius=3, fill=col, outline=INK, width=2)
        # Shank
        slen = int(mm_len * px_per_mm)
        draw.rectangle([bx_base, by - sh, bx_base + slen, by + sh], fill=(210, 218, 228), outline=INK, width=2)
        # Thread ticks
        for tx in range(bx_base + 8, bx_base + slen - 2, 7):
            draw.line([(tx, by - sh + 1), (tx - 2, by + sh - 1)], fill=(120, 130, 144), width=1)
        draw.text((bx_base + slen + 12, by - 7), f"{int(mm_len)} mm", font=_font(13, "bold"), fill=MUTED)
    draw.text((rx0 + 28, ry1 - 38), "See Page 14 for exact 1:1 mm print gauge (plain hex OK + PTFE tape)!", font=_font(13, "bold"), fill=LEGO_RED)

    out = OUT_DIR / "page_01_inventory.png"
    im.save(out)
    print(f"Composed {out.name}")
    return out


# =============================================================================
# PAGES 2..11: STEPS 1..10 LEGO / IKEA ILLUSTRATED BUILD CARDS
# =============================================================================
STEP_SPECS = [
    {
        "num": 1,
        "title": "Bolt Base Cradle onto SO-101 Wrist Horn",
        "torque": "snug",
        "flip": None,
        "tool": "2.5 mm Hex Key",
        "parts": [
            ("part_base", "1×", "01_base_cradle"),
            ("part_m3x6", "4×", "M3×6 SHCS"),
        ],
        "loupe": ("loupe_01_well.png", "BOLT WELL (Ø22.6 mm)", "Tighten all 4× M3×6 BEFORE servo!"),
        "do_dont": True,
        "tip1": "Drop 4× M3×6 bolts straight down through the open Ø22.6 mm center well onto the SO-101 wrist_roll horn.",
        "tip2": "Orientation check: face the rear -Y camera boss pad UP (top of wrist) when your arm reaches forward.",
    },
    {
        "num": 2,
        "title": "Drop In STS3215 Servo & Fasten Rear Screws",
        "torque": "snug",
        "flip": "REAR (-Y) VIEW",
        "tool": "1.5 mm Hex / PH1",
        "parts": [
            ("part_servo", "1×", "STS3215 + Horns"),
            ("part_m2x6",  "4×", "PA2.0 / M2×6"),
        ],
        "loupe": None,
        "tip1": "Slide the STS3215 servo straight down into the open-top U-cradle with its Molex bus port facing the open rear (-Y) window.",
        "tip2": "Drive 4× stock PA2.0 / M2×6 screws through the 4 rear teardrop bores into the servo tabs. Bus cable plugs in anytime!",
    },
    {
        "num": 3,
        "title": "Bolt Front & Rear Master Geared Cranks",
        "torque": "snug",
        "flip": "FRONT (+Y) VIEW",
        "tool": "2.5 mm Hex Key",
        "parts": [
            ("part_master_f", "1×", "02_master_front"),
            ("part_master_r", "1×", "03_master_rear"),
            ("part_m3x6",     "8×", "M3×6 SHCS"),
        ],
        "loupe": None,
        "tip1": "Center servo at neutral (2048). Seat BOTH master cranks with arms pointing straight UP (12:00) & gear teeth pointing INWARD.",
        "tip2": "Part telltale: raised Ø21 mm round boss faces INWARD against each aluminum horn; flat counterbored face points OUTWARD.",
    },
    {
        "num": 4,
        "title": "Build Keyed Slave Crank Sub-Assembly",
        "torque": "snug",
        "flip": None,
        "tool": "2.5 mm Hex + Tweezers",
        "subassembly": True,
        "parts": [
            ("part_slave_f", "1×", "04_slave_front"),
            ("part_slave_r", "1×", "05_slave_rear"),
            ("part_spacer",  "1×", "06_slave_spacer"),
            ("part_m3x16",   "2×", "M3×16 (12–20)"),
            ("part_nyloc",   "2×", "M3 Nyloc"),
        ],
        "loupe": ("loupe_04_nyloc.png", "NYLOC ORIENTATION", "BLUE nylon ring faces INWARD!"),
        "tip1": "Drop 2× M3 nylocs (blue ring INWARD) into 06_slave_spacer's top slots. Tall rectangular pegs lock into inner crank pockets.",
        "tip2": "Drive 2× M3×16 bolts (any M3×12–20 fits!) from front & rear and TIGHTEN SNUG so front & rear slave gears never twist apart.",
    },
    {
        "num": 5,
        "title": "Mesh Slave Sub-Assembly onto Center Tower",
        "torque": "backoff",
        "flip": None,
        "tool": "2.5 mm Hex + Tweezers",
        "parts": [
            ("part_sub_slave", "1×", "Step 4 Sub-Assy"),
            ("part_m3x16",     "2×", "M3×16 (12–20)"),
            ("part_nyloc",     "2×", "M3 Nyloc"),
        ],
        "loupe": ("loupe_05_gear_mesh.png", "GEAR TIMING CHECK", "Both arms at 12:00 • tooth in valley!", True),
        "tip1": "Drop 2× M3 nylocs (blue ring INWARD) into the center base tower's top pockets. Hold Master & Slave arms vertical (12:00).",
        "tip2": "Drive 2× M3×16 bolts from front & rear until snug against nylon ring, then BACK OFF 1/4 TURN so gears spin effortlessly!",
    },
    {
        "num": 6,
        "title": "Pin All 4 Outer Parallel Idler Links",
        "torque": "backoff",
        "flip": None,
        "tool": "2.5 mm Hex + Tweezers",
        "parts": [
            ("part_idler", "4×", "07_idler_link"),
            ("part_m3x16", "4×", "M3×16 (12–20)"),
            ("part_nyloc", "4×", "M3 Nyloc"),
        ],
        "loupe": None,
        "tip1": "Drop 4× M3 nylocs (blue ring INWARD) into the top slots of both outer towers (2 per tower). All 4 blue links are identical!",
        "tip2": "Stand all 4 links straight UP (12:00), insert 4× M3×16 bolts from front & rear, snug gently, then BACK OFF 1/4 TURN.",
    },
    {
        "num": 7,
        "title": "Pre-Load Jaw Nylocs & Drop In Both Jaws",
        "torque": "backoff",
        "flip": None,
        "tool": "2.5 mm Hex + Tweezers",
        "parts": [
            ("part_jaw",   "2×", "08 & 09_jaw_L/R"),
            ("part_m3x16", "8×", "M3×16 (12–20)"),
            ("part_nyloc", "8×", "M3 Nyloc"),
        ],
        "loupe": ("loupe_07_jaw_slots.png", "4 SLOTS PER JAW", "2× TOP-DROP (↓) + 2× SIDE-SLIDE (→)"),
        "tip1": "Good news: 08_jaw_left & 09_jaw_right are identical twins — just point both recessed pad pockets INWARD toward each other!",
        "tip2": "Pre-load all 8 nylocs (blue ring INWARD) BEFORE lowering jaws between cheeks. Insert 8× M3×16, snug, then BACK OFF 1/4 TURN.",
    },
    {
        "num": 8,
        "title": "Press In High-Friction Grip Pads",
        "torque": "press",
        "flip": None,
        "tool": "IPA Wipe",
        "parts": [
            ("part_pad", "2×", "24×13.5×2 mm Pad"),
        ],
        "loupe": None,
        "tip1": "Wipe both 0.8 mm recessed inner jaw pockets with isopropyl alcohol. Peel 3M 467MP backing (or thin CA glue for printed TPU).",
        "tip2": "Press pads firmly flush into recesses — they sit 1.2 mm proud for crisp Rubik's cube grip with zero lip snagging (57.0 mm span).",
    },
    {
        "num": 9,
        "title": "Bolt On Official SO-ARM101 Wrist Camera Mount",
        "torque": "snug",
        "flip": "REAR (-Y) VIEW",
        "tool": "2.5 mm Hex + Tweezers",
        "parts": [
            ("part_cam_mount", "1×", "Stock SO-101 Mount"),
            ("part_m3x12",     "2×", "M3×12 (10–16)"),
            ("part_hexnut",    "2×", "M3 Plain Hex"),
        ],
        "loupe": None,
        "tip1": "Drop 2× standard M3 hex nuts into the top pockets of the rear -Y camera boss pad (X = -4.5 & +3.1 mm, Z = 24.3 mm).",
        "tip2": "Bolt your stock SO-ARM101 wrist_roll_follower_so101_camera_mount.stl flush with 2× M3×12 on BOTH arms (clears gears & cable!).",
    },
    {
        "num": 10,
        "title": "Final Hand-Check & 57 mm Rubik's Cube Test",
        "torque": None,
        "flip": None,
        "tool": "57 mm 3×3 Cube",
        "parts": [],
        "loupe": None,
        "final_checklist": True,
        "tip1": "Unpowered hand-sweep: spread & squeeze paddles across 50–74 mm — both jaws must stay dead-parallel with zero gear bind!",
        "tip2": "Cube clearance test: clamp one 19 mm layer on a standard 57 mm cube — adjacent row spins cleanly (+2.5 mm/side margin). Repeat for Arm 2!",
    },
]


def build_step_page(step: dict, page_idx: int, total_pages: int) -> Path:
    is_sub = bool(step.get("subassembly", False))
    bg = CREAM if is_sub else PAPER
    im = Image.new("RGB", (PW, PH), bg)
    draw = _draw_page_chrome(im, page_idx, total_pages, bg_color=bg, is_subassembly=is_sub)

    num = step["num"]

    # Giant Classic IKEA / LEGO Step Number + Title (Top-Left!)
    if is_sub:
        draw.rounded_rectangle([50, 44, 240, 80], radius=10, fill=(217, 119, 6))
        _text_center(draw, 145, 62, "SUB-ASSEMBLY", _font(16, "black"), (255, 255, 255))
        draw.text((52, 86), str(num), font=_font(68, "black"), fill=INK)
        draw.text((118, 102), step["title"], font=_font(28, "black"), fill=INK)
        _draw_tool_pill(draw, 118, 142, step["tool"])
        parts_y0 = 190
    else:
        draw.text((50, 38), str(num), font=_font(72, "black"), fill=INK)
        tx = 114 if num < 10 else 156
        draw.text((tx, 50), step["title"], font=_font(29, "black"), fill=INK)
        _draw_tool_pill(draw, tx, 94, step["tool"])
        parts_y0 = 148

    # Top-Right IKEA / LEGO Badges (Torque + Optional Flip-180!)
    rx = PW - 48
    if step["torque"]:
        rx = _draw_torque_badge(draw, rx, 44, step["torque"]) - 14
    if step["flip"]:
        rx = _draw_flip_badge(draw, rx, 44, step["flip"]) - 14

    # Main 3D Ink-Outlined Illustration Area!
    has_left_box = bool(step["parts"]) or bool(step.get("final_checklist"))
    art_x0 = 406 if has_left_box else 60
    art_y0 = 136 if not is_sub else 174
    art_x1 = PW - 56
    art_y1 = PH - 156

    # If step has a zoom loupe on the right, reserve crisp space on bottom-right!
    loupe = step.get("loupe")
    if loupe and len(step["parts"]) <= 3 and not is_sub:
        # Put Zoom Loupe cleanly in bottom-left right UNDER the compact Parts Box!
        pass
    elif loupe and is_sub:
        # Step 4 has 5 parts (taller Parts Box on left), so put Zoom Loupe on bottom-right!
        art_x1 = PW - 340

    _fit_paste(im, OUT_DIR / f"raw_step_{num:02d}.png", (art_x0, art_y0, art_x1, art_y1))

    # Left Column: LEGO Parts Box (or Final Checklist on Step 10!)
    if step["parts"]:
        pbox_w = 342
        pbox_bot = _draw_lego_parts_box(
            im, draw, 48, parts_y0, pbox_w, step["parts"],
            box_bg=((255, 255, 255) if is_sub else BOX_BG),
        )
        # Step 1 IKEA Do/Don't mini box + Zoom Loupe stacked cleanly on the left/right!
        if step.get("do_dont"):
            _draw_do_dont_mini(draw, 48, pbox_bot + 16, pbox_w)
            if loupe:
                _draw_zoom_loupe(im, draw, OUT_DIR / loupe[0], 219, pbox_bot + 266, 126, loupe[1], loupe[2])
        elif loupe and not is_sub:
            # Place zoom loupe neatly underneath Parts Box on left!
            l_cy = min(pbox_bot + 180, PH - 295)
            l_r = min(132, (PH - 165 - pbox_bot - 80) // 2)
            l_r = max(106, l_r)
            ov = bool(len(loupe) > 3 and loupe[3])
            _draw_zoom_loupe(im, draw, OUT_DIR / loupe[0], 219, pbox_bot + l_r + 20, l_r, loupe[1], loupe[2], overlay_gear_lines=ov)
        elif loupe and is_sub:
            # Step 4 has tall 5-item Parts Box on left -> put Zoom Loupe on right!
            _draw_zoom_loupe(im, draw, OUT_DIR / loupe[0], PW - 208, 640, 138, loupe[1], loupe[2])

    elif step.get("final_checklist"):
        # Step 10 Left Checklist Card!
        cx0, cy0, cx1, cy1 = 48, 152, 412, 868
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16, fill=(236, 253, 245), outline=LEGO_GREEN, width=3)
        draw.rounded_rectangle([cx0, cy0, cx1, cy0 + 42], radius=14, fill=LEGO_GREEN)
        draw.rectangle([cx0, cy0 + 28, cx1, cy0 + 42], fill=LEGO_GREEN)
        draw.text((cx0 + 18, cy0 + 11), "CLAW QUALITY CHECKLIST", font=_font(16, "black"), fill=(255, 255, 255))

        checks = [
            ("1. Zero-Bind Parallel Sweep", "Squeeze jaws by hand (servo off).\nBoth paddles stay dead-parallel\nacross 50–74 mm with smooth feel."),
            ("2. Snug vs. Free Pivot Audit", "SNUG: 4× wrist, 8× horns, 2× spacer,\n4× rear M2, 2× camera mount.\n1/4-TURN BACK: all 14 moving pivots!"),
            ("3. Single-Layer Cube Margin", "Grip a 57 mm cube at 12:00.\nAdjacent layer rotates freely\nwith +2.5 mm margin per side."),
            ("4. Build Claw #2 (2×)!", "Repeat Steps 1–10 for your second\nSO-ARM101 arm — both arms get\nthe stock SO-101 camera mount!"),
        ]
        yy = cy0 + 58
        for ctitle, cbody in checks:
            draw.rounded_rectangle([cx0 + 14, yy, cx1 - 14, yy + 148], radius=12, fill=(255, 255, 255), outline=(167, 243, 208), width=2)
            # Checkbox icon
            draw.rounded_rectangle([cx0 + 26, yy + 14, cx0 + 50, yy + 38], radius=5, fill=LEGO_GREEN, outline=INK, width=2)
            draw.line([(cx0 + 31, yy + 26), (cx0 + 36, yy + 32), (cx0 + 45, yy + 20)], fill=(255, 255, 255), width=3)
            draw.text((cx0 + 60, yy + 15), ctitle, font=_font(16, "black"), fill=INK)
            for li, ln in enumerate(cbody.split("\n")):
                draw.text((cx0 + 26, yy + 52 + li * 26), ln, font=_font(14, "bold"), fill=MUTED)
            yy += 162

    # Clean Bottom IKEA Instruction Strip
    by0, by1 = PH - 142, PH - 64
    draw.rounded_rectangle([46, by0, PW - 46, by1], radius=12, fill=(248, 250, 252), outline=BORDER_LIGHT, width=2)
    draw.rounded_rectangle([46, by0, 56, by1], radius=4, fill=(IKEA_BLUE if not is_sub else (217, 119, 6)))
    draw.text((74, by0 + 12), f"•  {step['tip1']}", font=_font(17, "bold"), fill=INK)
    draw.text((74, by0 + 42), f"•  {step['tip2']}", font=_font(16, "reg"), fill=(55, 65, 81))

    out = OUT_DIR / f"page_{page_idx:02d}_step_{num:02d}.png"
    im.save(out)
    print(f"Composed {out.name}")
    return out


# =============================================================================
# PAGE 12: STEP 11 — DUAL-ARM BENCH ALIGNMENT & PRE-FLIGHT READY!
# =============================================================================
def build_bench_page(page_idx: int, total_pages: int) -> Path:
    im = Image.new("RGB", (PW, PH), PAPER)
    draw = _draw_page_chrome(im, page_idx, total_pages)

    draw.text((50, 38), "11", font=_font(72, "black"), fill=INK)
    draw.text((156, 50), "Mount Both Arms on Your Workbench (Ready to Solve!)", font=_font(29, "black"), fill=INK)
    _draw_tool_pill(draw, 156, 94, "Tape Measure (12.0 in / 305 mm) + Desk Clamps")

    # Right Badge
    draw.rounded_rectangle([PW - 300, 44, PW - 48, 118], radius=14, fill=IKEA_YELLOW, outline=INK, width=3)
    _text_center(draw, PW - 174, 68, "CAMERAS ON TOP!", _font(20, "black"), INK)
    _text_center(draw, PW - 174, 96, "BOTH ARM 1 & ARM 2", _font(14, "bold"), INK)

    # Ink-outlined Dual-Arm Workbench render on Right
    _fit_paste(im, OUT_DIR / "raw_step_11_bench.png", (432, 140, PW - 48, PH - 154))

    # Crisp IKEA Callout Labels over clean corners of workbench image
    # Arm 2 (top-left of render) & Arm 1 (lower-right of render) + 12" spacing callout
    draw.rounded_rectangle([460, 156, 730, 212], radius=10, fill=IKEA_BLUE, outline=INK, width=2)
    _text_center(draw, 595, 174, "ARM 2 (RIGHT / TWISTER)", _font(15, "black"), (255, 255, 255))
    _text_center(draw, 595, 196, "Base at Y = -152.5 mm  •  Facing +X", _font(13, "bold"), (219, 234, 254))

    draw.rounded_rectangle([PW - 360, 224, PW - 68, 280], radius=10, fill=LEGO_ORANGE, outline=INK, width=2)
    _text_center(draw, PW - 214, 242, "ARM 1 (LEFT / HOLDER)", _font(15, "black"), (255, 255, 255))
    _text_center(draw, PW - 214, 264, "Base at Y = +152.5 mm  •  Facing +X", _font(13, "bold"), (255, 240, 224))

    draw.rounded_rectangle([PW - 360, 152, PW - 68, 204], radius=10, fill=IKEA_YELLOW, outline=INK, width=3)
    _text_center(draw, PW - 214, 178, "SPACING: 12.0 in (305 mm)", _font(17, "black"), INK)

    # Left Column: 4-Step Physical Bench & Bring-Up Guide
    cx0, cy0, cx1, cy1 = 48, 148, 412, PH - 156
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16, fill=BOX_BG, outline=BOX_BORDER, width=3)
    draw.rounded_rectangle([cx0, cy0, cx1, cy0 + 40], radius=14, fill=BOX_BORDER)
    draw.rectangle([cx0, cy0 + 26, cx1, cy0 + 40], fill=BOX_BORDER)
    draw.text((cx0 + 18, cy0 + 10), "BENCH & CALIBRATION GUIDE", font=_font(16, "black"), fill=(255, 255, 255))

    cards = [
        ("1. Clamp Same Edge, 1 ft Apart", "Mount both bases flush on the\nsame front edge facing forward (+X),\n12.0 in (305 mm) center-to-center."),
        ("2. Cameras Pointing UP (+Z)", "Verify both stock SO-101 camera\nmounts ride on TOP of the wrists\nso neither can hit the tabletop."),
        ("3. Calibrate Neutral (2048)", "Run SO-101 calibration so neutral\nservo center holds paddles at\n57.0 mm (arms vertical 12:00)."),
        ("4. Launch Antigravity Control", "Use the so101-bringup and\nrubikscube skills to verify cameras\nand run your first in-air solve!"),
    ]
    yy = cy0 + 54
    for ctitle, cbody in cards:
        draw.rounded_rectangle([cx0 + 14, yy, cx1 - 14, yy + 158], radius=12, fill=(255, 255, 255), outline=(194, 210, 228), width=2)
        draw.text((cx0 + 26, yy + 14), ctitle, font=_font(16, "black"), fill=IKEA_BLUE)
        for li, ln in enumerate(cbody.split("\n")):
            draw.text((cx0 + 26, yy + 48 + li * 28), ln, font=_font(15, "bold"), fill=INK)
        yy += 172

    # Bottom Strip
    by0, by1 = PH - 142, PH - 64
    draw.rounded_rectangle([46, by0, PW - 46, by1], radius=12, fill=(236, 253, 245), outline=LEGO_GREEN, width=2)
    draw.text((74, by0 + 12), "•  Congratulations! Your Dual-Arm SO-ARM101 Cube Claw v2 setup is built and ready for live Gemini / Antigravity solving.", font=_font(17, "black"), fill=(15, 92, 48))
    draw.text((74, by0 + 42), "•  All 6-face reorientations run 100% in-air (zero table drops!) with continuous two-arm custody and automatic drop recovery.", font=_font(16, "bold"), fill=INK)

    out = OUT_DIR / f"page_{page_idx:02d}_step_11_bench.png"
    im.save(out)
    print(f"Composed {out.name}")
    return out


# =============================================================================
# PAGE 13 (PAGE 14/14): EXACT 1:1 MILLIMETER SCREW & NUT GAUGE (150 DPI LETTER!)
# =============================================================================
def build_screw_gauge_page(page_idx: int, total_pages: int) -> Path:
    """Render an exact 1:1 true-millimeter fastener gauge on 11.0 x 8.5 in US Letter Landscape (150 DPI)."""
    im = Image.new("RGB", (LETTER_W, LETTER_H), PAPER)
    draw = ImageDraw.Draw(im)

    m = 28
    draw.rounded_rectangle([m, m, LETTER_W - m, LETTER_H - m], radius=16, fill=PAPER, outline=INK, width=3)

    # Header band
    draw.rounded_rectangle([48, 48, LETTER_W - 48, 134], radius=12, fill=IKEA_BLUE)
    draw.rectangle([48, 122, LETTER_W - 48, 134], fill=IKEA_YELLOW)
    draw.text((74, 62), "1:1 ACTUAL-SIZE FASTENER GAUGE", font=_font(36, "black"), fill=(255, 255, 255))
    draw.rounded_rectangle([LETTER_W - 390, 62, LETTER_W - 68, 112], radius=10, fill=IKEA_YELLOW, outline=INK, width=2)
    _text_center(draw, LETTER_W - 229, 87, "PRINT AT 100% / ACTUAL SIZE", _font(16, "black"), INK)

    draw.text(
        (56, 152),
        "Verify your printout with a ruler on the 100 mm calibration bar below — then lay physical bolts & nuts directly on each silhouette!",
        font=_font(18, "bold"),
        fill=MUTED,
    )

    def _mm(v: float) -> int:
        return int(round(v * PX_PER_MM))

    # --- LEFT PANEL: EXACT 1:1 BOLT SILHOUETTES ---
    lx0, ly0, lx1, ly1 = 56, 198, 990, 916
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=14, fill=(248, 250, 252), outline=BOX_BORDER, width=3)
    draw.rounded_rectangle([lx0, ly0, lx1, ly0 + 38], radius=12, fill=BOX_BORDER)
    draw.rectangle([lx0, ly0 + 26, lx1, ly0 + 38], fill=BOX_BORDER)
    draw.text((lx0 + 18, ly0 + 9), "BOLT LENGTHS  (1:1 MILLIMETER SCALE  —  HEAD UNDERSIDE TO TIP)", font=_font(16, "black"), fill=(255, 255, 255))

    # Vertical 0 mm datum line where bolt head meets shank!
    x_datum = lx0 + 490
    draw.line([(x_datum, ly0 + 54), (x_datum, ly1 - 46)], fill=LEGO_RED, width=2)
    _text_center(draw, x_datum, ly1 - 30, "0", _font(14, "black"), LEGO_RED)
    for tick_mm in (6, 12, 16, 20):
        tx = x_datum + _mm(tick_mm)
        for yy in range(ly0 + 58, ly1 - 48, 12):
            draw.line([(tx, yy), (tx, min(yy + 6, ly1 - 48))], fill=(180, 192, 208), width=1)
        _text_center(draw, tx, ly1 - 30, str(tick_mm), _font(13, "bold"), MUTED)
    draw.text((x_datum + _mm(20) + 16, ly1 - 38), "mm", font=_font(13, "bold"), fill=MUTED)

    bolts = [
        ("PA2.0 / M2 × 6 mm",    "4× / claw  (8× dual)",  "Step 2: Rear servo tabs",         2.0, 3.8, 2.0,  6.0, (100, 116, 139)),
        ("M3 × 6 mm SHCS",       "12× / claw (24× dual)", "Step 1: Wrist (4) • Step 3: Horns (8)", 3.0, 5.5, 3.0,  6.0, INK),
        ("M3 × 12 mm SHCS",      "2× / claw  (4× dual)",  "Step 9: Official SO-101 Camera",  3.0, 5.5, 3.0, 12.0, LEGO_TEAL),
        ("M3 × 16 mm SHCS",      "16× / claw (32× dual)", "Steps 4–7: Spacer (2) + Pivots (14)", 3.0, 5.5, 3.0, 16.0, LEGO_ORANGE),
        ("M3 × 20 mm (Max OK)",  "Optional substitute",   "Any M3×12–20 fits all 16 slots!", 3.0, 5.5, 3.0, 20.0, (148, 163, 184)),
    ]
    for bi, (title, qty, where, d_mm, hd_mm, hl_mm, len_mm, col) in enumerate(bolts):
        cy = ly0 + 108 + bi * 116
        # Card background
        draw.rounded_rectangle([lx0 + 16, cy - 42, lx0 + 444, cy + 44], radius=10, fill=(255, 255, 255), outline=BORDER_LIGHT, width=2)
        draw.text((lx0 + 28, cy - 34), title, font=_font(18, "black"), fill=INK)
        draw.text((lx0 + 28, cy - 8), qty, font=_font(14, "black"), fill=IKEA_BLUE)
        draw.text((lx0 + 28, cy + 14), where, font=_font(13, "bold"), fill=MUTED)

        # EXACT 1:1 mm Bolt Silhouette!
        hw = _mm(hl_mm)
        hh = max(2, _mm(hd_mm / 2.0))
        sh = max(2, _mm(d_mm / 2.0))
        slen = _mm(len_mm)
        draw.rounded_rectangle([x_datum - hw, cy - hh, x_datum, cy + hh], radius=2, fill=col, outline=INK, width=2)
        draw.rectangle([x_datum, cy - sh, x_datum + slen, cy + sh], fill=(215, 222, 232), outline=INK, width=2)
        # Callout tag to right of bolt tip
        draw.text((x_datum + slen + 14, cy - 10), f"{int(len_mm)} mm", font=_font(16, "black"), fill=INK)

    # --- RIGHT PANEL: EXACT 1:1 M3 NUTS + PLAIN HEX SUBSTITUTION TIP ---
    rx0, ry0, rx1, ry1 = 1014, 198, LETTER_W - 56, 916
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=14, fill=BOX_BG, outline=BOX_BORDER, width=3)
    draw.rounded_rectangle([rx0, ry0, rx1, ry0 + 38], radius=12, fill=BOX_BORDER)
    draw.rectangle([rx0, ry0 + 26, rx1, ry0 + 38], fill=BOX_BORDER)
    draw.text((rx0 + 18, ry0 + 9), "M3 NUTS  (1:1 SCALE)  &  NO-NYLOC TIP", font=_font(16, "black"), fill=(255, 255, 255))

    # 1:1 Hex silhouettes
    ny = ry0 + 96
    draw.rounded_rectangle([rx0 + 16, ny - 36, rx1 - 16, ny + 180], radius=12, fill=(255, 255, 255), outline=BORDER_LIGHT, width=2)
    draw.text((rx0 + 32, ny - 24), "M3 HEX ACROSS-FLATS = 5.5 mm (1:1)", font=_font(15, "black"), fill=INK)

    def _draw_1to1_hex(cx: int, cy: int, fill_c):
        r_px = (5.5 / math.sqrt(3.0)) * PX_PER_MM  # exact circumradius of 5.5 mm AF hex!
        pts = [(cx + r_px * math.cos(k * math.pi / 3.0 + math.pi / 6.0),
                cy + r_px * math.sin(k * math.pi / 3.0 + math.pi / 6.0)) for k in range(6)]
        draw.polygon(pts, fill=fill_c, outline=INK)
        draw.line(pts + [pts[0]], fill=INK, width=2)
        ir = 1.5 * PX_PER_MM
        draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=(255, 255, 255), outline=INK, width=2)

    # DIN 985 Nyloc (top + side profile)
    _draw_1to1_hex(rx0 + 82, ny + 38, (226, 232, 240))
    # Side profile: 2.5 mm metal + 1.5 mm blue collar = 4.0 mm total
    sx = rx0 + 148
    hh_n = _mm(5.5 / 2.0)
    draw.rectangle([sx, ny + 38 - hh_n, sx + _mm(2.5), ny + 38 + hh_n], fill=(215, 222, 232), outline=INK, width=2)
    draw.rounded_rectangle([sx + _mm(2.5), ny + 38 - hh_n + 2, sx + _mm(4.0), ny + 38 + hh_n - 2], radius=3, fill=(24, 114, 244), outline=INK, width=2)
    draw.text((sx + _mm(4.0) + 18, ny + 18), "M3 DIN 985 Nyloc (16× / claw)", font=_font(15, "black"), fill=INK)
    draw.text((sx + _mm(4.0) + 18, ny + 40), "4.0 mm thick • Blue ring INWARD!", font=_font(13, "bold"), fill=IKEA_BLUE)

    # DIN 934 Plain Hex (top + side profile)
    _draw_1to1_hex(rx0 + 82, ny + 124, (226, 232, 240))
    draw.rectangle([sx, ny + 124 - hh_n, sx + _mm(2.4), ny + 124 + hh_n], fill=(215, 222, 232), outline=INK, width=2)
    draw.text((sx + _mm(4.0) + 18, ny + 104), "M3 DIN 934 Plain Hex (2× / claw)", font=_font(15, "black"), fill=INK)
    draw.text((sx + _mm(4.0) + 18, ny + 126), "2.4 mm thick • Camera boss slots", font=_font(13, "bold"), fill=MUTED)

    # Plain M3 Hex Nut Substitution Guide (Cream LEGO tip box!)
    ty0 = ny + 198
    draw.rounded_rectangle([rx0 + 16, ty0, rx1 - 16, ry1 - 16], radius=12, fill=CREAM, outline=(194, 152, 24), width=3)
    draw.text((rx0 + 32, ty0 + 16), "NO M3 NYLOCS? PLAIN HEX NUTS WORK!", font=_font(16, "black"), fill=(160, 82, 8))
    notes = [
        "Standard M3 hex nuts fit every single slot",
        "(exact same 5.5 mm across-flats width!).",
        "",
        "• Step 4 (Spacer) & Step 9 (Cam): use plain",
        "  M3 hex nuts as-is (tightened SNUG).",
        "• Steps 5–7 (14 moving pivots, 1/4-turn loose):",
        "  keep bolts from backing out with either:",
        "  1) 1–2 turns of PTFE plumber's tape or a",
        "     tiny strand of dental floss on threads;",
        "  2) Tiny dab of clear nail polish / PVA glue",
        "     on the nut & bolt tip after adjusting;",
        "  3) Tiny drop of BLUE Loctite on metal ONLY",
        "     (keep liquid Loctite off PLA/PETG!).",
    ]
    for ni, line in enumerate(notes):
        f = _font(14, "black" if line.startswith("•") else "bold")
        draw.text((rx0 + 32, ty0 + 48 + ni * 25), line, font=f, fill=INK)

    # --- BOTTOM BAR: EXACT 100 mm CALIBRATION RULER ---
    cy0 = 944
    draw.rounded_rectangle([56, cy0, LETTER_W - 56, LETTER_H - 96], radius=14, fill=(255, 255, 255), outline=INK, width=3)
    draw.text((80, cy0 + 18), "100 mm SCALE VERIFICATION RULER  (MUST MEASURE EXACTLY 100 mm / 3.94 in WHEN PRINTED AT 100%!)", font=_font(17, "black"), fill=LEGO_RED)

    rx_start = 80
    ry_bar = cy0 + 58
    bar_h = 46
    for cm in range(10):
        bx0 = rx_start + _mm(cm * 10)
        bx1 = rx_start + _mm((cm + 1) * 10)
        fill_c = IKEA_YELLOW if (cm % 2 == 0) else (255, 255, 255)
        draw.rectangle([bx0, ry_bar, bx1, ry_bar + bar_h], fill=fill_c, outline=INK, width=2)
        draw.text((bx0 - 6, ry_bar + bar_h + 8), str(cm * 10), font=_font(14, "black"), fill=INK)
        # 1 mm sub-ticks along top edge
        for sub in range(1, 10):
            tx = rx_start + _mm(cm * 10 + sub)
            th = 14 if sub == 5 else 8
            draw.line([(tx, ry_bar), (tx, ry_bar + th)], fill=INK, width=1)
    bx_end = rx_start + _mm(100)
    draw.text((bx_end - 18, ry_bar + bar_h + 8), "100 mm", font=_font(14, "black"), fill=LEGO_RED)

    # Also show 1 inch (25.4 mm) reference next to it!
    ix0 = bx_end + 96
    ix1 = ix0 + _mm(25.4)
    draw.rectangle([ix0, ry_bar, ix1, ry_bar + bar_h], fill=BOX_BG, outline=IKEA_BLUE, width=2)
    _text_center(draw, (ix0 + ix1) // 2, ry_bar + bar_h // 2, "1.00 in", _font(15, "black"), IKEA_BLUE)
    draw.text((ix0, ry_bar + bar_h + 8), "25.4 mm check", font=_font(14, "bold"), fill=MUTED)

    # Footer
    draw.text((56, LETTER_H - 64), "RUBIKS CUBE CLAW  •  DUAL-ARM SO-ARM101 RUBIK'S CUBE SOLVER", font=_font(15, "bold"), fill=MUTED)
    pnum = f"{page_idx + 1} / {total_pages}"
    bb = draw.textbbox((0, 0), pnum, font=_font(18, "black"))
    draw.text((LETTER_W - 56 - (bb[2] - bb[0]), LETTER_H - 66), pnum, font=_font(18, "black"), fill=INK)

    out = OUT_DIR / f"page_{page_idx:02d}_screw_gauge.png"
    im.save(out, dpi=(LETTER_DPI, LETTER_DPI))
    print(f"Composed {out.name} (exact 1:1 @ {LETTER_DPI:.0f} DPI)")
    return out


def _pad_to_letter(img_path: Path) -> Image.Image:
    """Center a 1600x1060 manual spread cleanly onto an exact 1650x1275 (11x8.5 in @ 150 DPI) sheet."""
    im = Image.open(img_path).convert("RGB")
    if im.size == (LETTER_W, LETTER_H):
        return im
    sheet = Image.new("RGB", (LETTER_W, LETTER_H), PAPER)
    ox = (LETTER_W - im.width) // 2
    oy = (LETTER_H - im.height) // 2
    sheet.paste(im, (ox, oy))
    return sheet


def export_pdf_manual(page_paths: list[Path], pdf_out: Path) -> None:
    """Export all 14 US Letter Landscape sheets into one crisp standalone PDF."""
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    sheets = [_pad_to_letter(p) for p in page_paths]
    sheets[0].save(
        pdf_out,
        "PDF",
        resolution=LETTER_DPI,
        save_all=True,
        append_images=sheets[1:],
        title="Rubiks Cube Claw — LEGO / IKEA Style Assembly Manual",
        author="Rubiks Cube Claw Project",
    )
    mb = pdf_out.stat().st_size / (1024 * 1024)
    print(f"Exported {len(sheets)}-page PDF manual -> {pdf_out} ({mb:.2f} MB)")


def main() -> None:
    global OUT_DIR, PARTS_DIR
    parser = argparse.ArgumentParser(description="Compose the 14-page LEGO/IKEA PDF manual for Rubiks Cube Claw.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DOCS_DIR / "_build_manual",
        help="Directory containing Stage-1 raw renders (raw_step_*.png, parts/, loupe_*.png).",
    )
    parser.add_argument(
        "--pdf-out",
        type=Path,
        default=PDF_PATH,
        help="Destination path for the standalone multi-page PDF manual.",
    )
    args = parser.parse_args()
    OUT_DIR = args.raw_dir.resolve()
    PARTS_DIR = OUT_DIR / "parts"

    total_pages = 14  # Cover + Inventory + Steps 1..10 + Step 11 Dual-Arm Bench + Page 14 1:1 Gauge!
    page_paths: list[Path] = []
    page_paths.append(build_cover_page(total_pages))
    page_paths.append(build_inventory_page(total_pages))
    for idx, step in enumerate(STEP_SPECS, start=2):
        page_paths.append(build_step_page(step, idx, total_pages))
    page_paths.append(build_bench_page(12, total_pages))
    page_paths.append(build_screw_gauge_page(13, total_pages))

    export_pdf_manual(page_paths, args.pdf_out.resolve())
    print("\nALL 14 LEGO/IKEA ASSEMBLY MANUAL PAGES + STANDALONE PDF READY!")


if __name__ == "__main__":
    main()
