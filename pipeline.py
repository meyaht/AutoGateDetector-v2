"""AutoGateDetector v0.2 — headless gate detection pipeline.

Usage:
    python pipeline.py <cloud.npy> [options]

    --axis X|Y|both|auto|Z  Slice axis — X, Y, both, auto (default: auto=Y), or Z (Z-pass)
    --step 0.5      Step between slices in metres (default: 0.5)
    --thickness 0.5 Slab thickness in metres (default: 0.5)
    --zmin 1.5      Min Z to keep (default: 1.5)
    --zmax 15.0     Max Z to keep (default: 15.0)
    --out results/  Output directory (default: results/)
    --launch        Open Streamlit viewer after detection (default: True)
    --no-launch     Skip Streamlit launch
    --no-gd         Skip pushing results to GateDetector and launching it

Imports detect logic from GateDetector so algorithm improvements apply automatically.
"""

import argparse
import json
import sys
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Allow importing from GateDetector without installing it as a package
_GATEDETECTOR = Path(__file__).parent.parent / "GateDetector"
if str(_GATEDETECTOR) not in sys.path:
    sys.path.insert(0, str(_GATEDETECTOR))

import numpy as np
from scipy.signal import find_peaks
from gatedetector.detect import detect_gates, detect_pipe_circles, Gate
from gatedetector.slab import extract_slab, cloud_bounds


def detect_and_align(pts: np.ndarray) -> tuple:
    """Detect primary rack direction and rotate cloud to align to nearest cardinal axis.

    Two improvements over naive longest-run:
    1. Z>0.5m filter for detection only — ground returns create long occupied
       runs at many angles and confuse the detector; above-ground points are
       dominated by the rack structure.
    2. Aspect-ratio scoring: score = longest_run / perp_spread (p10–p90).
       The rack is long AND narrow; scattered equipment and ground clutter
       have a lower aspect ratio and will not win.

    Returns (aligned_pts, rot_deg, [cx, cy], scan_axis).
    """
    # Strip ground returns for detection only — full cloud still used for scanning
    detect_pts = pts[pts[:, 2] > 0.5]
    if len(detect_pts) < 1000:
        detect_pts = pts  # fallback for sparse elevated-only sets

    n = min(200_000, len(detect_pts))
    rng = np.random.default_rng(42)
    xy = detect_pts[rng.choice(len(detect_pts), n, replace=False), :2].astype(np.float64)
    c = xy.mean(axis=0)
    xy_c = xy - c

    bin_m = 0.5
    best_deg = 0
    best_score = -1.0

    for deg in range(180):
        rad = np.deg2rad(deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        # Main axis projection → longest consecutive run of occupied bins
        proj = xy_c[:, 0] * cos_a + xy_c[:, 1] * sin_a
        lo = proj.min()
        n_bins = max(1, int((proj.max() - lo) / bin_m) + 1)
        bins = np.clip(((proj - lo) / bin_m).astype(np.int32), 0, n_bins - 1)
        occ = np.zeros(n_bins, dtype=bool)
        occ[bins] = True
        padded = np.concatenate([[False], occ, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends   = np.where(diff == -1)[0]
        longest = int((ends - starts).max()) if len(starts) else 0

        # Perpendicular spread (p10–p90) — narrow = good
        perp = xy_c[:, 0] * (-sin_a) + xy_c[:, 1] * cos_a
        perp_spread = max(float(np.percentile(perp, 90) - np.percentile(perp, 10)), 1.0)

        score = longest / perp_spread
        if score > best_score:
            best_score = score
            best_deg = deg

    snap_deg = round(best_deg / 90) * 90
    rot_deg  = float(snap_deg - best_deg)

    print(f"[pipeline] Axis detection: rack direction={best_deg}°, "
          f"snap={snap_deg}°, rotating by {rot_deg:+.1f}°  "
          f"(aspect score={best_score:.2f}, Z>0.5m pts={len(detect_pts):,})", flush=True)

    # Rotate entire cloud around its XY centroid
    r = np.deg2rad(rot_deg)
    rc, rs = float(np.cos(r)), float(np.sin(r))
    cx, cy = float(c[0]), float(c[1])
    aligned = pts.copy()
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    aligned[:, 0] = dx * rc - dy * rs + cx
    aligned[:, 1] = dx * rs + dy * rc + cy

    # After rotation, rack aligns to snap_deg.
    # Scan axis is perpendicular to the rack:
    #   snap=0°  → rack runs along X → scan slices along Y
    #   snap=90° → rack runs along Y → scan slices along X
    scan_axis = "Y" if snap_deg % 180 == 0 else "X"

    return aligned, rot_deg, [cx, cy], scan_axis


def load_cloud(path: str) -> np.ndarray:
    print(f"[pipeline] Loading {path} ...", flush=True)
    t0 = time.time()
    ext = Path(path).suffix.lower()
    if ext == ".e57":
        pts = _load_e57(path)
    else:
        pts = np.load(path)
        if pts.dtype != np.float32:
            pts = pts.astype(np.float32)
    print(f"[pipeline] Loaded {len(pts):,} pts in {time.time()-t0:.1f}s", flush=True)
    return pts


def _load_e57(path: str) -> np.ndarray:
    import pye57
    e57 = pye57.E57(str(path))
    n_scans = e57.scan_count
    chunks = []
    for idx in range(n_scans):
        print(f"[pipeline]   E57 scan {idx+1}/{n_scans} ...", flush=True)
        data = e57.read_scan(idx, ignore_missing_fields=True)
        x = np.asarray(data["cartesianX"], dtype=np.float32)
        y = np.asarray(data["cartesianY"], dtype=np.float32)
        z = np.asarray(data["cartesianZ"], dtype=np.float32)
        chunks.append(np.column_stack([x, y, z]))
    return np.concatenate(chunks) if chunks else np.empty((0, 3), dtype=np.float32)


def _make_plan_thumb_base(
    pts_z: np.ndarray,
    bounds: dict,
    thumb_w: int = 680,
    thumb_h: int = 1400,
) -> dict:
    """Pre-render the XY cloud scatter as a small plan thumbnail.

    Returns a dict with the PIL Image and coordinate transform params so
    _save_slice_image can copy-and-annotate it per gate without re-rendering
    the scatter every time.
    """
    from PIL import Image

    PAD = 40
    x_min, x_max = bounds["xmin"], bounds["xmax"]
    y_min, y_max = bounds["ymin"], bounds["ymax"]
    x_range = max(x_max - x_min, 1e-6)
    y_range = max(y_max - y_min, 1e-6)
    scale = min((thumb_w - 2 * PAD) / x_range, (thumb_h - 2 * PAD) / y_range)

    rng = np.random.default_rng(1)
    n = min(150_000, len(pts_z))
    idx = rng.choice(len(pts_z), n, replace=False)
    sub = pts_z[idx]
    x = sub[:, 0].astype(np.float32)
    y = sub[:, 1].astype(np.float32)

    buf = np.full((thumb_h, thumb_w, 3), (18, 18, 28), dtype=np.uint8)
    px_arr = np.clip((PAD + (x - x_min) * scale).astype(np.int32), 0, thumb_w - 1)
    py_arr = np.clip((thumb_h - PAD - (y - y_min) * scale).astype(np.int32), 0, thumb_h - 1)
    buf[py_arr, px_arr] = (55, 100, 145)

    print(f"[pipeline] Plan thumbnail base rendered ({thumb_w}x{thumb_h})", flush=True)
    return {
        "img":   Image.fromarray(buf),
        "scale": scale,
        "x_min": x_min,
        "y_min": y_min,
        "w":     thumb_w,
        "h":     thumb_h,
        "PAD":   PAD,
    }


def _make_elevation_thumb_base(
    pts: np.ndarray,
    bounds: dict,
    thumb_w: int = 680,
    thumb_h: int = 1400,
) -> dict:
    """Pre-render the XZ elevation view looking north from the south.

    X is horizontal, Z is vertical.  All cloud points are projected onto XZ
    (Y depth is ignored).  Pre-rendered once and copy-annotated per Z-slice.
    """
    from PIL import Image

    PAD = 40
    x_min, x_max = bounds["xmin"], bounds["xmax"]
    z_min, z_max = bounds["zmin"], bounds["zmax"]
    x_range = max(x_max - x_min, 1e-6)
    z_range = max(z_max - z_min, 1e-6)
    scale = min((thumb_w - 2 * PAD) / x_range, (thumb_h - 2 * PAD) / z_range)

    rng = np.random.default_rng(2)
    n = min(150_000, len(pts))
    idx = rng.choice(len(pts), n, replace=False)
    sub = pts[idx]
    x = sub[:, 0].astype(np.float32)
    z = sub[:, 2].astype(np.float32)

    buf = np.full((thumb_h, thumb_w, 3), (18, 18, 28), dtype=np.uint8)
    px_arr = np.clip((PAD + (x - x_min) * scale).astype(np.int32), 0, thumb_w - 1)
    py_arr = np.clip((thumb_h - PAD - (z - z_min) * scale).astype(np.int32), 0, thumb_h - 1)
    buf[py_arr, px_arr] = (55, 100, 145)

    print(f"[pipeline] Elevation thumbnail base rendered ({thumb_w}x{thumb_h})", flush=True)
    return {
        "img":   Image.fromarray(buf),
        "scale": scale,
        "x_min": x_min,
        "z_min": z_min,
        "w":     thumb_w,
        "h":     thumb_h,
        "PAD":   PAD,
    }


def _save_z_slice_image(
    uv_xy: np.ndarray,
    pos_z: float,
    elevation_thumb: dict,
    run_dir: Path,
) -> str:
    """Render a Z-slice combined image and save as PNG.

    Left panel: XZ elevation thumbnail with a horizontal line at pos_z.
    Right panel: XY scatter for this Z slab (X horizontal, Y vertical).

    No gates or pipe circles — Z-pass is image-only.
    Returns the filename for reference.
    """
    from PIL import Image, ImageDraw, ImageFont

    W, H = 2400, 1400
    PAD = 80

    fname = f"slice_Z_{pos_z:.2f}m.png"
    fpath = run_dir / fname

    uv_plot = uv_xy
    if len(uv_xy) > 100_000:
        rng = np.random.default_rng(0)
        uv_plot = uv_xy[rng.choice(len(uv_xy), 100_000, replace=False)]

    u_min, v_min = uv_plot.min(axis=0)
    u_max, v_max = uv_plot.max(axis=0)
    u_range = max(u_max - u_min, 1e-6)
    v_range = max(v_max - v_min, 1e-6)
    scale = min((W - 2 * PAD) / u_range, (H - 2 * PAD) / v_range)

    # Right panel: XY scatter
    buf = np.full((H, W, 3), (26, 26, 26), dtype=np.uint8)
    pts_px_x = np.clip((PAD + (uv_plot[:, 0] - u_min) * scale).astype(np.int32), 0, W - 1)
    pts_px_y = np.clip((H - PAD - (uv_plot[:, 1] - v_min) * scale).astype(np.int32), 0, H - 1)
    buf[pts_px_y, pts_px_x] = (136, 136, 136)
    img = Image.fromarray(buf)
    draw = ImageDraw.Draw(img)

    GRID_COL = (55, 55, 65)
    for u_m in range(int(np.floor(u_min)), int(np.ceil(u_max)) + 1):
        px = int(PAD + (u_m - u_min) * scale)
        if PAD <= px < W - PAD:
            draw.line([(px, PAD), (px, H - PAD)], fill=GRID_COL, width=2)
    for v_m in range(int(np.floor(v_min)), int(np.ceil(v_max)) + 1):
        py = int(H - PAD - (v_m - v_min) * scale)
        if PAD <= py < H - PAD:
            draw.line([(PAD, py), (W - PAD, py)], fill=GRID_COL, width=2)

    try:
        font    = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 26)
        lbl_font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 20)
    except Exception:
        font = lbl_font = ImageFont.load_default()

    draw.text((W // 2 - 40, H - 36), "X (m)", fill=(180, 180, 180), font=font)
    draw.text((8, H // 2 - 40), "Y\n(m)", fill=(180, 180, 180), font=font)
    draw.text((PAD, 12), f"Z = {pos_z:.2f} m — XY plan slice  ({len(uv_xy):,} pts)",
              fill=(255, 255, 255), font=font)

    # Left panel: elevation thumbnail with line at pos_z
    tw     = elevation_thumb["w"]
    th     = elevation_thumb["h"]
    tpad   = elevation_thumb["PAD"]
    tscale = elevation_thumb["scale"]
    tx_min = elevation_thumb["x_min"]
    tz_min = elevation_thumb["z_min"]

    thumb = elevation_thumb["img"].copy()
    tdraw = ImageDraw.Draw(thumb)

    py_line = int(th - tpad - (pos_z - tz_min) * tscale)
    if 0 <= py_line < th:
        tdraw.line([(0, py_line), (tw, py_line)], fill=(200, 200, 60), width=2)

    tdraw.line([(tw - 1, 0), (tw - 1, th)], fill=(60, 60, 80), width=4)
    tdraw.text((8, 8), "XZ Elevation", fill=(120, 120, 140), font=lbl_font)

    combined_h = max(th, H)
    combined = Image.new("RGB", (tw + W, combined_h), color=(26, 26, 26))
    combined.paste(thumb, (0, 0))
    combined.paste(img,   (tw, 0))
    combined.save(fpath, compress_level=0)
    return fname


def _save_slice_image(
    uv: np.ndarray,
    gates: list,
    pipe_circles: list,
    pos: float,
    axis: str,
    u_label: str,
    v_label: str,
    run_dir: Path,
    plan_thumb: dict | None = None,
) -> str:
    """Render a 2D slice with gate boxes and fitted pipe circles, save as PNG.

    If plan_thumb is provided (from _make_plan_thumb_base), the output is a
    combined image: plan thumbnail (left) + cross-section slice (right).

    Uses Pillow only — no matplotlib required.
    Returns the filename (not full path) for embedding in the JSON.
    """
    from PIL import Image, ImageDraw, ImageFont

    W, H = 2400, 1400
    PAD = 80  # pixel padding around data

    fname = f"slice_{axis}_{pos:.2f}m.png"
    fpath = run_dir / fname

    # Subsample for speed
    uv_plot = uv
    if len(uv) > 100_000:
        rng = np.random.default_rng(0)
        uv_plot = uv[rng.choice(len(uv), 100_000, replace=False)]

    # World → pixel transform (flip V so Z increases upward)
    u_min, v_min = uv_plot.min(axis=0)
    u_max, v_max = uv_plot.max(axis=0)
    u_range = max(u_max - u_min, 1e-6)
    v_range = max(v_max - v_min, 1e-6)
    scale = min((W - 2 * PAD) / u_range, (H - 2 * PAD) / v_range)

    def to_px(u, v):
        px = int(PAD + (u - u_min) * scale)
        py = int(H - PAD - (v - v_min) * scale)
        return px, py

    # Point scatter (vectorised)
    buf = np.full((H, W, 3), (26, 26, 26), dtype=np.uint8)
    pts_px_x = np.clip((PAD + (uv_plot[:, 0] - u_min) * scale).astype(np.int32), 0, W - 1)
    pts_px_y = np.clip((H - PAD - (uv_plot[:, 1] - v_min) * scale).astype(np.int32), 0, H - 1)
    buf[pts_px_y, pts_px_x] = (136, 136, 136)
    img = Image.fromarray(buf)
    draw = ImageDraw.Draw(img)

    # Meter grid — faint lines at each whole-metre world coordinate
    GRID_COL = (55, 55, 65)
    u_start = int(np.floor(u_min))
    v_start = int(np.floor(v_min))
    u_end   = int(np.ceil(u_max)) + 1
    v_end   = int(np.ceil(v_max)) + 1
    for u_m in range(u_start, u_end):
        px = int(PAD + (u_m - u_min) * scale)
        if PAD <= px < W - PAD:
            draw.line([(px, PAD), (px, H - PAD)], fill=GRID_COL, width=2)
    for v_m in range(v_start, v_end):
        py = int(H - PAD - (v_m - v_min) * scale)
        if PAD <= py < H - PAD:
            draw.line([(PAD, py), (W - PAD, py)], fill=GRID_COL, width=2)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 26)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    # Fitted pipe circles — cyan outlines with nominal size label
    for pc in pipe_circles:
        cx_px, cy_px = to_px(pc["u_m"], pc["v_m"])
        r_px = int(pc["radius_m"] * scale)
        if r_px < 1:
            continue
        draw.ellipse(
            [cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px],
            outline=(0, 200, 220), width=2,
        )
        lbl = f"{pc['nominal_in']}\""
        draw.text((cx_px - r_px, cy_px - r_px - 26), lbl, fill=(0, 200, 220), font=font_sm)

    # Gate bounding boxes
    palette = [
        (243, 156, 18), (231, 76, 60), (46, 204, 113),
        (52, 152, 219), (155, 89, 182),
    ]
    for ci, g in enumerate(gates):
        d = g.to_dict()
        u0, v0, u1, v1 = d["bbox_2d"]
        color = palette[ci % len(palette)]
        x0, y0 = to_px(u0, v0)
        x1, y1 = to_px(u1, v1)
        draw.rectangle([x0, min(y0, y1), x1, max(y0, y1)], outline=color, width=4)
        lbl = f"{d['gate_id']}  conf={d['confidence']:.2f}  {d['pipe_count']} pipes"
        draw.text((x0 + 6, min(y0, y1) - 32), lbl, fill=color, font=font)

    # Axis labels
    draw.text((W // 2 - 80, H - 36), f"{u_label} (m)", fill=(180, 180, 180), font=font)
    draw.text((8, H // 2 - 60), f"{v_label}\n(m)", fill=(180, 180, 180), font=font)
    title = (f"Slice {axis}={pos:.2f} m  —  {len(gates)} gate(s)"
             f"  {len(pipe_circles)} pipe(s)")
    draw.text((PAD, 12), title, fill=(255, 255, 255), font=font)

    # --- Plan thumbnail panel (left side) ---
    if plan_thumb is not None:
        tw = plan_thumb["w"]
        th = plan_thumb["h"]
        tpad = plan_thumb["PAD"]
        tscale = plan_thumb["scale"]
        tx_min = plan_thumb["x_min"]
        ty_min = plan_thumb["y_min"]

        thumb = plan_thumb["img"].copy()
        tdraw = ImageDraw.Draw(thumb)

        def to_tpx(xw, yw):
            return (int(tpad + (xw - tx_min) * tscale),
                    int(th - tpad - (yw - ty_min) * tscale))

        # Scan-plane position line
        if axis == "Y":
            _, py_line = to_tpx(tx_min, pos)
            if 0 <= py_line < th:
                tdraw.line([(0, py_line), (tw, py_line)], fill=(200, 200, 60), width=2)
        else:  # X
            px_line, _ = to_tpx(pos, ty_min)
            if 0 <= px_line < tw:
                tdraw.line([(px_line, 0), (px_line, th)], fill=(200, 200, 60), width=2)

        # Gate boxes on thumbnail
        COL_Y_T = (243, 156, 18)
        COL_X_T = (0, 210, 230)
        MIN_TPX = 6
        for g in gates:
            d = g.to_dict()
            b3 = d.get("bbox_3d", [])
            if len(b3) != 6:
                continue
            gx0, gy0, _, gx1, gy1, _ = b3
            ax = d.get("axis", "Y")
            col = COL_Y_T if ax == "Y" else COL_X_T
            tx0, ty0 = to_tpx(gx0, gy0)
            tx1, ty1 = to_tpx(gx1, gy1)
            lx0, lx1 = min(tx0, tx1), max(tx0, tx1)
            ly0, ly1 = min(ty0, ty1), max(ty0, ty1)
            if ax == "Y" and (ly1 - ly0) < MIN_TPX:
                mid = (ly0 + ly1) // 2
                ly0, ly1 = mid - MIN_TPX // 2, mid + MIN_TPX // 2
            if ax == "X" and (lx1 - lx0) < MIN_TPX:
                mid = (lx0 + lx1) // 2
                lx0, lx1 = mid - MIN_TPX // 2, mid + MIN_TPX // 2
            tdraw.rectangle([lx0, ly0, lx1, ly1], outline=col, width=4)

        # Separator + label
        tdraw.line([(tw - 1, 0), (tw - 1, th)], fill=(60, 60, 80), width=4)
        try:
            lbl_font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 20)
        except Exception:
            lbl_font = ImageFont.load_default()
        tdraw.text((8, 8), "XY Plan", fill=(120, 120, 140), font=lbl_font)

        combined_h = max(th, H)
        combined = Image.new("RGB", (tw + W, combined_h), color=(26, 26, 26))
        combined.paste(thumb, (0, 0))
        combined.paste(img,   (tw, 0))
        img = combined

    img.save(fpath)
    return fname


def _save_plan_image(pts_z: np.ndarray, all_gates: list, run_dir: Path,
                     px_per_m: int = 60) -> str:
    """Render a high-resolution top-down XY plan view PNG.

    Canvas size is derived from the cloud's world extent at px_per_m pixels/metre,
    so the image can be opened full-screen and panned to read gate labels.

    Returns the filename string for embedding in JSON.
    """
    from PIL import Image, ImageDraw, ImageFont

    PAD = 100   # px border around data extents
    fname = "plan.png"
    fpath = run_dir / fname

    # Subsample for rendering — more points = denser scatter at large scale
    rng = np.random.default_rng(0)
    n = min(1_000_000, len(pts_z))
    idx = rng.choice(len(pts_z), n, replace=False)
    sub = pts_z[idx]

    x = sub[:, 0].astype(np.float32)
    y = sub[:, 1].astype(np.float32)
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())

    # Expand bounds to fully contain every gate bbox
    for g in all_gates:
        b3 = g.get("bbox_3d", [])
        if len(b3) == 6:
            x_min = min(x_min, b3[0], b3[3])
            x_max = max(x_max, b3[0], b3[3])
            y_min = min(y_min, b3[1], b3[4])
            y_max = max(y_max, b3[1], b3[4])

    W = int((x_max - x_min) * px_per_m) + 2 * PAD
    H = int((y_max - y_min) * px_per_m) + 2 * PAD
    print(f"[pipeline] Plan image: {W}x{H} px  ({x_max-x_min:.0f}x{y_max-y_min:.0f} m "
          f"@ {px_per_m}px/m)", flush=True)

    def to_px(xw, yw):
        return (int(PAD + (xw - x_min) * px_per_m),
                int(H - PAD - (yw - y_min) * px_per_m))

    # Vectorised point scatter
    buf = np.full((H, W, 3), (18, 18, 28), dtype=np.uint8)
    px_arr = np.clip((PAD + (x - x_min) * px_per_m).astype(np.int32), 0, W - 1)
    py_arr = np.clip((H - PAD - (y - y_min) * px_per_m).astype(np.int32), 0, H - 1)
    buf[py_arr, px_arr] = (65, 125, 175)

    img = Image.fromarray(buf)
    draw = ImageDraw.Draw(img)

    # Fonts — two sizes
    try:
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 14)
        font_ax  = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 11)
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 16)
    except Exception:
        font_lbl = font_ax = font_hdr = ImageFont.load_default()

    # Coordinate grid — lines and tick labels every 10 m
    grid_step = 10
    grid_color = (38, 38, 55)
    tick_color = (90, 90, 110)
    for gx in range(int(x_min // grid_step) * grid_step,
                    int(x_max // grid_step) * grid_step + grid_step + 1,
                    grid_step):
        if x_min - 1 <= gx <= x_max + 1:
            px_g, _ = to_px(gx, y_min)
            draw.line([(px_g, 0), (px_g, H)], fill=grid_color, width=1)
            # Tick label at bottom and top
            lbl = f"{gx}m"
            draw.text((px_g + 3, H - PAD + 4), lbl, fill=tick_color, font=font_ax)
            draw.text((px_g + 3, PAD // 2 - 8), lbl, fill=tick_color, font=font_ax)

    for gy in range(int(y_min // grid_step) * grid_step,
                    int(y_max // grid_step) * grid_step + grid_step + 1,
                    grid_step):
        if y_min - 1 <= gy <= y_max + 1:
            _, py_g = to_px(x_min, gy)
            draw.line([(0, py_g), (W, py_g)], fill=grid_color, width=1)
            lbl = f"{gy}m"
            draw.text((PAD // 2 - 35, py_g - 8), lbl, fill=tick_color, font=font_ax)
            draw.text((W - PAD + 4, py_g - 8), lbl, fill=tick_color, font=font_ax)

    # Gate boxes + labels
    MIN_PX = 6   # minimum box thickness for the slab-depth axis
    COL_Y = (243, 156, 18)   # orange  — Y-axis scan (XZ plane)
    COL_X = (0,  210, 230)   # cyan    — X-axis scan (YZ plane)

    for g in all_gates:
        b3 = g.get("bbox_3d", [])
        if len(b3) != 6:
            continue
        gx0, gy0, _, gx1, gy1, _ = b3
        ax    = g.get("axis", "Y")
        pos   = g.get("position_m", 0.0)
        pipes = g.get("pipe_count", 0)
        gid   = g.get("gate_id", "")
        color = COL_Y if ax == "Y" else COL_X

        x0p, y0p = to_px(gx0, gy0)
        x1p, y1p = to_px(gx1, gy1)
        lx0, lx1 = min(x0p, x1p), max(x0p, x1p)
        ly0, ly1 = min(y0p, y1p), max(y0p, y1p)

        # Enforce minimum visible box thickness on the slab-depth axis
        if ax == "Y" and (ly1 - ly0) < MIN_PX:
            mid = (ly0 + ly1) // 2
            ly0, ly1 = mid - MIN_PX // 2, mid + MIN_PX // 2
        if ax == "X" and (lx1 - lx0) < MIN_PX:
            mid = (lx0 + lx1) // 2
            lx0, lx1 = mid - MIN_PX // 2, mid + MIN_PX // 2

        draw.rectangle([lx0, ly0, lx1, ly1], outline=color, width=2)

        # Label: gate_id on line 1, axis/position/pipes on line 2
        line1 = gid
        line2 = f"{ax}={pos:.1f}m  {pipes}p"
        lbl_x = lx0 + 3
        if ax == "Y":
            # Label above the box
            draw.text((lbl_x, ly0 - 30), line1, fill=color, font=font_lbl)
            draw.text((lbl_x, ly0 - 16), line2, fill=color, font=font_ax)
        else:
            # Label to the right, vertically centered
            cy_box = (ly0 + ly1) // 2
            draw.text((lx1 + 6, cy_box - 15), line1, fill=color, font=font_lbl)
            draw.text((lx1 + 6, cy_box + 1),  line2, fill=color, font=font_ax)

    # Scale bar (50 m)
    bar_m  = 50
    bar_px = bar_m * px_per_m
    bar_x0 = W - PAD - bar_px
    bar_y0 = H - PAD + 50
    draw.line([(bar_x0, bar_y0), (bar_x0 + bar_px, bar_y0)], fill=(200, 200, 200), width=4)
    for tx in [bar_x0, bar_x0 + bar_px]:
        draw.line([(tx, bar_y0 - 8), (tx, bar_y0 + 8)], fill=(200, 200, 200), width=3)
    draw.text((bar_x0 + bar_px // 2 - 20, bar_y0 - 22),
              f"{bar_m} m", fill=(200, 200, 200), font=font_lbl)

    # Title + legend
    y_count = sum(1 for g in all_gates if g.get("axis") == "Y")
    x_count = sum(1 for g in all_gates if g.get("axis") == "X")
    draw.text((PAD, 12),
              f"Plan View (XY)   {y_count} Y-axis gates (orange / XZ plane)"
              f"   {x_count} X-axis gates (cyan / YZ plane)"
              f"   {px_per_m}px/m",
              fill=(210, 210, 210), font=font_hdr)

    img.save(fpath)
    print(f"[pipeline] Saved plan image -> {fpath}  ({W}x{H})", flush=True)
    return fname


def _propagate_pipe_detections(
    all_pipe_detections: list,
    all_gates: list,
    pts_z: np.ndarray,
    step_m: float,
    thickness_m: float,
    run_dir: Path,
    plan_thumb: dict,
) -> list:
    """After the main scan, search for each detected pipe in the adjacent slices.

    A real pipe is a continuous object — if it appears at position P it almost
    certainly appears at P±step too.  For every known circle centre, extract a
    tight window of points from the neighbouring slab and try to fit a circle
    with relaxed thresholds (we have a strong spatial prior).  Any match is
    merged into that slice's record and the image is re-rendered.

    Returns the updated all_pipe_detections list (may contain new entries for
    previously empty adjacent slices).
    """
    if not all_pipe_detections:
        return all_pipe_detections

    print(f"\n[pipeline] ── Pipe propagation pass ──────────────────────────", flush=True)

    _rnd = lambda p: round(float(p), 6)

    # Build lookups keyed by (axis, pos)
    pos_circles  = {}   # (axis, pos) → current circle list
    pos_det_idx  = {}   # (axis, pos) → index in all_pipe_detections
    for i, det in enumerate(all_pipe_detections):
        key = (det["axis"], _rnd(det["position_m"]))
        pos_circles[key] = list(det["circles"])
        pos_det_idx[key] = i

    gate_map = {}       # (axis, pos) → list of gate dicts
    for g in all_gates:
        if g.get("gate_id") == "_CLOUD_META_":
            continue
        key = (g.get("axis", "Y"), _rnd(g.get("position_m", 0)))
        gate_map.setdefault(key, []).append(g)

    # ── Search pass ─────────────────────────────────────────────────────────
    # Cache slab extractions so each adjacent position is only extracted once.
    uv_cache  = {}   # (axis, adj_pos) → (uv, u_label, v_label) | None
    additions = {}   # (axis, adj_pos) → list of newly-found circles

    n_total = len(all_pipe_detections)
    print(f"[pipeline] Propagation: checking {n_total} source slice(s)…", flush=True)
    t_prop  = time.time()
    BAR_W   = 28

    def _bar(done, total, new_found, elapsed):
        frac   = done / max(total, 1)
        filled = int(BAR_W * frac)
        bar    = "=" * filled + (">" if filled < BAR_W else "=") + " " * max(0, BAR_W - filled - 1)
        return (f"\r  [{bar}] {done}/{total}  "
                f"new={new_found}  {elapsed:.0f}s  ")

    for det_i, det in enumerate(all_pipe_detections):
        axis  = det["axis"]
        pos   = det["position_m"]
        known = det["circles"]
        sys.stdout.write(_bar(det_i + 1, n_total,
                              sum(len(v) for v in additions.values()),
                              time.time() - t_prop))
        sys.stdout.flush()
        if not known:
            continue

        for direction in (-1, 1):
            adj_pos = _rnd(pos + direction * step_m)
            adj_key = (axis, adj_pos)

            if adj_key not in uv_cache:
                _, uv_adj, u_lbl, v_lbl = extract_slab(
                    pts_z, axis=axis, position_m=adj_pos, thickness_m=thickness_m,
                )
                uv_cache[adj_key] = (
                    (uv_adj, u_lbl, v_lbl)
                    if (uv_adj is not None and len(uv_adj) >= 10)
                    else None
                )

            cached = uv_cache[adj_key]
            if cached is None:
                continue
            uv_adj = cached[0]

            existing = pos_circles.get(adj_key, [])
            pending  = additions.get(adj_key, [])

            for pc in known:
                u_c, v_c, r_c = pc["u_m"], pc["v_m"], pc["radius_m"]

                # Skip if a circle is already close to this centre in the adj slice
                if any(
                    abs(e["u_m"] - u_c) < 0.15 and abs(e["v_m"] - v_c) < 0.15
                    for e in existing + pending
                ):
                    continue

                # Extract a tight window around the expected circle centre
                sr = r_c + 0.20   # radius + 200 mm margin
                mask = (
                    (uv_adj[:, 0] >= u_c - sr) & (uv_adj[:, 0] <= u_c + sr) &
                    (uv_adj[:, 1] >= v_c - sr) & (uv_adj[:, 1] <= v_c + sr)
                )
                nearby = uv_adj[mask]
                if len(nearby) < 6:
                    continue

                # Relax thresholds — spatial prior justifies a lower bar
                candidates = detect_pipe_circles(
                    nearby, min_inlier_frac=0.40, min_arc_deg=120.0,
                )
                for fc in candidates:
                    if abs(fc["u_m"] - u_c) < 0.15 and abs(fc["v_m"] - v_c) < 0.15:
                        additions.setdefault(adj_key, []).append(fc)
                        break   # one match per known pipe

    sys.stdout.write("\n")
    sys.stdout.flush()

    if not additions:
        print(f"[pipeline] Propagation: no new circles found.", flush=True)
        return all_pipe_detections

    total_new = sum(len(v) for v in additions.values())
    print(f"[pipeline] Propagation: {total_new} new pipe circle(s) across "
          f"{len(additions)} slice(s).", flush=True)

    # ── Apply pass: merge and re-render ─────────────────────────────────────
    updated = list(all_pipe_detections)

    for adj_key, new_circles in sorted(additions.items()):
        axis, adj_pos = adj_key
        cached = uv_cache.get(adj_key)
        if cached is None:
            continue
        uv_adj, u_lbl, v_lbl = cached

        _GATE_EXTRA = {"slice_image"}
        gate_objs  = [Gate.from_dict({k: v for k, v in g.items() if k not in _GATE_EXTRA})
                      for g in gate_map.get(adj_key, [])]
        all_circles = pos_circles.get(adj_key, []) + new_circles

        img_fname = _save_slice_image(
            uv_adj, gate_objs, all_circles, adj_pos,
            axis, u_lbl, v_lbl, run_dir, plan_thumb=plan_thumb,
        )
        print(f"[pipeline]   {axis}={adj_pos:.2f}m  +{len(new_circles)} propagated pipe(s)"
              f"  → {img_fname}", flush=True)

        if adj_key in pos_det_idx:
            i = pos_det_idx[adj_key]
            rec = dict(updated[i])
            rec["circles"]     = all_circles
            rec["slice_image"] = img_fname
            updated[i] = rec
        else:
            updated.append({
                "axis":        axis,
                "position_m":  adj_pos,
                "slice_image": img_fname,
                "circles":     all_circles,
            })

    return updated


def _find_bent_positions(
    pts_z: np.ndarray,
    scan_axis: str,
    bounds: dict,
    bin_m: float = 0.05,
    min_spacing_m: float = 1.0,
    height_percentile: float = 75.0,
) -> list[float]:
    """Locate frame bent positions using a 1D point density histogram.

    Frame bents are dense steel structures — they create clear spikes in a
    histogram of point counts along the scan axis.  Peaks above the 75th
    percentile of bin counts, separated by at least 1 m, are returned as
    bent positions.  No geometry analysis required: the cloud itself tells
    us where the steel is.

    Returns a sorted list of bent positions in metres.
    """
    ax_idx = {"X": 0, "Y": 1}[scan_axis]
    ax_min = bounds[{"X": "xmin", "Y": "ymin"}[scan_axis]]
    ax_max = bounds[{"X": "xmax", "Y": "ymax"}[scan_axis]]

    coords = pts_z[:, ax_idx]
    bins   = np.arange(ax_min, ax_max + bin_m, bin_m)
    counts, edges = np.histogram(coords, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0

    min_dist_bins = max(1, int(min_spacing_m / bin_m))
    height_thresh = float(np.percentile(counts, height_percentile))

    peaks, _ = find_peaks(counts, height=height_thresh, distance=min_dist_bins)

    if len(peaks) == 0:
        print(f"[pipeline] ─── {scan_axis}-bent detection: no peaks found "
              f"(height≥{height_thresh:.0f}), falling back to full sweep ───", flush=True)
        return []

    bent_positions = sorted(float(centers[p]) for p in peaks)
    print(f"[pipeline] ─── {scan_axis}-bent detection: {len(bent_positions)} frame bent(s) "
          f"(bin={bin_m*1000:.0f}mm, height≥{height_thresh:.0f}, "
          f"min_spacing={min_spacing_m}m) ───", flush=True)
    return bent_positions


def _has_structural_support(uv: np.ndarray, pc: dict,
                            look_below_m: float = 0.15,
                            min_pts: int = 10) -> bool:
    """Return True if there are enough points in a horizontal band just below
    the pipe bottom, indicating a structural support (beam / adjacent pipe row).

    The beam sits at the lower quadrant of the pipe or just below it — focus
    the search window tightly around the pipe bottom (default 150 mm window)
    rather than a broad 300 mm zone that may catch unrelated structure.

    Pipes in a rack always rest on something.  A circle whose floor zone is
    empty is almost certainly a false positive floating between beam rows.
    """
    u_c, v_c, r_c = pc["u_m"], pc["v_m"], pc["radius_m"]
    mask = (
        (uv[:, 0] >= u_c - r_c - 0.10) & (uv[:, 0] <= u_c + r_c + 0.10) &
        (uv[:, 1] >= v_c - r_c - look_below_m) & (uv[:, 1] <= v_c - r_c + 0.05)
    )
    return int(mask.sum()) >= min_pts


def _bottom_beam_pipe_search(
    uv: np.ndarray,
    gates: list,
    existing_circles: list,
) -> list:
    """Targeted pipe search along the bottom beam of each gate.

    Pipes resting on the bottom chord have their lower arc buried against the
    beam; only the upper ~150° is visible.  When many pipes are packed side by
    side the standard connected-component fit merges them into one blob.

    Strategy:
      1. Restrict to a vertical band just above the gate bottom (v0 → v0+0.6 m).
      2. Build a 1D histogram along the horizontal axis to locate individual pipe
         columns as peaks — each peak is a candidate pipe centre.
      3. For each peak, extract a narrow column of points and attempt a circle
         fit with relaxed thresholds (arc ≥ 130°).
    """
    new_circles = []
    already = {(round(pc["u_m"], 2), round(pc["v_m"], 2)) for pc in existing_circles}

    for g in gates:
        u0, v0, u1, v1 = g.to_dict()["bbox_2d"]

        # Bottom-beam zone: 50 mm below v0 to 600 mm above it
        bz_mask = (
            (uv[:, 0] >= u0 - 0.10) & (uv[:, 0] <= u1 + 0.10) &
            (uv[:, 1] >= v0 - 0.05) & (uv[:, 1] <= v0 + 0.60)
        )
        uv_zone = uv[bz_mask]
        if len(uv_zone) < 20:
            continue

        # 1D histogram along horizontal axis — 20 mm bins
        bin_w = 0.020
        bins = np.arange(u0 - 0.10, u1 + 0.10 + bin_w, bin_w)
        hist, edges = np.histogram(uv_zone[:, 0], bins=bins)

        # Peaks separated by at least 60 mm (smallest pipe OD = 60 mm)
        min_sep = max(1, int(0.060 / bin_w))
        peaks, _ = find_peaks(hist, distance=min_sep, height=4)

        for pi in peaks:
            u_peak = float((edges[pi] + edges[pi + 1]) / 2)

            # Skip if already have a circle near this horizontal position
            if any(abs(u_peak - pc["u_m"]) < 0.10
                   for pc in existing_circles + new_circles):
                continue

            # Extract narrow column around peak, tall enough for any pipe size
            col_mask = (
                (uv[:, 0] >= u_peak - 0.25) & (uv[:, 0] <= u_peak + 0.25) &
                (uv[:, 1] >= v0 - 0.05)     & (uv[:, 1] <= v0 + 0.55)
            )
            nearby = uv[col_mask]
            if len(nearby) < 6:
                continue

            # Relaxed arc: upper half only (pipe resting on beam)
            candidates = detect_pipe_circles(
                nearby, min_inlier_frac=0.40, min_arc_deg=130.0,
            )
            for c in candidates:
                key = (round(c["u_m"], 2), round(c["v_m"], 2))
                if key not in already and u0 - 0.15 <= c["u_m"] <= u1 + 0.15:
                    if _has_structural_support(uv, c):
                        new_circles.append(c)
                        already.add(key)
                        break   # one pipe per peak

    return new_circles


def run_z_pass(
    pts: np.ndarray,
    run_dir: Path,
    step_m: float = 0.10,
    thickness_m: float = 0.10,
) -> list:
    """Scan the full cloud along Z in step_m increments.

    No gate or pipe detection.  Produces:
        plan.png                  — high-res XY top-down view (full cloud, no gates)
        slice_Z_X.XXm.png         — per-Z combined image (XZ elevation left, XY scatter right)
    """
    bounds = cloud_bounds(pts)
    z_min  = float(bounds["zmin"])
    z_max  = float(bounds["zmax"])

    positions = np.arange(z_min + thickness_m / 2, z_max, step_m)
    n_pos = len(positions)

    print(f"", flush=True)
    print(f"[pipeline] ═══ Z-pass  ({n_pos} slices, Z={z_min:.2f}–{z_max:.2f} m, "
          f"step={step_m*100:.0f} cm, thickness={thickness_m*100:.0f} cm) ═══", flush=True)

    # High-res plan (XY, no gates)
    _save_plan_image(pts, [], run_dir)

    # Elevation thumbnail — pre-rendered once, reused per slice
    elev_thumb = _make_elevation_thumb_base(pts, bounds)

    t_start   = time.time()
    BAR_W     = 40
    done_count = [0]
    bar_lock  = threading.Lock()

    def _bar(done, elapsed):
        frac   = done / max(n_pos, 1)
        filled = int(BAR_W * frac)
        bar    = "\u2501" * filled + ("\u257a" if filled < BAR_W else "\u2501") + " " * max(0, BAR_W - filled - 1)
        pct    = f"{frac*100:5.1f}%"
        cnt    = f"{done}/{n_pos}"
        if done > 0 and elapsed > 0:
            eta_s  = elapsed / done * (n_pos - done)
            eta    = f"eta {int(eta_s//60):02d}:{int(eta_s%60):02d}"
            rate   = f"{done/elapsed:.1f} slice/s"
        else:
            eta    = "eta --:--"
            rate   = ""
        return f"\r  {bar} {pct}  {cnt}  {elapsed:.0f}s  {rate}  {eta}  "

    CHUNK = 50_000_000  # rows per Z-mask chunk — keeps peak bool alloc ~150 MB

    def _comb_score(coords: np.ndarray, bin_m: float = 0.05):
        """Return (score, peak_positions) for a 1D coordinate array.

        Score = n_peaks * regularity, where regularity = 1 / (CV of inter-peak gaps + 0.1).
        High score means many evenly-spaced peaks — the structural beam comb signature.
        """
        if len(coords) < 50:
            return 0.0, []
        lo, hi = float(coords.min()), float(coords.max())
        if hi - lo < 1.0:
            return 0.0, []
        bins  = np.arange(lo, hi + bin_m, bin_m)
        hist, edges = np.histogram(coords, bins=bins)
        hist_norm = hist / (hist.max() + 1e-6)
        min_dist  = max(1, int(0.5 / bin_m))   # peaks at least 0.5 m apart
        peaks, _  = find_peaks(hist_norm, height=0.15, distance=min_dist)
        if len(peaks) < 2:
            return 0.0, []
        gaps        = np.diff(peaks).astype(float)
        cv          = np.std(gaps) / (np.mean(gaps) + 1e-6)
        regularity  = 1.0 / (cv + 0.1)
        score       = float(len(peaks)) * regularity
        peak_pos    = (edges[peaks] + bin_m / 2).tolist()
        return score, peak_pos

    def _z_worker(pos):
        half  = thickness_m / 2
        z_lo  = pos - half
        z_hi  = pos + half
        parts = []
        for start in range(0, len(pts), CHUNK):
            z_chunk  = pts[start:start + CHUNK, 2]           # strided view, no copy
            chunk_ok = (z_chunk >= z_lo) & (z_chunk < z_hi)  # ~50 MB bool
            idx      = np.where(chunk_ok)[0]
            if len(idx):
                parts.append(pts[start + idx])
        if not parts:
            return pos, None, 0.0, [], 0.0, []
        sub = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if len(sub) < 10:
            return pos, None, 0.0, [], 0.0, []
        uv_xy     = sub[:, :2]   # X, Y
        img_fname = _save_z_slice_image(uv_xy, float(pos), elev_thumb, run_dir)
        sx, px    = _comb_score(sub[:, 0])   # X projection
        sy, py    = _comb_score(sub[:, 1])   # Y projection
        return pos, img_fname, sx, px, sy, py

    n_workers = max(1, (os.cpu_count() or 4) - 1)
    slice_scores = []   # (pos, score_x, peaks_x, score_y, peaks_y)
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_map = {executor.submit(_z_worker, float(p)): float(p) for p in positions}
        for future in as_completed(future_map):
            pos, img_fname, sx, px, sy, py = future.result()
            slice_scores.append((pos, sx, px, sy, py))
            with bar_lock:
                done_count[0] += 1
                sys.stdout.write(_bar(done_count[0], time.time() - t_start))
                sys.stdout.flush()

    sys.stdout.write("\n")
    elapsed = time.time() - t_start
    print(f"[pipeline] Z-pass done — {n_pos} slices in {elapsed:.0f}s", flush=True)

    # ── Structural tier detection ─────────────────────────────────────────────
    # Combined score = sum of X and Y comb scores.
    # Geometric mean can't be used — beams running along the long axis produce
    # a continuous histogram in that projection (sx≈0 always), zeroing the product.
    # Sum degrades cleanly to whichever axis has the signal.
    slice_scores.sort(key=lambda r: r[0])  # sort by Z position

    # Step 1 — Z floor: grade clutter (road surface, vehicles, drainage) at
    # Z < 3 m scores high and swamps structural tiers.  Exclude from scoring.
    Z_STRUCTURAL_MIN = 3.0
    above_grade = [(r, r[1] + r[3]) for r in slice_scores if r[0] >= Z_STRUCTURAL_MIN]

    if not above_grade:
        tiers = []
    else:
        scores_ag = np.array([s for _, s in above_grade])
        threshold  = np.median(scores_ag) + 1.5 * np.std(scores_ag)

        # Step 2 — collect candidates above threshold
        candidates = []
        for r, score in above_grade:
            if score >= threshold:
                pos, sx, px, sy, py = r
                candidates.append({
                    "z":       round(float(pos), 3),
                    "score":   round(float(score), 2),
                    "beams_x": [round(v, 3) for v in px],
                    "beams_y": [round(v, 3) for v in py],
                })

        # Step 3 — non-maximum suppression: merge candidates within 0.5 m,
        # keep the one with the highest score in each cluster.
        NMS_RADIUS = 0.5
        candidates.sort(key=lambda c: -c["score"])  # descending by score
        suppressed = []
        for c in candidates:
            if not any(abs(c["z"] - s["z"]) < NMS_RADIUS for s in suppressed):
                suppressed.append(c)
        tiers = sorted(suppressed, key=lambda c: c["z"])  # back to Z order

    tiers_path = run_dir / "tiers.json"
    with open(tiers_path, "w") as f:
        json.dump({"tiers": tiers}, f, indent=2)

    print(f"[pipeline] Structural tiers detected: {len(tiers)}", flush=True)
    for t in tiers:
        print(f"           Z={t['z']:.2f}m  score={t['score']:.1f}  "
              f"beams_x={len(t['beams_x'])}  beams_y={len(t['beams_y'])}", flush=True)
    print(f"[pipeline] Saved tiers -> {tiers_path}", flush=True)
    return tiers


def run_pipeline(
    cloud_path: str,
    axis: str = "auto",
    step_m: float = 0.5,
    thickness_m: float = 0.5,
    zmin: float = 1.5,
    zmax: float = 15.0,
    out_dir: str = "results",
    launch: bool = True,
    launch_gd: bool = True,
    pts: np.ndarray = None,
    run_dir: Path = None,
) -> Path:
    if pts is None:
        pts = load_cloud(cloud_path)

    # Z filter
    z_col = 2
    mask = (pts[:, z_col] >= zmin) & (pts[:, z_col] <= zmax)
    pts_z = pts[mask]
    print(f"[pipeline] After Z filter ({zmin}–{zmax}m): {len(pts_z):,} pts", flush=True)

    rot_deg    = 0.0
    align_center = [float(pts_z[:, 0].mean()), float(pts_z[:, 1].mean())]
    # Auto-alignment disabled — align cloud manually in CloudCompare before running
    # if axis.lower() == "auto":
    #     pts_z, rot_deg, align_center, axis = detect_and_align(pts_z)
    if axis.lower() == "auto":
        axis = "Y"  # default scan axis when alignment is disabled

    scan_axes = ["X", "Y"] if axis.upper() == "BOTH" else [axis.upper()]

    bounds = cloud_bounds(pts_z)

    # Use provided run_dir or create a new timestamped one
    if run_dir is None:
        ts = time.strftime("%Y%m%dT%H%M%S")
        run_dir = Path(out_dir) / ts
    else:
        ts = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Pre-render plan thumbnail once (reused by every slice image)
    plan_thumb = _make_plan_thumb_base(pts_z, bounds)

    all_gates = []
    all_pipe_detections = []  # per-slice pipe circle records
    n_slices_total = 0
    t_start = time.time()

    for scan_axis in scan_axes:
        ax_key_min = {"X": "xmin", "Y": "ymin"}[scan_axis]
        ax_key_max = {"X": "xmax", "Y": "ymax"}[scan_axis]
        ax_min = bounds[ax_key_min]
        ax_max = bounds[ax_key_max]

        # Locate frame bents via point density histogram, then scan only those positions
        bent_positions = _find_bent_positions(pts_z, scan_axis, bounds)
        if bent_positions:
            positions = np.array(bent_positions)
        else:
            # Fallback: no bents found — scan everything
            print(f"[pipeline] WARNING: bent detection found no frames on {scan_axis}, "
                  f"falling back to full sweep.", flush=True)
            positions = np.arange(ax_min + step_m / 2, ax_max, step_m)

        n_slices_total += len(positions)
        n_pos = len(positions)
        print(f"", flush=True)
        print(f"[pipeline] ═══ {scan_axis}-axis scan  ({n_pos} slices at frame positions, "
              f"{ax_min:.1f}–{ax_max:.1f} m) ═══", flush=True)
        axis_gate_count  = 0
        axis_pipe_count  = 0
        BAR_W = 28
        bar_lock = threading.Lock()
        done_count = [0]
        axis_gate_count_arr = [0]
        axis_pipe_count_arr = [0]

        def _scan_bar(done, gates_n, pipes_n, elapsed):
            frac   = done / max(n_pos, 1)
            filled = int(BAR_W * frac)
            bar    = "=" * filled + (">" if filled < BAR_W else "=") + " " * max(0, BAR_W - filled - 1)
            return (f"\r  {scan_axis}: [{bar}] {done}/{n_pos}  "
                    f"gates={gates_n}  pipes={pipes_n}  {elapsed:.0f}s  ")

        def _scan_worker(pos):
            _, uv, u_label, v_label = extract_slab(
                pts_z, axis=scan_axis, position_m=float(pos), thickness_m=thickness_m,
            )
            if uv is None or len(uv) < 10:
                return {"pos": float(pos), "gates": [], "pipe_circles": [],
                        "img_fname": None, "u_label": u_label, "v_label": v_label}

            gates, _ = detect_gates(
                uv, axis=scan_axis, position_m=float(pos), thickness_m=thickness_m,
                pts3d=pts_z, verbose=False,
            )

            # Struct pass confirmed this position is a real frame bent.
            # If detect_gates found nothing, synthesise a gate spanning the
            # full cross-section so the slice is still recorded.
            if not gates:
                u0f, v0f = float(uv[:, 0].min()), float(uv[:, 1].min())
                u1f, v1f = float(uv[:, 0].max()), float(uv[:, 1].max())
                bbox2 = [u0f, v0f, u1f, v1f]
                ax_idx = {"X": 0, "Y": 1}[scan_axis]
                u_idx  = {"X": 1, "Y": 0}[scan_axis]
                b3 = [0.0] * 6
                b3[ax_idx]     = float(pos) - thickness_m / 2
                b3[ax_idx + 3] = float(pos) + thickness_m / 2
                b3[u_idx]      = bbox2[0];  b3[u_idx + 3] = bbox2[2]
                b3[2]          = bbox2[1];  b3[5]         = bbox2[3]
                import uuid as _uuid
                gates = [Gate(
                    gate_id=f"GATE_{_uuid.uuid4().hex[:6].upper()}",
                    axis=scan_axis,
                    position_m=float(pos),
                    thickness_m=thickness_m,
                    bbox_2d=bbox2,
                    bbox_3d=b3,
                    opening_area_m2=(u1f - u0f) * (v1f - v0f),
                    confidence=0.0,
                    source="struct",
                )]

            pipe_circles = detect_pipe_circles(uv)

            if gates and pipe_circles:
                gate_bboxes = [g.to_dict()["bbox_2d"] for g in gates]
                margin = 0.15
                def _in_any_gate(pc, _bboxes=gate_bboxes, _m=margin):
                    u, v = pc["u_m"], pc["v_m"]
                    for u0, v0, u1, v1 in _bboxes:
                        if u0 - _m <= u <= u1 + _m and v0 - _m <= v <= v1 + _m:
                            return True
                    return False
                pipe_circles = [pc for pc in pipe_circles if _in_any_gate(pc)]

            if pipe_circles:
                pipe_circles = [pc for pc in pipe_circles
                                if _has_structural_support(uv, pc)]

            if gates:
                bottom_extras = _bottom_beam_pipe_search(uv, gates, pipe_circles)
                pipe_circles = pipe_circles + bottom_extras

            img_fname = None
            if gates or pipe_circles:
                img_fname = _save_slice_image(uv, gates, pipe_circles, float(pos),
                                              scan_axis, u_label, v_label, run_dir,
                                              plan_thumb=plan_thumb)

            return {"pos": float(pos), "gates": gates, "pipe_circles": pipe_circles,
                    "img_fname": img_fname, "u_label": u_label, "v_label": v_label}

        n_workers = max(1, (os.cpu_count() or 4) - 1)
        scan_results = {}
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_map = {executor.submit(_scan_worker, pos): pos for pos in positions}
            for future in as_completed(future_map):
                result = future.result()
                scan_results[result["pos"]] = result
                with bar_lock:
                    done_count[0] += 1
                    if result["gates"]:
                        axis_gate_count_arr[0] += len(result["gates"])
                        sys.stdout.write(
                            f"\n[pipeline]   {scan_axis}={result['pos']:.1f}m → "
                            f"{len(result['gates'])} gates, {len(result['pipe_circles'])} pipe(s)\n"
                        )
                    axis_pipe_count_arr[0] += len(result["pipe_circles"])
                    sys.stdout.write(_scan_bar(done_count[0], axis_gate_count_arr[0],
                                               axis_pipe_count_arr[0], time.time() - t_start))
                    sys.stdout.flush()

        axis_gate_count = axis_gate_count_arr[0]
        axis_pipe_count = axis_pipe_count_arr[0]

        # Merge results in position order
        for pos in sorted(scan_results.keys()):
            r = scan_results[pos]
            if r["gates"] or r["pipe_circles"]:
                for g in r["gates"]:
                    d = g.to_dict()
                    d["slice_image"] = r["img_fname"]
                    all_gates.append(d)
                if r["pipe_circles"]:
                    all_pipe_detections.append({
                        "axis":        scan_axis,
                        "position_m":  pos,
                        "slice_image": r["img_fname"],
                        "circles":     r["pipe_circles"],
                    })

        sys.stdout.write("\n")
        sys.stdout.flush()
        print(f"[pipeline] ═══ {scan_axis}-axis done — {axis_gate_count} gates found ═══", flush=True)

    elapsed = time.time() - t_start
    print(f"[pipeline] Done — {len(all_gates)} gates total in {elapsed:.0f}s", flush=True)

    # Propagation pass: find missed pipes in adjacent slices
    all_pipe_detections = _propagate_pipe_detections(
        all_pipe_detections, all_gates, pts_z, step_m, thickness_m, run_dir, plan_thumb,
    )

    # Generate plan view image
    plan_fname = _save_plan_image(pts, all_gates, run_dir)

    out_path = run_dir

    cloud_bmin = [float(bounds["xmin"]), float(bounds["ymin"]), float(bounds["zmin"])]
    cloud_bmax = [float(bounds["xmax"]), float(bounds["ymax"]), float(bounds["zmax"])]

    # Prepend _CLOUD_META_ so GateDetector can restore display context
    meta_entry = {
        "gate_id":      "_CLOUD_META_",
        "plan_rotation": round(rot_deg, 2),
        "align_center":  align_center,
        "cloud_bmin":    cloud_bmin,
        "cloud_bmax":    cloud_bmax,
        "plan_image":    plan_fname,
    }
    gates_with_meta = [meta_entry] + all_gates

    result = {
        "cloud_path":      cloud_path,
        "axis":            "BOTH" if len(scan_axes) > 1 else scan_axes[0],
        "align_angle_deg": round(rot_deg, 2),
        "step_m":          step_m,
        "thickness_m":     thickness_m,
        "zmin":            zmin,
        "zmax":            zmax,
        "n_slices":        n_slices_total,
        "n_gates":         len(all_gates),
        "n_pipe_slices":   len(all_pipe_detections),
        "elapsed_s":       round(elapsed, 1),
        "gates":           gates_with_meta,
        "pipe_detections": all_pipe_detections,
    }

    gates_json = out_path / f"{ts}_gates.json"
    with open(gates_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[pipeline] Saved → {gates_json}", flush=True)

    # Also save CSV for quick inspection
    import csv
    gates_csv = out_path / f"{ts}_gates.csv"
    if all_gates:
        cols = ["gate_id", "axis", "position_m", "confidence", "pipe_count",
                "opening_area_m2", "bbox_2d", "slice_image"]
        with open(gates_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for g in all_gates:
                row = {k: g[k] for k in cols}
                row["bbox_2d"] = str(g["bbox_2d"])
                w.writerow(row)
        print(f"[pipeline] Saved → {gates_csv}", flush=True)

    if launch:
        _launch_viewer(run_dir)

    if launch_gd:
        _push_and_launch_gatedetector(gates_json)

    return gates_json


def _launch_viewer(out_dir: Path):
    viewer = Path(__file__).parent / "app.py"
    env = os.environ.copy()
    env["AGATEDETECTOR_RESULTS"] = str(out_dir)
    print(f"[pipeline] Launching Streamlit viewer ...", flush=True)
    subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(viewer),
         "--server.port", "8053", "--server.headless", "false"],
        env=env,
        cwd=str(Path(__file__).parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _kill_port(port: int) -> None:
    """Kill any process listening on the given TCP port (Windows)."""
    try:
        result = subprocess.run(
            ["netstat", "-aon"], capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                pid = line.split()[-1]
                if pid.isdigit() and int(pid) > 0:
                    subprocess.run(["taskkill", "/F", "/PID", pid],
                                   capture_output=True, timeout=5)
                    time.sleep(0.5)
    except Exception:
        pass


def _push_and_launch_gatedetector(gates_json: Path):
    gd_dir = _GATEDETECTOR
    _kill_port(8051)
    print(f"[pipeline] Launching GateDetector with {gates_json.name} ...", flush=True)
    print(f"[pipeline]   -> http://localhost:8051", flush=True)
    subprocess.call(
        [sys.executable, str(gd_dir / "app.py"), str(gates_json)],
        cwd=str(gd_dir),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoGateDetector — headless gate detection")
    parser.add_argument("cloud", help="Path to .npy point cloud")
    parser.add_argument("--axis", default="Z", choices=["Z"],
                        help="Scan axis — Z (Z-pass: XY slices along height, structural tier detection)")
    parser.add_argument("--step", type=float, default=0.1,
                        help="Slice step in metres (default: 0.1)")
    parser.add_argument("--thickness", type=float, default=0.1,
                        help="Slab thickness in metres (default: 0.1)")
    parser.add_argument("--zmin", type=float, default=1.5,
                        help="Min Z to keep (default: 1.5)")
    parser.add_argument("--zmax", type=float, default=15.0,
                        help="Max Z to keep (default: 15.0)")
    parser.add_argument("--out", default="results",
                        help="Output directory (default: results/)")
    parser.add_argument("--no-launch", action="store_true",
                        help="Skip Streamlit launch")
    parser.add_argument("--no-gd", action="store_true",
                        help="Skip pushing results to GateDetector")
    args = parser.parse_args()

    # Resolve out dir relative to this script
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).parent / out_dir

    pts      = load_cloud(args.cloud)
    ts       = time.strftime("%Y%m%dT%H%M%S")
    z_run    = out_dir / ts
    z_run.mkdir(parents=True, exist_ok=True)
    tiers    = run_z_pass(pts, z_run, step_m=args.step, thickness_m=args.thickness)

    # Build per-tier Z spans for gate detection.
    # Each span covers the open space between two consecutive structural beams.
    BEAM_HALF   = 0.40   # half-depth margin to exclude the beam face itself
    GRADE_FLOOR = 3.0    # below this is grade clutter — skip
    MIN_SPAN    = 0.8    # ignore spans narrower than this (noise)

    if tiers:
        tier_zs = sorted(t["z"] for t in tiers)
        spans = []
        spans.append((GRADE_FLOOR, tier_zs[0] - BEAM_HALF))          # below first tier
        for i in range(len(tier_zs) - 1):
            spans.append((tier_zs[i] + BEAM_HALF, tier_zs[i + 1] - BEAM_HALF))
        spans = [(lo, hi) for lo, hi in spans if hi - lo >= MIN_SPAN]
    else:
        spans = [(GRADE_FLOOR, 20.0)]

    print(f"\n[pipeline] ═══ X/Y gate detection — {len(spans)} Z span(s) ═══", flush=True)
    for lo, hi in spans:
        print(f"           Z={lo:.2f}–{hi:.2f} m  ({hi-lo:.2f} m tall)", flush=True)

    # All spans share one run_dir so GateDetector finds all slice PNGs in one place
    gd_ts      = time.strftime("%Y%m%dT%H%M%S")
    gd_run_dir = out_dir / gd_ts
    gd_run_dir.mkdir(parents=True, exist_ok=True)

    span_jsons = []
    for span_zmin, span_zmax in spans:
        print(f"\n[pipeline] ── Span Z={span_zmin:.2f}–{span_zmax:.2f} m ──", flush=True)
        gj = run_pipeline(
            cloud_path=args.cloud,
            axis="both",
            step_m=0.5,
            thickness_m=0.5,
            zmin=span_zmin,
            zmax=span_zmax,
            out_dir=str(out_dir),
            launch=False,
            launch_gd=False,
            pts=pts,
            run_dir=gd_run_dir,
        )
        if gj and gj.exists():
            span_jsons.append(gj)

    # Merge all span results into a single gates.json
    merged_gates = []
    merged_pipes = []
    ref_meta     = None
    for gj in span_jsons:
        raw = json.loads(gj.read_text())
        for g in raw.get("gates", []):
            if g.get("gate_id") == "_CLOUD_META_":
                ref_meta = g
            else:
                merged_gates.append(g)
        merged_pipes.extend(raw.get("pipe_detections", []))

    combined_json = gd_run_dir / f"{gd_ts}_gates.json"
    payload = {
        "cloud_path":      args.cloud,
        "axis":            "BOTH",
        "n_spans":         len(spans),
        "n_gates":         len(merged_gates),
        "gates":           ([ref_meta] if ref_meta else []) + merged_gates,
        "pipe_detections": merged_pipes,
    }
    combined_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[pipeline] Merged {len(merged_gates)} gates from {len(spans)} spans → {combined_json.name}",
          flush=True)

    _push_and_launch_gatedetector(combined_json)
