# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Deterministic multi-view visual audit, exposure-integrity diagnostics, and auto-hotspot diff heatmaps.

NumPy, Pillow and OpenCV. Used by the `visual_audit` tool in studio_mcp.py to fuse
render -> quantitative metrics (PSNR/SSIM/MAE/delta_luma/delta_rgb) -> worst-region diff_heatmap crops
into a single MCP/Pi tool call (Action Fusion + ObservationPack).
"""

import io
import math
import cv2 as cv
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FORMAT_META = {
    "jpeg": ("JPEG", "image/jpeg", ".jpg"),
    "webp": ("WEBP", "image/webp", ".webp"),
    "png": ("PNG", "image/png", ".png"),
}

HOTSPOT_COLORS = [
    (255, 59, 48),  # #1 red
    (255, 204, 0),  # #2 yellow
    (52, 199, 89),  # #3 green
    (90, 200, 250),  # #4 cyan
]


def _font(size: int = 14):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa
        return ImageFont.load_default()


def encode_pil(im: Image.Image, fmt: str = "jpeg", quality: int = 88) -> tuple[bytes, str, str]:
    pil_fmt, mime, ext = FORMAT_META[fmt]
    buf = io.BytesIO()
    if pil_fmt == "JPEG":
        im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True, subsampling=0)
    elif pil_fmt == "WEBP":
        im.convert("RGB").save(buf, format="WEBP", quality=quality, method=4)
    else:
        im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue(), mime, ext


def ssim_block_luma(a: np.ndarray, b: np.ndarray) -> float:
    """16x16 block mean luma SSIM in [0, 1], pure NumPy."""
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    H, W = ya.shape
    bh, bw = H // 16, W // 16
    if bh < 1 or bw < 1:
        mu_x, mu_y = float(ya.mean()), float(yb.mean())
        sx2, sy2 = float(ya.var()), float(yb.var())
        sxy = float(((ya - mu_x) * (yb - mu_y)).mean())
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        return float(
            ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sx2 + sy2 + c2))
        )
    ya = ya[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    yb = yb[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    mu_x = ya.mean(axis=1)
    mu_y = yb.mean(axis=1)
    sx2 = ya.var(axis=1)
    sy2 = yb.var(axis=1)
    sxy = ((ya - mu_x[:, None]) * (yb - mu_y[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sx2 + sy2 + c2)
    return float(np.mean(num / den))


def saturation_delta(pred, ref):
    """ModelKnife convention, mean HSV saturation difference in percentage points."""

    def sat(im):
        return float(np.asarray(im.convert("HSV"))[..., 1].mean()) * (100 / 255)

    return round(sat(pred) - sat(ref), 1)


def edge_overlay(ref, pred):
    """ModelKnife Canny overlay. Real cyan, render amber, overlap white."""

    def edge(im):
        return cv.Canny(cv.GaussianBlur(np.asarray(im.convert("L")), (3, 3), 0), 45, 130) > 0

    a, b = edge(ref), edge(pred)
    rgb = (np.asarray(pred) * 0.38).astype("u1")
    rgb[a & ~b] = (0, 229, 255)
    rgb[b & ~a] = (255, 145, 0)
    rgb[a & b] = 255
    return Image.fromarray(rgb)


def worst_boxes(a, b, size, count):
    """RSI-QA blind_roi.worst_box with rectangular windows and exact non-overlap suppression."""
    w, h = size
    H, W = a.shape[:2]
    mass = np.abs(a - b).sum(2, dtype=np.int64)
    sat = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    scores = sat[h:, w:] + sat[:-h, :-w] - sat[h:, :-w] - sat[:-h, w:]
    result = []
    for _ in range(count):
        y, x = map(int, np.unravel_index(scores.argmax(), scores.shape))
        total = int(scores[y, x])
        if total < 0 or (result and total == 0):
            break
        err = (a[y : y + h, x : x + w] - b[y : y + h, x : x + w]) / 255.0
        mse = float(np.mean(err**2))
        score = total / (255 * 3 * h * w)
        result.append(
            dict(
                bbox_px=[x, y, x + w, y + h],
                bbox_norm=[x / W, y / H, (x + w) / W, (y + h) / H],
                cell_mae=round(score, 6),
                _score=score,
                cell_psnr_db=round(-10 * math.log10(mse), 2) if mse else 99.0,
            )
        )
        scores[max(0, y - h + 1) : y + h, max(0, x - w + 1) : x + w] = -1
    return result


def progress(previous, current):
    """Track identical image regions, not just rank. Two comparisons require three observations."""
    streak = 0
    if previous and previous["t"] == current["t"]:
        x, y, r, b = previous["bbox_px"]
        u, v, w, h = current["bbox_px"]
        area = max(0, min(r, w) - max(x, u)) * max(0, min(b, h) - max(y, v))
        if (
            area >= 0.7 * max((r - x) * (b - y), (w - u) * (h - v))
            and current["cell_mae"] >= previous["cell_mae"]
        ):
            streak = previous["no_gain_rounds"] + 1
    return dict(
        t=current["t"],
        bbox_px=current["bbox_px"],
        cell_mae=current["cell_mae"],
        no_gain_rounds=streak,
        hint="STALL_SWITCH_HOTSPOT" if streak >= 2 and current["cell_mae"] else None,
    )


def compute_view_metrics(
    ref_im: Image.Image,
    pred_im: Image.Image,
    grid=None,
    side=96,
    count=2,
) -> dict[str, Any]:
    """Compute per-view PSNR, gain-normalized PSNR, SSIM, MAE, delta_luma, delta_rgb, and exact sliding hotspots."""
    ref_rgb = ref_im.convert("RGB")
    pred_rgb = pred_im.convert("RGB")
    if pred_rgb.size != ref_rgb.size:
        pred_rgb = pred_rgb.resize(ref_rgb.size, Image.Resampling.LANCZOS)

    a = np.asarray(ref_rgb, dtype=np.float64)
    b = np.asarray(pred_rgb, dtype=np.float64)
    diff_norm = np.abs(a - b) / 255.0
    mae = float(np.mean(diff_norm))
    mse = float(np.mean(((a - b) / 255.0) ** 2))
    psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    ssim = ssim_block_luma(a, b)

    ya = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0
    yb = (0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]) / 255.0
    dluma = float(np.mean(yb - ya))
    drgb = [round(float(np.mean((b[..., c] - a[..., c]) / 255.0)), 4) for c in range(3)]

    denom = float(np.sum(b * b))
    alpha = float(np.clip(np.sum(a * b) / denom, 0.5, 2.0)) if denom > 1e-6 else 1.0
    b_gain = np.clip(b * alpha, 0.0, 255.0)
    mse_g = float(np.mean(((a - b_gain) / 255.0) ** 2))
    psnr_g = 99.0 if mse_g <= 1e-12 else 10.0 * math.log10(1.0 / mse_g)

    w, h = ref_rgb.size
    size = (max(1, round(w / grid[0])), max(1, round(h / grid[1]))) if grid else (min(side, w, h),) * 2
    cells = worst_boxes(a, b, size, max(1, count))
    delta_sat = saturation_delta(pred_rgb, ref_rgb)
    worst = cells[0]

    return {
        "psnr_db": round(psnr, 2),
        "psnr_gain_norm_db": round(psnr_g, 2),
        "ssim": round(ssim, 4),
        "mae": round(mae, 4),
        "delta_luma": round(dluma, 4),
        "delta_rgb": drgb,
        "delta_sat": delta_sat,
        "warnings": ["OVERSATURATED"] if delta_sat > 8 else [],
        "worst_hotspot_bbox_norm": worst["bbox_norm"],
        "worst_hotspot_mae": worst["cell_mae"],
        "_cells": cells,
    }


def select_top_hotspots(view_records: list[dict[str, Any]], top_k: int = 2) -> list[dict[str, Any]]:
    """Select top-K highest-MAE regional hotspots across all audited views after suppressing overlaps."""
    if top_k <= 0 or not view_records:
        return []
    candidates = []
    for rec in view_records:
        for cell in rec.get("_cells") or []:
            candidates.append(
                {
                    "t": rec["t"],
                    "orig_name": rec.get("orig_name") or f"t={rec['t']:g}",
                    "bbox_norm": cell["bbox_norm"],
                    "bbox_px": cell["bbox_px"],
                    "_score": cell["_score"],
                    "cell_mae": cell["cell_mae"],
                    "crop_psnr_db": cell["cell_psnr_db"],
                    "view_psnr_db": rec["psnr_db"],
                }
            )
    candidates.sort(key=lambda x: x["_score"], reverse=True)

    picked = [item for item in candidates if item["_score"] > 0][:top_k]
    for idx, item in enumerate(picked, start=1):
        item["rank"] = idx
        item.pop("_score")
    return picked


def _heatmap_rgb(diff_norm_hwc: np.ndarray, gain: float = 3.0) -> Image.Image:
    """Convert normalized absolute RGB error [H, W, 3] in [0, 1] into a crisp false-color heatmap."""
    err = np.clip(np.mean(diff_norm_hwc, axis=-1) * gain, 0.0, 1.0)
    # 4-stop perceptual palette: navy (0) -> cyan (0.33) -> yellow (0.67) -> red (1.0)
    r = np.clip(
        np.where(err < 0.33, 18 + err * 120, np.where(err < 0.67, 58 + (err - 0.33) * 580, 255)), 0, 255
    )
    g = np.clip(
        np.where(
            err < 0.33,
            24 + err * 560,
            np.where(err < 0.67, 210 + (err - 0.33) * 120, 250 - (err - 0.67) * 650),
        ),
        0,
        255,
    )
    b = np.clip(
        np.where(err < 0.33, 64 + err * 480, np.where(err < 0.67, 224 - (err - 0.33) * 620, 18)), 0, 255
    )
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb)


def render_hotspot_card(
    hotspot: dict[str, Any],
    pred_im: Image.Image,
    ref_im: Image.Image,
    max_side: int = 1080,
    fmt: str = "jpeg",
    quality: int = 88,
) -> tuple[bytes, str, str, list[int]]:
    """Render a 4-panel [Render | Ref | Diff x3 | Canny] diagnostic image."""
    ref_rgb = ref_im.convert("RGB")
    pred_rgb = pred_im.convert("RGB")
    if pred_rgb.size != ref_rgb.size:
        pred_rgb = pred_rgb.resize(ref_rgb.size, Image.Resampling.LANCZOS)
    px = hotspot["local_bbox_px"]
    crop_p, crop_r = pred_rgb.crop(px), ref_rgb.crop(px)
    cw, ch = crop_p.size
    gap, header_h, sub_h = 6, 26, 20
    pw = min(264, (max_side - 3 * gap) // 4)
    ph = min(480, max(60, round(ch * pw / cw)))
    crop_p_rs = crop_p.resize((pw, ph), Image.Resampling.BICUBIC)
    crop_r_rs = crop_r.resize((pw, ph), Image.Resampling.BICUBIC)
    diff = np.abs(np.asarray(crop_p, dtype=float) - np.asarray(crop_r, dtype=float)) / 255.0
    heat_im = _heatmap_rgb(diff).resize((pw, ph), Image.Resampling.BICUBIC)
    overlay = edge_overlay(crop_r, crop_p).resize((pw, ph), Image.Resampling.NEAREST)
    total_w = pw * 4 + gap * 3
    total_h = header_h + sub_h + ph
    card = Image.new("RGB", (total_w, total_h), (20, 22, 26))
    dr = ImageDraw.Draw(card)
    f_head = _font(14)
    f_sub = _font(12)

    rank = hotspot["rank"]
    badge_col = HOTSPOT_COLORS[(rank - 1) % len(HOTSPOT_COLORS)]
    dr.rectangle([0, 0, total_w - 1, header_h - 1], fill=(32, 35, 42))
    dr.rectangle([0, 0, 6, header_h - 1], fill=badge_col)
    title = (
        f"Hotspot #{rank} | t={hotspot['t']:g} ({hotspot['orig_name']}) | "
        f"px={hotspot['bbox_px']} | MAE={hotspot['cell_mae']:.4f} | PSNR={hotspot['crop_psnr_db']}dB"
        f" | dS={hotspot['delta_sat']:+.1f}pp" + ("  OVERSATURATED" if hotspot["warnings"] else "")
    )
    dr.text((12, 5), title, fill=(242, 245, 250), font=f_head)

    labels = ["Render", "Reference", "Absolute error x3", "Canny: ref cyan / render amber"]
    for idx, (panel, lab) in enumerate(zip([crop_p_rs, crop_r_rs, heat_im, overlay], labels)):
        x = idx * (pw + gap)
        dr.rectangle([x, header_h, x + pw - 1, header_h + sub_h - 1], fill=(26, 29, 35))
        dr.text((x + 6, header_h + 3), lab, fill=(205, 212, 224), font=f_sub)
        card.paste(panel, (x, header_h + sub_h))

    raw, mime, ext = encode_pil(card, fmt=fmt, quality=quality)
    return raw, mime, ext, [total_w, total_h]


def render_overview_sheet(
    pairs: list[tuple[dict[str, Any], Image.Image, Image.Image]],
    hotspots: list[dict[str, Any]],
    max_w: int = 1440,
    fmt: str = "jpeg",
    quality: int = 88,
) -> tuple[bytes, str, str, list[int]]:
    """Render a paired [Render | Real Ref] multi-view audit sheet with top-K hotspot boxes highlighted."""
    n = len(pairs)
    pair_cols = 1 if n <= 2 else 2
    pair_rows = math.ceil(n / pair_cols)
    outer_gap = 8
    inner_gap = 2
    header_h = 24
    tile_w = (max_w - (pair_cols - 1) * outer_gap - pair_cols * inner_gap) // (pair_cols * 2)
    tile_w = max(120, min(360, tile_w))
    ref0 = pairs[0][2]
    aspect = ref0.height / max(1, ref0.width)
    tile_h = min(520, max(80, int(round(tile_w * aspect))))

    cell_w = tile_w * 2 + inner_gap
    cell_h = header_h + tile_h
    W = pair_cols * cell_w + (pair_cols - 1) * outer_gap
    H = pair_rows * cell_h + (pair_rows - 1) * outer_gap
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    font = _font(13)

    hs_by_t: dict[float, list[dict[str, Any]]] = {}
    for h in hotspots:
        hs_by_t.setdefault(h["t"], []).append(h)

    for idx, (rec, pred_im, ref_im) in enumerate(pairs):
        r, c = divmod(idx, pair_cols)
        x0 = c * (cell_w + outer_gap)
        y0 = r * (cell_h + outer_gap)
        dr.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(30, 34, 42))
        lab = (
            f"t={rec['t']:g} [Render | Ref]  PSNR {rec['psnr_db']}dB  "
            f"SSIM {rec['ssim']:.3f}  MAE {rec['mae']:.4f}  dL {rec['delta_luma']:+.3f}"
        )
        dr.text((x0 + 6, y0 + 4), lab, fill=(240, 244, 250), font=font)

        p_rs = pred_im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r_rs = ref_im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(p_rs, (x0, y0 + header_h))
        canvas.paste(r_rs, (x0 + tile_w + inner_gap, y0 + header_h))

        # Overlay top-K hotspot rectangles directly on both Render and Ref tiles
        for h in hs_by_t.get(rec["t"], []):
            col = HOTSPOT_COLORS[(h["rank"] - 1) % len(HOTSPOT_COLORS)]
            bx0, by0, bx1, by1 = h["local_bbox_norm"]
            for ox in (x0, x0 + tile_w + inner_gap):
                rx0 = ox + int(round(bx0 * tile_w))
                ry0 = y0 + header_h + int(round(by0 * tile_h))
                rx1 = ox + int(round(bx1 * tile_w))
                ry1 = y0 + header_h + int(round(by1 * tile_h))
                dr.rectangle([rx0, ry0, rx1, ry1], outline=col, width=2)
                dr.rectangle([rx0, ry0, rx0 + 22, ry0 + 15], fill=col)
                dr.text((rx0 + 3, ry0 + 1), f"#{h['rank']}", fill=(15, 15, 15), font=_font(11))

    raw, mime, ext = encode_pil(canvas, fmt=fmt, quality=quality)
    return raw, mime, ext, [W, H]


def build_exposure_guidance(
    mean_dluma: float,
    mean_drgb: list[float],
    exposure_audit: dict[str, Any] | None,
    regional=False,
) -> dict[str, Any]:
    """Produce global-only lighting/exposure guidance and surface any per-view exposure animation warning."""
    out = dict(exposure_audit or {})
    notes = []
    if out.get("exposure_animated"):
        notes.append(
            "EXPOSURE_ANIMATED_WARNING: view_settings.exposure has animation keyframes. "
            "Use a SINGLE fixed global exposure across all cameras to prevent per-view overfitting."
        )
    if regional:
        out["guidance"] = notes + ["ROI only. Check full views before changing global lighting or exposure."]
        return out
    if abs(mean_dluma) > 0.02:
        direction = "too bright" if mean_dluma > 0 else "too dark"
        action = "decrease" if mean_dluma > 0 else "increase"
        notes.append(
            f"Global render is {direction} (mean delta_luma={mean_dluma:+.4f}); "
            f"{action} global view_settings.exposure or physical light energy uniformly."
        )
    max_tint = max(
        abs(mean_drgb[0] - mean_drgb[1]), abs(mean_drgb[1] - mean_drgb[2]), abs(mean_drgb[0] - mean_drgb[2])
    )
    if max_tint > 0.02:
        notes.append(
            f"Noticeable color tint (mean delta_rgb={mean_drgb}); rebalance sky/interior light white point."
        )
    out["guidance"] = notes or [
        "Global exposure and color balance are within tight tolerance (|delta_luma| <= 0.02)."
    ]
    return out
