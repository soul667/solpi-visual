#!/usr/bin/env python3
"""Deterministic, read-only source crop, interpolation, and paired comparison. No model calls."""
import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import stat
import tempfile
from PIL import Image, ImageChops, ImageDraw, ImageOps

VERSION = "magnify-v2"
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 3_750_000
ALLOWED_INPUT_FORMATS = ["PNG", "JPEG", "WEBP"]
FORMAT_META = {
    "png": ("PNG", "image/png", ".png"),
    "jpeg": ("JPEG", "image/jpeg", ".jpg"),
    "webp": ("WEBP", "image/webp", ".webp"),
}


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_source(path: pathlib.Path) -> bytes:
    if not path.is_file():
        raise ValueError("source must be a regular file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("source must be a regular file")
        if info.st_size > MAX_SOURCE_BYTES:
            raise ValueError("source exceeds 64 MiB")
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds 64 MiB")
    return raw


def encode_image(im: Image.Image, fmt: str, quality: int) -> tuple[bytes, str, str]:
    pil_fmt, mime, ext = FORMAT_META[fmt]
    out = io.BytesIO()
    if pil_fmt == "JPEG":
        rgb = im.convert("RGB")
        rgb.save(out, format=pil_fmt, quality=quality, optimize=True)
    elif pil_fmt == "WEBP":
        im.save(out, format=pil_fmt, quality=quality, method=4)
    else:
        im.save(out, format=pil_fmt)
    data = out.getvalue()
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError(
            f"output {pil_fmt} exceeds {MAX_OUTPUT_BYTES} bytes ({len(data)}); reduce bbox, scale, or use jpeg/webp"
        )
    return data, mime, ext


def resolve_bbox(raw_bbox: list[float], w: int, h: int, bbox_mode: str) -> list[int]:
    x0, y0, x1, y1 = raw_bbox
    if bbox_mode == "normalized":
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(
                "normalized bbox must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1; no silent clamping"
            )
        px = [
            int(math.floor(x0 * w)),
            int(math.floor(y0 * h)),
            int(math.ceil(x1 * w)),
            int(math.ceil(y1 * h)),
        ]
        px[2] = min(w, max(px[0] + 1, px[2]))
        px[3] = min(h, max(px[1] + 1, px[3]))
        return px
    if any(not float(v).is_integer() for v in raw_bbox):
        raise ValueError("pixel bbox coordinates must be integers")
    px = [int(x0), int(y0), int(x1), int(y1)]
    if not (0 <= px[0] < px[2] <= w and 0 <= px[1] < px[3] <= h):
        raise ValueError("bbox must be nonempty and inside displayed image; no silent clamping")
    return px


def extract(
    path: str,
    raw_bbox: list[float],
    bbox_mode: str,
    scale: float,
    method: str,
    max_side: int,
    out_format: str,
    quality: int,
) -> tuple[Image.Image, bytes, dict]:
    p = pathlib.Path(path).resolve(strict=True)
    raw = read_source(p)
    with Image.open(io.BytesIO(raw), formats=ALLOWED_INPUT_FORMATS) as opened:
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Use a single existing frame, not an animation")
        if opened.width * opened.height > 32_000_000:
            raise ValueError("source exceeds 32 million pixels")
        orientation = opened.getexif().get(274, 1)
        im = ImageOps.exif_transpose(opened)
        im.load()
        if im.mode not in ("RGB", "RGBA", "L", "LA"):
            raise ValueError("Use an existing RGB/RGBA/L/LA PNG/JPEG/WebP frame")
        w, h = im.size
        px_bbox = resolve_bbox(raw_bbox, w, h, bbox_mode)
        x0, y0, x1, y1 = px_bbox
        ow, oh = round((x1 - x0) * scale), round((y1 - y0) * scale)
        if ow < 1 or oh < 1 or max(ow, oh) > max_side or ow * oh > 8_000_000:
            raise ValueError("output exceeds max-side/8MP or is empty; reduce bbox or scale")
        crop = im.crop(tuple(px_bbox))
        if crop.size != (ow, oh):
            crop = crop.resize((ow, oh), resample=getattr(Image.Resampling, method.upper()))
        data, mime, ext = encode_image(crop, out_format, quality)
    meta = dict(
        source_path=str(p),
        source_sha256=digest(raw),
        source_bytes=len(raw),
        source_size=[w, h],
        exif_orientation=orientation,
        coordinate_space="EXIF-oriented displayed pixel edges; origin top-left; bbox right/bottom exclusive",
        bbox_mode=bbox_mode,
        bbox=px_bbox,
        requested_bbox=list(raw_bbox),
        requested_scale=scale,
        max_side=max_side,
        actual_scale=[ow / (x1 - x0), oh / (y1 - y0)],
        output_size=[ow, oh],
        interpolation=method,
        output_format=out_format,
        mime_type=mime,
        output_ext=ext,
        output_sha256=digest(data),
        mapping="original_x=x0+crop_x/actual_scale_x; original_y=y0+crop_y/actual_scale_y; pixel-edge coordinates",
        source_unchanged=read_source(p) == raw,
    )
    return crop, data, meta


def make_side_by_side(
    crop_im: Image.Image, ref_im: Image.Image, max_side: int, out_format: str, quality: int
) -> tuple[bytes, dict]:
    left = crop_im.convert("RGB")
    right = ref_im.convert("RGB")
    target_h = max(left.height, right.height)
    if left.height != target_h:
        left = left.resize((max(1, round(left.width * target_h / left.height)), target_h), Image.Resampling.BICUBIC)
    if right.height != target_h:
        right = right.resize((max(1, round(right.width * target_h / right.height)), target_h), Image.Resampling.BICUBIC)
    gap = 4
    header_h = 20
    total_w = left.width + gap + right.width
    total_h = target_h + header_h
    if max(total_w, total_h) > max_side:
        ratio = max_side / max(total_w, total_h)
        new_h = max(1, round(target_h * ratio))
        left = left.resize((max(1, round(left.width * ratio)), new_h), Image.Resampling.BICUBIC)
        right = right.resize((max(1, round(right.width * ratio)), new_h), Image.Resampling.BICUBIC)
        total_w = left.width + gap + right.width
        total_h = new_h + header_h
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), "RENDER / IMAGE", fill=(235, 235, 240))
    draw.text((left.width + gap + 6, 4), "REFERENCE", fill=(140, 230, 180))
    canvas.paste(left, (0, header_h))
    canvas.paste(right, (left.width + gap, header_h))
    data, mime, ext = encode_image(canvas, out_format, quality)
    meta = dict(
        kind="side_by_side",
        output_size=[canvas.width, canvas.height],
        output_format=out_format,
        mime_type=mime,
        output_ext=ext,
        output_sha256=digest(data),
    )
    return data, meta


def make_diff_heatmap(
    crop_im: Image.Image, ref_im: Image.Image, out_format: str, quality: int
) -> tuple[bytes, dict]:
    left = crop_im.convert("RGB")
    right = ref_im.convert("RGB")
    if right.size != left.size:
        right = right.resize(left.size, Image.Resampling.BICUBIC)
    diff = ImageChops.difference(left, right)
    gray = diff.convert("L")
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    n = max(1, len(pixels))
    mae = sum(pixels) / (255.0 * n)
    mse = sum((p / 255.0) ** 2 for p in pixels) / n
    psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    # Deterministic inferno-like LUT: black -> purple -> orange -> yellow
    heat = Image.new("RGB", gray.size)
    heat_data = []
    for v in pixels:
        t = min(1.0, (v / 255.0) * 2.5)
        if t < 0.33:
            u = t / 0.33
            r, g, b = int(120 * u), int(15 * u), int(160 * u)
        elif t < 0.66:
            u = (t - 0.33) / 0.33
            r, g, b = int(120 + 135 * u), int(15 + 125 * u), int(160 * (1 - u))
        else:
            u = (t - 0.66) / 0.34
            r, g, b = 255, int(140 + 115 * u), int(180 * u)
        heat_data.append((r, g, b))
    heat.putdata(heat_data)
    data, mime, ext = encode_image(heat, out_format, quality)
    meta = dict(
        kind="diff_heatmap",
        output_size=[heat.width, heat.height],
        output_format=out_format,
        mime_type=mime,
        output_ext=ext,
        output_sha256=digest(data),
        metrics=dict(
            mae_norm=round(mae, 5),
            psnr_db=round(psnr, 2),
        ),
    )
    return data, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--bbox-mode", choices=["pixel", "normalized"], default="pixel")
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--interpolation", choices=["nearest", "bilinear", "bicubic", "lanczos"], default="bicubic")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--format", choices=["png", "jpeg", "webp"], default="png")
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--compare-mode", choices=["separate", "side_by_side", "diff_heatmap"], default="separate")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--reference-bbox", nargs=4, type=float)
    a = ap.parse_args()

    if not 1 <= a.max_side <= 4096:
        ap.error("max-side must be between 1 and 4096")
    if not 1 <= a.quality <= 100:
        ap.error("quality must be between 1 and 100")
    if not math.isfinite(a.scale) or not 1 <= a.scale <= 8:
        ap.error("scale must be finite and between 1 and 8")
    if bool(a.reference) != bool(a.reference_bbox):
        ap.error("--reference and --reference-bbox must be supplied together; do not assume identical framing")
    if a.compare_mode != "separate" and not a.reference:
        ap.error("--compare-mode side_by_side/diff_heatmap requires --reference and --reference-bbox")

    assets: dict[str, tuple[bytes, dict]] = {}
    crop_im, crop_bytes, crop_meta = extract(
        a.image, a.bbox, a.bbox_mode, a.scale, a.interpolation, a.max_side, a.format, a.quality
    )
    ref_im = None
    ref_meta = None
    if a.reference and a.reference_bbox:
        ref_im, ref_bytes, ref_meta = extract(
            a.reference, a.reference_bbox, a.bbox_mode, a.scale, a.interpolation, a.max_side, a.format, a.quality
        )

    if a.compare_mode == "separate":
        assets["crop"] = (crop_bytes, crop_meta)
        if ref_im is not None and ref_meta is not None:
            assets["reference_crop"] = (ref_bytes, ref_meta)
    elif a.compare_mode == "side_by_side":
        assert ref_im is not None and ref_meta is not None
        sbs_bytes, sbs_meta = make_side_by_side(crop_im, ref_im, a.max_side, a.format, a.quality)
        sbs_meta["source_crop"] = {k: crop_meta[k] for k in ("source_path", "source_sha256", "bbox", "actual_scale")}
        sbs_meta["source_reference"] = {k: ref_meta[k] for k in ("source_path", "source_sha256", "bbox", "actual_scale")}
        assets["side_by_side"] = (sbs_bytes, sbs_meta)
    elif a.compare_mode == "diff_heatmap":
        assert ref_im is not None and ref_meta is not None
        sbs_bytes, sbs_meta = make_side_by_side(crop_im, ref_im, a.max_side, a.format, a.quality)
        diff_bytes, diff_meta = make_diff_heatmap(crop_im, ref_im, a.format, a.quality)
        diff_meta["source_crop"] = {k: crop_meta[k] for k in ("source_path", "source_sha256", "bbox")}
        diff_meta["source_reference"] = {k: ref_meta[k] for k in ("source_path", "source_sha256", "bbox")}
        assets["side_by_side"] = (sbs_bytes, sbs_meta)
        assets["diff_heatmap"] = (diff_bytes, diff_meta)

    identity = dict(
        version=VERSION,
        tool_sha256=digest(pathlib.Path(__file__).read_bytes()),
        compare_mode=a.compare_mode,
        images={k: v[1] for k, v in assets.items()},
    )
    key = digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
    root = pathlib.Path(a.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / key

    receipt = dict(
        identity,
        artifact_id=key,
        global_image_unchanged=True,
        evaluation_unchanged=True,
        synthetic_content=False,
        creates_new_detail=False,
        images={
            k: dict(v[1], output_path=str(target / (k + v[1]["output_ext"])))
            for k, v in assets.items()
        },
    )
    encoded = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()

    def verify_existing() -> None:
        if (target / "RECEIPT.json").read_bytes() != encoded or any(
            digest((target / (k + v[1]["output_ext"])).read_bytes()) != v[1]["output_sha256"]
            for k, v in assets.items()
        ):
            raise ValueError("Existing artifact differs; refusing overwrite")

    if target.exists():
        verify_existing()
        cached = True
    else:
        temp = pathlib.Path(tempfile.mkdtemp(prefix=".magnify-", dir=root))
        try:
            for k, v in assets.items():
                (temp / (k + v[1]["output_ext"])).write_bytes(v[0])
            (temp / "RECEIPT.json").write_bytes(encoded)
            try:
                os.rename(temp, target)
                cached = False
            except OSError:
                if not target.is_dir():
                    raise
                verify_existing()
                cached = True
        finally:
            if temp.exists():
                for child in temp.iterdir():
                    child.unlink()
                temp.rmdir()

    summary_keys = (
        "output_path",
        "source_sha256",
        "bbox",
        "actual_scale",
        "output_size",
        "coordinate_space",
        "mime_type",
        "metrics",
    )
    print(
        json.dumps(
            dict(
                artifact_id=key,
                receipt=str(target / "RECEIPT.json"),
                cached=cached,
                compare_mode=a.compare_mode,
                images={
                    k: {f: v for f, v in m.items() if f in summary_keys}
                    for k, m in receipt["images"].items()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
