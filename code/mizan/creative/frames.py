"""Video frame extraction, contact sheets, and image resizing for Mizan Creative Intelligence."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mizan.config import get_settings, resolve_dataset_dir

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_frames_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the root directory for extracted frame and contact-sheet caches."""
    base = Path(cache_dir) if cache_dir is not None else get_settings().cache_dir
    out = base / "frames"
    out.mkdir(parents=True, exist_ok=True)
    return out


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_media_paths(raw_media_path: str | None) -> list[str]:
    """Split newline-separated media_path values from ads.sqlite into clean relative paths."""
    if not raw_media_path:
        return []
    return [line.strip() for line in raw_media_path.splitlines() if line.strip()]


def is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def discover_unique_media(dataset_dir: str | Path | None = None) -> dict[str, list[Path]]:
    """Scan dataset/media and group all media files by their SHA-256 digest."""
    ds = resolve_dataset_dir(dataset_dir)
    media_root = ds / "media"
    if not media_root.exists():
        return {}
    by_sha: dict[str, list[Path]] = {}
    for p in sorted(media_root.rglob("*")):
        if p.is_file() and (is_video_path(p) or is_image_path(p)):
            digest = sha256_file(p)
            by_sha.setdefault(digest, []).append(p)
    return by_sha


def format_ms_label(ms: int) -> str:
    """Format milliseconds as MM:SS (or MM:SS.d) plus exact ms for VLM tile headers."""
    total_tenths = round(ms / 100.0)
    secs_tenths = total_tenths % 600
    mins = total_tenths // 600
    secs = secs_tenths // 10
    tenths = secs_tenths % 10
    if tenths:
        return f"{mins:02d}:{secs:02d}.{tenths} ({ms}ms)"
    return f"{mins:02d}:{secs:02d} ({ms}ms)"


def _load_font(size: int = 20) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _annotate_frame_banner(img: Image.Image, label: str) -> Image.Image:
    """Prepend a dark high-contrast timestamp banner above `img`."""
    banner_h = 34
    canvas = Image.new("RGB", (img.width, img.height + banner_h), (17, 24, 39))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(size=18)
    draw.text((8, 7), label, fill=(255, 255, 255), font=font)
    return canvas


def resize_image(
    path: str | Path,
    max_side: int = 1024,
    out_dir: Path | None = None,
    sha256: str | None = None,
) -> Path:
    """Resize an image so its longest side <= `max_side`, saving as RGB JPEG in cache."""
    src = Path(path)
    digest = sha256 or sha256_file(src)
    target_dir = out_dir or get_frames_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{digest[:16]}_{max_side}.jpg"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            im = im.resize(new_size, Image.Resampling.LANCZOS)
        im.save(out_path, format="JPEG", quality=90)
    return out_path


def _sample_video_timestamps(
    duration_ms: float,
    start_ms: int,
    end_ms: int,
    interval_ms: int,
    max_frames: int,
) -> list[int]:
    """Compute sorted unique millisecond timestamps to sample inside [start_ms, end_ms]."""
    safe_end = min(end_ms, max(0, int(duration_ms) - 40))
    safe_start = max(0, min(start_ms, safe_end))
    if safe_end <= safe_start:
        return [safe_start]

    span = safe_end - safe_start
    count_at_interval = (span // interval_ms) + 1
    if count_at_interval <= max_frames:
        timestamps = [safe_start + i * interval_ms for i in range(count_at_interval)]
        # Include final timestamp if meaningful tail remains (>350ms) and within cap.
        if (safe_end - timestamps[-1]) >= 350 and len(timestamps) < max_frames:
            timestamps.append(safe_end)
        return timestamps

    # Evenly sample `max_frames` across [safe_start, safe_end].
    if max_frames <= 1:
        return [safe_start]
    step = span / float(max_frames - 1)
    seen: set[int] = set()
    timestamps = []
    for i in range(max_frames):
        ts = round(safe_start + i * step)
        if ts not in seen:
            seen.add(ts)
            timestamps.append(ts)
    return timestamps


def _extract_frames_at_timestamps(
    video_path: Path,
    timestamps_ms: list[int],
    out_dir: Path,
    max_tile_side: int = 512,
    add_banner: bool = False,
) -> tuple[float, list[tuple[int, Path]]]:
    """Read exact frames sequentially from `video_path` and save as JPEGs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or total_frames <= 0:
            raise RuntimeError(f"Invalid video stream metadata for {video_path}: fps={fps}, frames={total_frames}")
        duration_ms = (total_frames / fps) * 1000.0

        target_indices: list[tuple[int, int]] = []
        seen_idx: set[int] = set()
        for ts in timestamps_ms:
            idx = min(total_frames - 1, max(0, round((ts / 1000.0) * fps)))
            if idx not in seen_idx:
                seen_idx.add(idx)
                actual_ms = round((idx / fps) * 1000.0)
                target_indices.append((idx, actual_ms))
        target_indices.sort(key=lambda x: x[0])

        out_dir.mkdir(parents=True, exist_ok=True)
        extracted: list[tuple[int, Path]] = []
        wanted = {idx: actual_ms for idx, actual_ms in target_indices}
        max_wanted_idx = target_indices[-1][0]

        for cur_idx in range(max_wanted_idx + 1):
            if cur_idx in wanted:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                actual_ms = wanted[cur_idx]
                out_file = out_dir / f"frame_{len(extracted):03d}_{actual_ms}ms.jpg"
                if not (out_file.exists() and out_file.stat().st_size > 0):
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    w, h = pil_img.size
                    if max(w, h) > max_tile_side:
                        scale = max_tile_side / float(max(w, h))
                        pil_img = pil_img.resize(
                            (max(1, round(w * scale)), max(1, round(h * scale))),
                            Image.Resampling.LANCZOS,
                        )
                    if add_banner:
                        pil_img = _annotate_frame_banner(pil_img, format_ms_label(actual_ms))
                    pil_img.save(out_file, format="JPEG", quality=90)
                extracted.append((actual_ms, out_file))
            else:
                if not cap.grab():
                    break
        return duration_ms, extracted
    finally:
        cap.release()


def extract_video_frames(
    path: str | Path,
    interval_ms: int = 1000,
    max_frames: int = 40,
    out_dir: Path | None = None,
    sha256: str | None = None,
) -> tuple[float, list[tuple[int, Path]]]:
    """Extract up to `max_frames` frames every `interval_ms` (evenly spaced if longer)."""
    src = Path(path)
    digest = sha256 or sha256_file(src)
    base_dir = out_dir or get_frames_cache_dir()
    frames_dir = base_dir / f"{digest[:16]}_frames_i{interval_ms}_m{max_frames}"

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0 or total_frames <= 0:
        raise RuntimeError(f"Invalid video metadata for {src}")
    duration_ms = (total_frames / fps) * 1000.0

    timestamps = _sample_video_timestamps(
        duration_ms=duration_ms,
        start_ms=0,
        end_ms=int(duration_ms),
        interval_ms=interval_ms,
        max_frames=max_frames,
    )
    return _extract_frames_at_timestamps(
        video_path=src,
        timestamps_ms=timestamps,
        out_dir=frames_dir,
        max_tile_side=512,
        add_banner=False,
    )


def build_contact_sheets(
    frames: list[tuple[int, Path]],
    sha256: str,
    per_sheet: int = 8,
    out_dir: Path | None = None,
) -> list[Path]:
    """Build contact sheets of up to `per_sheet` frames each with visible timestamp labels."""
    if not frames:
        return []
    base_dir = out_dir or get_frames_cache_dir()
    ts_sig = ",".join(str(ts) for ts, _ in frames)
    param_tag = hashlib.sha256(f"{per_sheet}:{ts_sig}".encode("utf-8")).hexdigest()[:8]
    sheets_dir = base_dir / f"{sha256[:16]}_sheets_p{per_sheet}_{param_tag}"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    sheet_paths: list[Path] = []
    font = _load_font(size=18)
    banner_h = 34
    pad = 8
    tile_max_w = 360
    tile_max_h = 460

    with Image.open(frames[0][1]) as sample_img:
        sw, sh = sample_img.size
    scale = min(tile_max_w / float(sw), tile_max_h / float(sh), 1.0)
    cell_w = max(180, round(sw * scale))
    cell_h = max(120, round(sh * scale))

    for sheet_idx in range(0, len(frames), per_sheet):
        chunk = frames[sheet_idx : sheet_idx + per_sheet]
        sheet_num = (sheet_idx // per_sheet) + 1
        out_path = sheets_dir / f"sheet_{sheet_num:02d}.jpg"
        if out_path.exists() and out_path.stat().st_size > 0:
            sheet_paths.append(out_path)
            continue

        cols = min(4, len(chunk))
        rows = math.ceil(len(chunk) / cols)
        canvas_w = pad + cols * (cell_w + pad)
        canvas_h = pad + rows * (cell_h + banner_h + pad)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (31, 41, 55))
        draw = ImageDraw.Draw(canvas)

        for idx, (ts_ms, frame_path) in enumerate(chunk):
            r = idx // cols
            c = idx % cols
            x = pad + c * (cell_w + pad)
            y = pad + r * (cell_h + banner_h + pad)

            draw.rectangle([x, y, x + cell_w - 1, y + banner_h - 1], fill=(17, 24, 39))
            label = f"#{sheet_idx + idx + 1} {format_ms_label(ts_ms)}"
            draw.text((x + 8, y + 7), label, fill=(255, 255, 255), font=font)

            with Image.open(frame_path) as tile:
                if tile.mode != "RGB":
                    tile = tile.convert("RGB")
                if tile.size != (cell_w, cell_h):
                    tile = tile.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x, y + banner_h))

        canvas.save(out_path, format="JPEG", quality=90)
        sheet_paths.append(out_path)

    return sheet_paths


def window_frames(
    path: str | Path,
    start_ms: int,
    end_ms: int,
    max_frames: int = 12,
    out_dir: Path | None = None,
) -> list[Path]:
    """Extract timestamp-labeled frames for `[start_ms, end_ms]` from a video (or resized image)."""
    if start_ms < 0 or end_ms < start_ms:
        raise ValueError(f"Invalid frame window [{start_ms}, {end_ms}]")
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {src}")

    digest = sha256_file(src)
    base_dir = out_dir or get_frames_cache_dir()

    if is_image_path(src):
        return [resize_image(src, max_side=1024, out_dir=base_dir, sha256=digest)]

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0 or total_frames <= 0:
        raise RuntimeError(f"Invalid video metadata for {src}")
    duration_ms = (total_frames / fps) * 1000.0

    span = end_ms - start_ms
    interval_ms = 500 if span <= 4000 else 1000
    timestamps = _sample_video_timestamps(
        duration_ms=duration_ms,
        start_ms=start_ms,
        end_ms=end_ms,
        interval_ms=interval_ms,
        max_frames=max_frames,
    )
    win_dir = base_dir / f"{digest[:16]}_win_{start_ms}_{end_ms}_i{interval_ms}_m{max_frames}"
    _, extracted = _extract_frames_at_timestamps(
        video_path=src,
        timestamps_ms=timestamps,
        out_dir=win_dir,
        max_tile_side=640,
        add_banner=True,
    )
    return [p for _, p in extracted]


def prepare_asset_visuals(
    path: str | Path,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare visual inputs (resized image or contact sheets) for a media asset."""
    src = Path(path)
    digest = sha256_file(src)
    base_dir = out_dir or get_frames_cache_dir()

    if is_image_path(src):
        resized = resize_image(src, max_side=1024, out_dir=base_dir, sha256=digest)
        return {
            "sha256": digest,
            "media_type": "image",
            "visual_paths": [resized],
            "duration_ms": 0,
            "timestamps_ms": [0],
        }

    if is_video_path(src):
        duration_ms, frames = extract_video_frames(src, interval_ms=1000, max_frames=40, out_dir=base_dir, sha256=digest)
        sheets = build_contact_sheets(frames, sha256=digest, per_sheet=8, out_dir=base_dir)
        return {
            "sha256": digest,
            "media_type": "video",
            "visual_paths": sheets,
            "duration_ms": round(duration_ms),
            "timestamps_ms": [ts for ts, _ in frames],
        }

    raise ValueError(f"Unsupported media file type: {src}")
