"""Configuration loader for CarSpeed plate logger."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from pathlib import Path
from typing import List, Optional, Tuple, Union
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_DEMO_URL = "http://download.openalpr.com/bench/720p.mp4"


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_source(raw: str) -> Union[int, str]:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    return raw


def parse_roi_polygon(raw: Optional[str]) -> List[List[float]]:
    if not raw or not raw.strip():
        return []
    try:
        pts = json.loads(raw)
        if isinstance(pts, list) and len(pts) >= 3:
            return [[float(p[0]), float(p[1])] for p in pts]
    except Exception:
        pass
    return []


def resolve_timezone(tz_name: Optional[str] = None) -> Tuple[tzinfo, str]:
    """Return (tzinfo, human_label) e.g. (ZoneInfo('Asia/Karachi'), 'Asia/Karachi UTC+05:00')."""
    if tz_name and tz_name.strip():
        tz = ZoneInfo(tz_name.strip())
        now = datetime.now(tz)
        name = tz_name.strip()
    else:
        now = datetime.now().astimezone()
        tz = now.tzinfo  # type: ignore[assignment]
        name = getattr(tz, "key", None) or now.tzname() or "Local"

    offset = now.utcoffset()
    if offset is not None:
        total_min = int(offset.total_seconds() // 60)
        sign = "+" if total_min >= 0 else "-"
        hh, mm = divmod(abs(total_min), 60)
        utc_str = f"UTC{sign}{hh:02d}:{mm:02d}"
    else:
        utc_str = "UTC+00:00"
    return tz, f"{name} {utc_str}"


@dataclass
class Config:
    video_source: Union[int, str] = field(
        default_factory=lambda: parse_source(
            os.getenv("SOURCE") or os.getenv("VIDEO_SOURCE") or "demo"
        )
    )
    loop_video: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("LOOP_VIDEO", "true"), True)
    )
    demo_url: str = field(
        default_factory=lambda: os.getenv("DEMO_URL", DEFAULT_DEMO_URL)
    )
    demo_path: Path = field(default_factory=lambda: BASE_DIR / "demo" / "demo.mp4")

    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "5000")))

    vehicle_model: str = field(
        default_factory=lambda: os.getenv("VEHICLE_MODEL", "yolov8m.pt")
    )
    plate_model: str = field(
        default_factory=lambda: os.getenv(
            "PLATE_MODEL", str(BASE_DIR / "models" / "license_plate_detector.pt")
        )
    )
    imgsz: int = field(default_factory=lambda: max(320, int(os.getenv("IMGSZ", "960"))))
    conf_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.4"))
    )
    iou_threshold: float = field(
        default_factory=lambda: float(os.getenv("IOU_THRESHOLD", "0.5"))
    )
    plate_conf_threshold: float = field(
        default_factory=lambda: float(os.getenv("PLATE_CONF_THRESHOLD", "0.15"))
    )
    roi_polygon: List[List[float]] = field(
        default_factory=lambda: parse_roi_polygon(os.getenv("ROI_POLYGON"))
    )

    ocr_languages: List[str] = field(
        default_factory=lambda: [
            lang.strip()
            for lang in os.getenv("OCR_LANGUAGES", "en").split(",")
            if lang.strip()
        ]
    )
    use_gpu: str = field(default_factory=lambda: os.getenv("USE_GPU", "auto").lower())
    process_width: int = field(
        default_factory=lambda: max(320, int(os.getenv("PROCESS_WIDTH", "1280")))
    )

    onedrive_xlsx_path: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.getenv("ONEDRIVE_XLSX_PATH", "").strip())
            if os.getenv("ONEDRIVE_XLSX_PATH", "").strip()
            else None
        )
    )

    timezone: str = field(default_factory=lambda: os.getenv("TIMEZONE", "").strip())
    max_track_history: int = field(
        default_factory=lambda: max(1, int(os.getenv("MAX_TRACK_HISTORY", "50")))
    )
    plate_retention_seconds: int = field(
        default_factory=lambda: max(0, int(os.getenv("PLATE_RETENTION_SECONDS", "300")))
    )

    plates_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "plates")
    log_plates_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "log_plates")
    ocr_model_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "easyocr")

    def resolve_gpu(self) -> bool:
        if self.use_gpu == "true":
            return True
        if self.use_gpu == "false":
            return False
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False
