"""Configuration loader for CarSpeed."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_DEMO_URL = "https://media.roboflow.com/supervision/video-examples/vehicles-2.mp4"


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_source(raw: str) -> Union[int, str]:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    return raw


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
        default_factory=lambda: os.getenv("VEHICLE_MODEL", "yolov8n.pt")
    )
    plate_model: str = field(
        default_factory=lambda: os.getenv(
            "PLATE_MODEL", str(BASE_DIR / "models" / "license_plate_detector.pt")
        )
    )
    imgsz: int = field(default_factory=lambda: max(320, int(os.getenv("IMGSZ", "960"))))
    conf_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.35"))
    )
    plate_conf_threshold: float = field(
        default_factory=lambda: float(os.getenv("PLATE_CONF_THRESHOLD", "0.15"))
    )

    ocr_languages: List[str] = field(
        default_factory=lambda: [
            lang.strip()
            for lang in os.getenv("OCR_LANGUAGES", "en").split(",")
            if lang.strip()
        ]
    )
    use_gpu: str = field(default_factory=lambda: os.getenv("USE_GPU", "auto").lower())
    frame_skip: int = field(
        default_factory=lambda: max(1, int(os.getenv("FRAME_SKIP", "1")))
    )
    process_width: int = field(
        default_factory=lambda: max(320, int(os.getenv("PROCESS_WIDTH", "1280")))
    )

    meters_per_pixel: Optional[float] = field(
        default_factory=lambda: (
            float(os.getenv("METERS_PER_PIXEL", "0"))
            if float(os.getenv("METERS_PER_PIXEL", "0")) > 0
            else None
        )
    )
    calibration_file: Path = field(
        default_factory=lambda: Path(
            os.getenv("CALIBRATION_FILE", str(BASE_DIR / "data" / "calibration.json"))
        )
    )
    line_a: float = field(default_factory=lambda: float(os.getenv("LINE_A", "0.45")))
    line_b: float = field(default_factory=lambda: float(os.getenv("LINE_B", "0.75")))
    line_distance_m: float = field(
        default_factory=lambda: float(os.getenv("LINE_DISTANCE_M", "10.0"))
    )

    max_track_history: int = field(
        default_factory=lambda: max(1, int(os.getenv("MAX_TRACK_HISTORY", "50")))
    )
    plate_retention_seconds: int = field(
        default_factory=lambda: max(0, int(os.getenv("PLATE_RETENTION_SECONDS", "300")))
    )

    plates_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "plates")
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
