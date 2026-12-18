"""Speed estimation: 1.5s box-center window + median-7 + two-line exact override."""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Approximate real-world vehicle diagonal lengths (meters)
VEHICLE_DIAGONAL_M = {
    "car": 4.5,
    "motorcycle": 2.2,
    "bike": 2.2,
    "bus": 12.0,
    "truck": 9.0,
}


@dataclass
class SpeedReading:
    speed_kmh: Optional[float]  # None while "measuring"
    is_exact: bool  # True when calibrated two-line crossing was measured
    display: str


@dataclass
class CalibrationData:
    line_a: float = 0.45
    line_b: float = 0.75
    line_distance_m: float = 10.0
    meters_per_pixel: Optional[float] = None


class SpeedEstimator:
    """Estimates speed for every moving vehicle and refines on two-line crossing."""

    def __init__(
        self,
        calibration_file: Path,
        line_a: float = 0.45,
        line_b: float = 0.75,
        line_distance_m: float = 10.0,
        meters_per_pixel: Optional[float] = None,
        window_seconds: float = 1.5,
        min_history_seconds: float = 0.5,
        median_window: int = 7,
        deadband_kmh: float = 3.0,
    ) -> None:
        self.calibration_file = calibration_file
        self.window_seconds = window_seconds
        self.min_history_seconds = min_history_seconds
        self.median_window = median_window
        self.deadband_kmh = deadband_kmh

        self._calibration = CalibrationData(
            line_a=line_a,
            line_b=line_b,
            line_distance_m=line_distance_m,
            meters_per_pixel=meters_per_pixel,
        )

        # Deque of (time, box_center_x, box_center_y, box_diagonal_px) per track
        self._centers: Dict[int, Deque[Tuple[float, float, float, float]]] = {}
        # Last 7 raw speed estimates per track for median smoothing
        self._speed_samples: Dict[int, Deque[float]] = {}
        self._estimated_speed: Dict[int, float] = {}

        # Two-line exact crossing state
        self._line_crossings: Dict[int, Dict[str, float]] = {}
        self._last_y_norm: Dict[int, float] = {}
        self._exact_speed: Dict[int, float] = {}

        self.load_calibration()

    @property
    def calibration(self) -> CalibrationData:
        return self._calibration

    def load_calibration(self) -> None:
        if not self.calibration_file.exists():
            return
        try:
            data = json.loads(self.calibration_file.read_text(encoding="utf-8"))
            self._calibration.line_a = float(data.get("line_a", self._calibration.line_a))
            self._calibration.line_b = float(data.get("line_b", self._calibration.line_b))
            self._calibration.line_distance_m = float(
                data.get("line_distance_m", self._calibration.line_distance_m)
            )
            mpp = data.get("meters_per_pixel")
            if mpp is not None and float(mpp) > 0:
                self._calibration.meters_per_pixel = float(mpp)
        except Exception as exc:
            logger.warning("Failed to load calibration %s: %s", self.calibration_file, exc)

    def save_line_calibration(
        self, line_a: float, line_b: float, line_distance_m: float
    ) -> None:
        if not (0.0 < line_a < 1.0 and 0.0 < line_b < 1.0) or abs(line_a - line_b) < 0.02:
            raise ValueError("LINE_A and LINE_B must be distinct values between 0 and 1.")
        if line_distance_m <= 0:
            raise ValueError("LINE_DISTANCE_M must be positive.")

        self._calibration.line_a = float(line_a)
        self._calibration.line_b = float(line_b)
        self._calibration.line_distance_m = float(line_distance_m)

        self.calibration_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "line_a": self._calibration.line_a,
            "line_b": self._calibration.line_b,
            "line_distance_m": self._calibration.line_distance_m,
            "meters_per_pixel": self._calibration.meters_per_pixel,
        }
        self.calibration_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.reset_tracks()

    @staticmethod
    def format_speed(speed_kmh: Optional[float], is_exact: bool) -> str:
        if speed_kmh is None:
            return "measuring"
        if speed_kmh <= 0.0:
            return "0 km/h"
        rounded = int(round(speed_kmh))
        return f"{rounded} km/h" if is_exact else f"~{rounded} km/h"

    def update(
        self,
        track_id: int,
        vehicle_type: str,
        bbox: Tuple[int, int, int, int],
        frame_height: int,
        timestamp: float,
    ) -> SpeedReading:
        """Update track center/line crossings and return SpeedReading."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        diag_px = max(1.0, math.hypot(x2 - x1, y2 - y1))

        # 1. Check exact two-line crossing
        y_norm = cy / max(1, frame_height)
        self._check_line_crossing(track_id, y_norm, timestamp)

        # 2. Deque of (time, cx, cy, diag_px) over the last 1.5s
        buf = self._centers.setdefault(track_id, deque())
        buf.append((timestamp, cx, cy, diag_px))
        while len(buf) > 2 and (timestamp - buf[0][0]) > self.window_seconds:
            buf.popleft()

        if len(buf) >= 2:
            t0, x0, y0, d0 = buf[0]
            dt = timestamp - t0
            if dt >= self.min_history_seconds:
                dist_px = math.hypot(cx - x0, cy - y0)
                if self._calibration.meters_per_pixel is not None:
                    mpp = self._calibration.meters_per_pixel
                else:
                    real_diag = VEHICLE_DIAGONAL_M.get(vehicle_type.lower(), 4.5)
                    avg_diag_px = (diag_px + d0) / 2.0
                    mpp = real_diag / max(1.0, avg_diag_px)

                raw_kmh = min(220.0, (dist_px * mpp / dt) * 3.6)
                samples = self._speed_samples.setdefault(
                    track_id, deque(maxlen=self.median_window)
                )
                samples.append(raw_kmh)
                smoothed = float(statistics.median(samples))
                if smoothed < self.deadband_kmh:
                    smoothed = 0.0
                self._estimated_speed[track_id] = round(smoothed, 1)

        if track_id in self._exact_speed:
            spd = self._exact_speed[track_id]
            return SpeedReading(
                speed_kmh=spd,
                is_exact=True,
                display=self.format_speed(spd, is_exact=True),
            )

        if track_id in self._estimated_speed:
            est = self._estimated_speed[track_id]
            return SpeedReading(
                speed_kmh=est,
                is_exact=False,
                display=self.format_speed(est, is_exact=False),
            )

        return SpeedReading(speed_kmh=None, is_exact=False, display="measuring")

    def _check_line_crossing(
        self, track_id: int, y_norm: float, timestamp: float
    ) -> None:
        la = self._calibration.line_a
        lb = self._calibration.line_b
        dist_m = self._calibration.line_distance_m

        prev_y = self._last_y_norm.get(track_id)
        self._last_y_norm[track_id] = y_norm
        if prev_y is None:
            return

        crossings = self._line_crossings.setdefault(track_id, {})
        if (prev_y < la <= y_norm) or (prev_y > la >= y_norm):
            crossings.setdefault("a", timestamp)
        if (prev_y < lb <= y_norm) or (prev_y > lb >= y_norm):
            crossings.setdefault("b", timestamp)

        if "a" in crossings and "b" in crossings and track_id not in self._exact_speed:
            dt = abs(crossings["b"] - crossings["a"])
            if dt >= 0.08:
                kmh = min(220.0, (dist_m / dt) * 3.6)
                if kmh < self.deadband_kmh:
                    kmh = 0.0
                self._exact_speed[track_id] = round(kmh, 1)

    def drop_track(self, track_id: int) -> None:
        self._centers.pop(track_id, None)
        self._speed_samples.pop(track_id, None)
        self._estimated_speed.pop(track_id, None)
        self._line_crossings.pop(track_id, None)
        self._last_y_norm.pop(track_id, None)
        self._exact_speed.pop(track_id, None)

    def reset_tracks(self) -> None:
        self._centers.clear()
        self._speed_samples.clear()
        self._estimated_speed.clear()
        self._line_crossings.clear()
        self._last_y_norm.clear()
        self._exact_speed.clear()
