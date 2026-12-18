"""YOLOv8 vehicle detection/tracking (IMGSZ=960) and license plate detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# COCO vehicle classes: cars, bikes (motorcycles), buses, trucks
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

MIN_VEHICLE_PX_FOR_PLATE = 40


@dataclass
class VehicleDetection:
    track_id: int
    vehicle_type: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    plate_bbox: Optional[Tuple[int, int, int, int]] = None
    plate_confidence: float = 0.0

    @property
    def area(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0]) * max(0, self.bbox[3] - self.bbox[1])


class VehicleAndPlateDetector:
    """Wraps YOLOv8 vehicle tracking and license plate detection."""

    def __init__(
        self,
        vehicle_model_path: str,
        plate_model_path: str,
        conf_threshold: float = 0.35,
        plate_conf_threshold: float = 0.3,
        imgsz: int = 960,
        use_gpu: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.plate_conf_threshold = plate_conf_threshold
        self.imgsz = imgsz
        self.device = "cuda:0" if use_gpu else "cpu"

        logger.info(
            "Loading vehicle model %s on %s (imgsz=%d)",
            vehicle_model_path,
            self.device,
            self.imgsz,
        )
        self.vehicle_model = YOLO(vehicle_model_path)

        self.plate_model: Optional[YOLO] = None
        plate_path = Path(plate_model_path)
        if plate_path.exists():
            logger.info("Loading plate model %s on %s", plate_path, self.device)
            self.plate_model = YOLO(str(plate_path))
        else:
            logger.warning(
                "Plate model not found at %s; using OpenCV heuristic plate finder fallback.",
                plate_path,
            )

    def detect_and_track(self, frame: np.ndarray) -> List[VehicleDetection]:
        """Run YOLOv8+ByteTrack at self.imgsz; sort largest (closest) vehicles first."""
        results = self.vehicle_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections: List[VehicleDetection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes = results[0].boxes
        h_frame, w_frame = frame.shape[:2]

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            vehicle_type = VEHICLE_CLASSES.get(cls_id)
            if vehicle_type is None:
                continue

            track_id = int(boxes.id[i].item()) if boxes.id is not None else (i + 1)
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[i].tolist()]
            x1 = max(0, min(x1, w_frame - 1))
            y1 = max(0, min(y1, h_frame - 1))
            x2 = max(x1 + 1, min(x2, w_frame))
            y2 = max(y1 + 1, min(y2, h_frame))

            detections.append(
                VehicleDetection(
                    track_id=track_id,
                    vehicle_type=vehicle_type,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        # Process largest (closest) vehicles first
        detections.sort(key=lambda d: d.area, reverse=True)

        for det in detections:
            det.plate_bbox, det.plate_confidence = self._detect_plate(frame, det.bbox)

        return detections

    def _detect_plate(
        self, frame: np.ndarray, vehicle_bbox: Tuple[int, int, int, int]
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        x1, y1, x2, y2 = vehicle_bbox
        vw, vh = x2 - x1, y2 - y1
        # Try plates on vehicles from 40 px up
        if vw < MIN_VEHICLE_PX_FOR_PLATE or vh < MIN_VEHICLE_PX_FOR_PLATE:
            return None, 0.0

        crop = frame[y1:y2, x1:x2]

        if self.plate_model is not None:
            res = self.plate_model.predict(
                crop,
                conf=self.plate_conf_threshold,
                device=self.device,
                verbose=False,
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                best_idx = int(res[0].boxes.conf.argmax().item())
                p_conf = float(res[0].boxes.conf[best_idx].item())
                px1, py1, px2, py2 = [
                    int(round(v)) for v in res[0].boxes.xyxy[best_idx].tolist()
                ]
                return (
                    max(0, x1 + px1),
                    max(0, y1 + py1),
                    min(frame.shape[1], x1 + px2),
                    min(frame.shape[0], y1 + py2),
                ), p_conf
            return None, 0.0

        return self._heuristic_plate_detect(crop, x1, y1, frame.shape[1], frame.shape[0])

    @staticmethod
    def _heuristic_plate_detect(
        crop: np.ndarray,
        offset_x: int,
        offset_y: int,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        ch, cw = crop.shape[:2]
        y_start = int(ch * 0.35)
        roi = crop[y_start:, :]
        if roi.size == 0:
            return None, 0.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 50, 50)
        edges = cv2.Canny(gray, 50, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_score = 0.0

        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if rw < 24 or rh < 8:
                continue
            aspect = rw / float(rh)
            if not (2.0 <= aspect <= 6.0):
                continue
            area_ratio = (rw * rh) / float(cw * ch)
            if not (0.004 <= area_ratio <= 0.14):
                continue
            center_dist = abs((rx + rw / 2.0) - cw / 2.0) / max(1.0, cw / 2.0)
            score = (1.0 - 0.5 * center_dist) * min(1.0, area_ratio * 25.0)
            if score > best_score:
                best_score = score
                best_box = (
                    max(0, offset_x + rx),
                    max(0, offset_y + y_start + ry),
                    min(frame_w, offset_x + rx + rw),
                    min(frame_h, offset_y + y_start + ry + rh),
                )

        if best_box is not None and best_score >= 0.25:
            return best_box, float(min(0.65, best_score))
        return None, 0.0
