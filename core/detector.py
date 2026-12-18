"""YOLOv8m vehicle detection/tracking (agnostic NMS, box filtering, type voting) & plate detection."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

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
PLATE_CROP_MIN_LONG_SIDE = 320


@dataclass
class VehicleDetection:
    track_id: int
    vehicle_type: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # full-res x1, y1, x2, y2
    plate_bbox: Optional[Tuple[int, int, int, int]] = None  # full-res x1, y1, x2, y2
    plate_confidence: float = 0.0

    @property
    def area(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0]) * max(0, self.bbox[3] - self.bbox[1])


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _containment_ratio(outer: Tuple[int, int, int, int], inner: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(outer[0], inner[0]), max(outer[1], inner[1])
    ix2, iy2 = min(outer[2], inner[2]), min(outer[3], inner[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / float(inner_area)


class VehicleAndPlateDetector:
    """Runs vehicle tracking on a downscaled copy, filters bad boxes, and crops plates from full-res."""

    def __init__(
        self,
        vehicle_model_path: str,
        plate_model_path: str,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        plate_conf_threshold: float = 0.15,
        imgsz: int = 960,
        process_width: int = 1280,
        roi_polygon: Optional[List[List[float]]] = None,
        use_gpu: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.plate_conf_threshold = plate_conf_threshold
        self.imgsz = imgsz
        self.process_width = process_width
        self.roi_polygon = roi_polygon or []
        self.device = "cuda:0" if use_gpu else "cpu"

        # Per-track confidence-weighted type history over the last 30 frames
        self._type_history: Dict[int, Deque[Tuple[str, float]]] = {}

        logger.info(
            "Loading vehicle model %s on %s (imgsz=%d, conf=%.2f, iou=%.2f)",
            vehicle_model_path,
            self.device,
            self.imgsz,
            self.conf_threshold,
            self.iou_threshold,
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

    def _downscale_for_detection(
        self, full_frame: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        h_orig, w_orig = full_frame.shape[:2]
        if w_orig <= self.process_width:
            return full_frame, 1.0, 1.0
        scale = self.process_width / float(w_orig)
        new_w = self.process_width
        new_h = max(1, int(round(h_orig * scale)))
        det_frame = cv2.resize(full_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return det_frame, w_orig / float(new_w), h_orig / float(new_h)

    def _inside_roi(self, bbox: Tuple[int, int, int, int], w: int, h: int) -> bool:
        if len(self.roi_polygon) < 3:
            return True
        poly = np.array(
            [
                [p[0] * w if p[0] <= 1.0 else p[0], p[1] * h if p[1] <= 1.0 else p[1]]
                for p in self.roi_polygon
            ],
            dtype=np.float32,
        )
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return cv2.pointPolygonTest(poly, (cx, cy), False) >= 0

    def _filter_bad_boxes(
        self, candidates: List[VehicleDetection], frame_area: int
    ) -> List[VehicleDetection]:
        # 1. Drop boxes > 50% of the frame
        valid = [d for d in candidates if d.area <= 0.50 * frame_area]

        # 2. Drop any box that contains 2 or more other vehicle boxes
        non_merged: List[VehicleDetection] = []
        for i, d in enumerate(valid):
            contained = 0
            for j, other in enumerate(valid):
                if i == j or other.area >= d.area:
                    continue
                if _containment_ratio(d.bbox, other.bbox) >= 0.80:
                    contained += 1
                    if contained >= 2:
                        break
            if contained < 2:
                non_merged.append(d)

        # 3. Drop nested duplicates (IoU > 0.6 with a higher-confidence box)
        non_merged.sort(key=lambda d: d.confidence, reverse=True)
        kept: List[VehicleDetection] = []
        for d in non_merged:
            if any(_box_iou(d.bbox, k.bbox) > 0.60 for k in kept):
                continue
            kept.append(d)

        return kept

    def _stabilize_type(
        self,
        track_id: int,
        raw_type: str,
        conf: float,
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> str:
        hist = self._type_history.setdefault(track_id, deque(maxlen=30))
        hist.append((raw_type, conf))

        weights: Dict[str, float] = defaultdict(float)
        total_w = 0.0
        for t, c in hist:
            weights[t] += c
            total_w += c

        if total_w <= 0.0:
            return raw_type

        best_type, best_w = max(weights.items(), key=lambda kv: kv[1])
        share = best_w / total_w

        if best_type in ("truck", "bus"):
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            box_area = bw * bh
            frame_area = max(1, frame_w * frame_h)
            clearly_large = (box_area >= 0.04 * frame_area) or (
                max(bw, bh) >= 0.22 * frame_w
            )
            if share >= 0.60 and clearly_large:
                return best_type
            return "car"

        return best_type

    def detect_and_track(self, full_frame: np.ndarray) -> List[VehicleDetection]:
        """Detect/track on downscaled copy with agnostic_nms, filter bad boxes, crop plates."""
        det_frame, sx, sy = self._downscale_for_detection(full_frame)
        results = self.vehicle_model.track(
            det_frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            agnostic_nms=True,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        h_orig, w_orig = full_frame.shape[:2]
        frame_area = h_orig * w_orig
        candidates: List[VehicleDetection] = []

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            vehicle_type = VEHICLE_CLASSES.get(cls_id)
            if vehicle_type is None:
                continue

            track_id = int(boxes.id[i].item()) if boxes.id is not None else (i + 1)
            conf = float(boxes.conf[i].item())
            dx1, dy1, dx2, dy2 = boxes.xyxy[i].tolist()

            x1 = max(0, min(int(round(dx1 * sx)), w_orig - 1))
            y1 = max(0, min(int(round(dy1 * sy)), h_orig - 1))
            x2 = max(x1 + 1, min(int(round(dx2 * sx)), w_orig))
            y2 = max(y1 + 1, min(int(round(dy2 * sy)), h_orig))

            if not self._inside_roi((x1, y1, x2, y2), w_orig, h_orig):
                continue

            candidates.append(
                VehicleDetection(
                    track_id=track_id,
                    vehicle_type=vehicle_type,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        detections = self._filter_bad_boxes(candidates, frame_area)
        for det in detections:
            det.vehicle_type = self._stabilize_type(
                det.track_id, det.vehicle_type, det.confidence, det.bbox, w_orig, h_orig
            )

        # Process largest (closest) vehicles first
        detections.sort(key=lambda d: d.area, reverse=True)

        for det in detections:
            det.plate_bbox, det.plate_confidence = self._detect_plate(full_frame, det.bbox)

        return detections

    def _detect_plate(
        self, full_frame: np.ndarray, vehicle_bbox: Tuple[int, int, int, int]
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        x1, y1, x2, y2 = vehicle_bbox
        vw, vh = x2 - x1, y2 - y1
        if vw < MIN_VEHICLE_PX_FOR_PLATE or vh < MIN_VEHICLE_PX_FOR_PLATE:
            return None, 0.0

        crop = full_frame[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]

        long_side = max(cw, ch)
        enlarge = 1.0
        if long_side < PLATE_CROP_MIN_LONG_SIDE:
            enlarge = PLATE_CROP_MIN_LONG_SIDE / float(max(1, long_side))
            enlarged_crop = cv2.resize(
                crop,
                (max(1, int(round(cw * enlarge))), max(1, int(round(ch * enlarge)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            enlarged_crop = crop

        if self.plate_model is not None:
            res = self.plate_model.predict(
                enlarged_crop,
                imgsz=640,
                conf=self.plate_conf_threshold,
                device=self.device,
                verbose=False,
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                best_idx = int(res[0].boxes.conf.argmax().item())
                p_conf = float(res[0].boxes.conf[best_idx].item())
                ex1, ey1, ex2, ey2 = res[0].boxes.xyxy[best_idx].tolist()
                px1 = max(0, x1 + int(round(ex1 / enlarge)))
                py1 = max(0, y1 + int(round(ey1 / enlarge)))
                px2 = min(full_frame.shape[1], x1 + int(round(ex2 / enlarge)))
                py2 = min(full_frame.shape[0], y1 + int(round(ey2 / enlarge)))
                pw, ph = px2 - px1, py2 - py1
                if pw >= 24 and ph >= 8 and (pw / float(ph)) >= 1.3:
                    return (px1, py1, px2, py2), p_conf
            return None, 0.0

        return self._heuristic_plate_detect(
            crop, x1, y1, full_frame.shape[1], full_frame.shape[0]
        )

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

    def reset_types(self) -> None:
        self._type_history.clear()
