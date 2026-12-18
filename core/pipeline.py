"""3-thread pipeline: (1) capture/MJPEG display, (2) inference/tracking, (3) OCR worker."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config import Config, parse_source
from core.detector import VehicleAndPlateDetector, VehicleDetection
from core.ocr_reader import STATE_LOOKING, PlateOCRReader
from core.speed_estimator import SpeedEstimator
from core.video_source import VideoSource

logger = logging.getLogger(__name__)

TYPE_COLORS = {
    "car": (56, 189, 248),
    "motorcycle": (250, 204, 21),
    "bus": (168, 85, 247),
    "truck": (249, 115, 22),
}


@dataclass
class TrackedVehicleRecord:
    track_id: int
    type: str
    speed_kmh: Optional[float]
    speed_exact: bool
    speed_display: str
    plate_text: str
    plate_state: str
    plate_found: bool
    plate_confidence: float
    plate_image: Optional[str]
    confidence: float
    box_width: int
    box_height: int
    plate_width: Optional[int]
    plate_height: Optional[int]
    first_seen: float
    last_seen: float


@dataclass
class OCRTask:
    track_id: int
    plate_crop: np.ndarray


class TrafficPipeline:
    """Decoupled 3-thread CV pipeline for smooth MJPEG streaming."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.use_gpu = config.resolve_gpu()

        self.config.plates_dir.mkdir(parents=True, exist_ok=True)
        self.config.ocr_model_dir.mkdir(parents=True, exist_ok=True)

        self.video = VideoSource(
            source=config.video_source,
            loop_video=config.loop_video,
            target_width=config.process_width,
            demo_path=config.demo_path,
            demo_url=config.demo_url,
        )
        self.detector = VehicleAndPlateDetector(
            vehicle_model_path=config.vehicle_model,
            plate_model_path=config.plate_model,
            conf_threshold=config.conf_threshold,
            plate_conf_threshold=config.plate_conf_threshold,
            imgsz=config.imgsz,
            process_width=config.process_width,
            use_gpu=self.use_gpu,
        )
        self.ocr = PlateOCRReader(
            languages=config.ocr_languages,
            use_gpu=self.use_gpu,
            model_storage_directory=str(self.config.ocr_model_dir),
        )
        self.speed = SpeedEstimator(
            calibration_file=config.calibration_file,
            line_a=config.line_a,
            line_b=config.line_b,
            line_distance_m=config.line_distance_m,
            meters_per_pixel=config.meters_per_pixel,
        )

        self._lock = threading.Lock()
        self._vehicles: Dict[int, TrackedVehicleRecord] = {}
        self._latest_jpeg: Optional[bytes] = None
        self._latest_detections: List[VehicleDetection] = []
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._display_fps: float = 0.0
        self._inference_fps: float = 0.0

        # Latest raw frame handoff from Thread 1 (capture) -> Thread 2 (inference)
        self._capture_cond = threading.Condition()
        self._captured_frame_id: int = 0
        self._captured_frame: Optional[np.ndarray] = None
        self._captured_ts: float = 0.0

        # Small bounded queue from Thread 2 (inference) -> Thread 3 (OCR worker)
        self._ocr_queue: queue.Queue[OCRTask] = queue.Queue(maxsize=12)

        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None
        self._ocr_thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if not self.video.start():
            logger.warning("Video source failed to open at startup: %s", self.config.video_source)
        self._running = True
        self._capture_thread = threading.Thread(
            target=self._capture_publish_loop, name="capture-display", daemon=True
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop, name="inference-track", daemon=True
        )
        self._ocr_thread = threading.Thread(
            target=self._ocr_loop, name="ocr-worker", daemon=True
        )
        self._capture_thread.start()
        self._inference_thread.start()
        self._ocr_thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        with self._capture_cond:
            self._capture_cond.notify_all()
        for t in (self._capture_thread, self._inference_thread, self._ocr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=3.0)
        self.video.stop()

    def switch_source(self, raw_source: Union[int, str]) -> bool:
        parsed = parse_source(str(raw_source)) if not isinstance(raw_source, int) else raw_source
        self.config.video_source = parsed
        self.reset()
        return self.video.switch_source(parsed)

    # ------------------------------------------------------------------
    # Thread 1: Capture & immediate MJPEG publishing at real video FPS
    # ------------------------------------------------------------------
    def _capture_publish_loop(self) -> None:
        last_seen_id = 0
        fps_counter = 0
        fps_t0 = time.monotonic()

        while self._running:
            frame_id, frame, video_ts = self.video.read()
            if frame is None or frame_id == last_seen_id:
                time.sleep(0.005)
                continue

            last_seen_id = frame_id
            h, w = frame.shape[:2]

            # Hand off newest frame to inference thread (overwrites older unconsumed frame)
            with self._capture_cond:
                self._captured_frame_id = frame_id
                self._captured_frame = frame
                self._captured_ts = video_ts
                self._capture_cond.notify_all()

            # Draw latest detection boxes on a copy and publish immediately
            with self._lock:
                detections = list(self._latest_detections)

            annotated = self._annotate_frame(frame, detections)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
                    self._frame_size = (w, h)

            fps_counter += 1
            elapsed = time.monotonic() - fps_t0
            if elapsed >= 1.0:
                with self._lock:
                    self._display_fps = round(fps_counter / elapsed, 1)
                fps_counter = 0
                fps_t0 = time.monotonic()

    # ------------------------------------------------------------------
    # Thread 2: Inference & tracking on newest captured frame only
    # ------------------------------------------------------------------
    def _inference_loop(self) -> None:
        last_processed_id = 0
        fps_counter = 0
        fps_t0 = time.monotonic()

        while self._running:
            with self._capture_cond:
                while self._running and (
                    self._captured_frame is None
                    or self._captured_frame_id == last_processed_id
                ):
                    self._capture_cond.wait(timeout=0.1)
                if not self._running:
                    break
                frame_id = self._captured_frame_id
                frame = self._captured_frame.copy()
                video_ts = self._captured_ts

            last_processed_id = frame_id
            wall_now = time.time()
            h = frame.shape[0]

            detections = self.detector.detect_and_track(frame)
            self._update_tracks_and_enqueue_ocr(frame, detections, h, video_ts, wall_now)

            with self._lock:
                self._latest_detections = detections

            fps_counter += 1
            elapsed = time.monotonic() - fps_t0
            if elapsed >= 1.0:
                with self._lock:
                    self._inference_fps = round(fps_counter / elapsed, 1)
                fps_counter = 0
                fps_t0 = time.monotonic()
                self._cleanup_old_records(wall_now)

    # ------------------------------------------------------------------
    # Thread 3: OCR worker fed by small bounded queue
    # ------------------------------------------------------------------
    def _ocr_loop(self) -> None:
        while self._running:
            try:
                task = self._ocr_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                plate_text, plate_conf, plate_state, is_sharper = self.ocr.read_plate(
                    task.track_id, task.plate_crop
                )
                filename = f"plate_{task.track_id}.jpg"
                dest = self.config.plates_dir / filename
                if is_sharper or not dest.exists():
                    cv2.imwrite(str(dest), task.plate_crop)

                with self._lock:
                    rec = self._vehicles.get(task.track_id)
                    if rec is not None:
                        rec.plate_found = True
                        rec.plate_state = plate_state
                        rec.plate_text = plate_text
                        rec.plate_confidence = round(plate_conf, 2)
                        rec.plate_image = filename
            except Exception as exc:
                logger.warning("OCR worker error for track %d: %s", task.track_id, exc)
            finally:
                self._ocr_queue.task_done()

    def _update_tracks_and_enqueue_ocr(
        self,
        full_frame: np.ndarray,
        detections: List[VehicleDetection],
        frame_height: int,
        video_ts: float,
        wall_now: float,
    ) -> None:
        for det in detections:
            spd = self.speed.update(
                det.track_id, det.vehicle_type, det.bbox, frame_height, video_ts
            )

            bw = max(0, det.bbox[2] - det.bbox[0])
            bh = max(0, det.bbox[3] - det.bbox[1])

            pw: Optional[int] = None
            ph: Optional[int] = None
            plate_found = False

            if det.plate_bbox is not None:
                px1, py1, px2, py2 = det.plate_bbox
                pw = max(0, px2 - px1)
                ph = max(0, py2 - py1)
                plate_crop = full_frame[py1:py2, px1:px2]
                if plate_crop.size > 0:
                    plate_found = True
                    # Non-blocking enqueue; drop oldest if full so inference never stalls
                    if self._ocr_queue.full():
                        try:
                            self._ocr_queue.get_nowait()
                            self._ocr_queue.task_done()
                        except queue.Empty:
                            pass
                    try:
                        self._ocr_queue.put_nowait(
                            OCRTask(track_id=det.track_id, plate_crop=plate_crop.copy())
                        )
                    except queue.Full:
                        pass

            with self._lock:
                existing = self._vehicles.get(det.track_id)
                if existing is None:
                    self._vehicles[det.track_id] = TrackedVehicleRecord(
                        track_id=det.track_id,
                        type=det.vehicle_type,
                        speed_kmh=spd.speed_kmh,
                        speed_exact=spd.is_exact,
                        speed_display=spd.display,
                        plate_text="",
                        plate_state=STATE_LOOKING,
                        plate_found=plate_found,
                        plate_confidence=0.0,
                        plate_image=None,
                        confidence=round(det.confidence, 2),
                        box_width=bw,
                        box_height=bh,
                        plate_width=pw,
                        plate_height=ph,
                        first_seen=wall_now,
                        last_seen=wall_now,
                    )
                else:
                    existing.type = det.vehicle_type
                    existing.speed_kmh = spd.speed_kmh
                    existing.speed_exact = spd.is_exact
                    existing.speed_display = spd.display
                    existing.box_width = bw
                    existing.box_height = bh
                    if plate_found:
                        existing.plate_found = True
                        existing.plate_width = pw
                        existing.plate_height = ph
                    existing.confidence = round(det.confidence, 2)
                    existing.last_seen = wall_now

    def _annotate_frame(
        self, frame: np.ndarray, detections: List[VehicleDetection]
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        cal = self.speed.calibration
        ya = int(round(cal.line_a * h))
        yb = int(round(cal.line_b * h))
        cv2.line(canvas, (0, ya), (w, ya), (34, 197, 94), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, yb), (w, yb), (250, 204, 21), 1, cv2.LINE_AA)

        with self._lock:
            records_snapshot = dict(self._vehicles)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = TYPE_COLORS.get(det.vehicle_type, (255, 255, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            rec = records_snapshot.get(det.track_id)
            spd_label = rec.speed_display if rec else "measuring"
            plate = rec.plate_text if (rec and rec.plate_state == "read") else ""

            label_parts = [f"#{det.track_id} {det.vehicle_type}", spd_label]
            if plate:
                label_parts.append(plate)
            label = " | ".join(label_parts)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly1 = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, ly1), (x1 + tw + 10, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

            if det.plate_bbox is not None:
                px1, py1, px2, py2 = det.plate_bbox
                cv2.rectangle(canvas, (px1, py1), (px2, py2), (34, 197, 94), 2)

        return canvas

    def _cleanup_old_records(self, now: float) -> None:
        retention = self.config.plate_retention_seconds
        max_hist = self.config.max_track_history
        to_remove: List[int] = []

        with self._lock:
            if retention > 0:
                for tid, rec in self._vehicles.items():
                    if (now - rec.last_seen) > retention:
                        to_remove.append(tid)

            if len(self._vehicles) - len(to_remove) > max_hist:
                remaining = [
                    (tid, rec)
                    for tid, rec in self._vehicles.items()
                    if tid not in to_remove
                ]
                remaining.sort(key=lambda kv: kv[1].last_seen)
                overflow = len(remaining) - max_hist
                for tid, _ in remaining[:overflow]:
                    to_remove.append(tid)

            for tid in to_remove:
                rec = self._vehicles.pop(tid, None)
                if rec and rec.plate_image:
                    p = self.config.plates_dir / rec.plate_image
                    if p.exists():
                        p.unlink(missing_ok=True)
                self.ocr.drop_track(tid)
                self.speed.drop_track(tid)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_vehicles(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(
                self._vehicles.values(), key=lambda r: r.last_seen, reverse=True
            )
            result = []
            for item in items:
                d = asdict(item)
                d["plate_image_url"] = (
                    f"/plates/{item.plate_image}?t={int(item.last_seen)}"
                    if item.plate_image
                    else None
                )
                result.append(d)
            return result

    def get_debug_info(self) -> List[Dict[str, Any]]:
        """Return debug metrics for the 5 largest vehicles."""
        with self._lock:
            largest = sorted(
                self._vehicles.values(),
                key=lambda r: r.box_width * r.box_height,
                reverse=True,
            )[:5]
            return [
                {
                    "track_id": r.track_id,
                    "type": r.type,
                    "box_size_px": [r.box_width, r.box_height],
                    "plate_box_size_px": (
                        [r.plate_width, r.plate_height]
                        if r.plate_width is not None and r.plate_height is not None
                        else None
                    ),
                    "ocr_text": r.plate_text,
                    "ocr_confidence": r.plate_confidence,
                    "plate_state": r.plate_state,
                    "speed_display": r.speed_display,
                }
                for r in largest
            ]

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            cal = self.speed.calibration
            records = list(self._vehicles.values())
            counters = {
                "tracked": len(records),
                "plates_found": sum(1 for r in records if r.plate_found),
                "plates_read": sum(1 for r in records if r.plate_state == "read"),
                "speeds": sum(
                    1 for r in records if r.speed_kmh is not None and r.speed_kmh > 0
                ),
            }
            return {
                "mode": self.video.mode,
                "source": str(self.config.video_source),
                "source_status": self.video.status_message,
                "fps": self._display_fps,
                "display_fps": self._display_fps,
                "inference_fps": self._inference_fps,
                "gpu": self.use_gpu,
                "counters": counters,
                "frame_width": self._frame_size[0],
                "frame_height": self._frame_size[1],
                "calibration": {
                    "line_a": cal.line_a,
                    "line_b": cal.line_b,
                    "line_distance_m": cal.line_distance_m,
                    "meters_per_pixel": cal.meters_per_pixel,
                },
            }

    def set_line_calibration(
        self, line_a: float, line_b: float, line_distance_m: float
    ) -> None:
        self.speed.save_line_calibration(line_a, line_b, line_distance_m)

    def reset(self) -> None:
        with self._lock:
            self._vehicles.clear()
            self._latest_detections = []
        while not self._ocr_queue.empty():
            try:
                self._ocr_queue.get_nowait()
                self._ocr_queue.task_done()
            except queue.Empty:
                break
        self.ocr.reset()
        self.speed.reset_tracks()
        for p in self.config.plates_dir.glob("plate_*.jpg"):
            p.unlink(missing_ok=True)
