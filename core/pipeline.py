"""3-thread plate logger pipeline: (1) 1x capture/MJPEG, (2) detection, (3) OCR worker."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config import Config, parse_source, resolve_timezone
from core.detector import VehicleAndPlateDetector, VehicleDetection
from core.excel_export import LiveSheetSync, build_excel_bytes
from core.ocr_reader import STATE_LOOKING, PlateOCRReader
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
    plate_text: str
    plate_state: str
    plate_found: bool
    plate_confidence: float
    plate_image: Optional[str]
    log_plate_path: Optional[str]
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
    """Decoupled 3-thread CV pipeline for smooth 1x MJPEG streaming & plate logging."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.use_gpu = config.resolve_gpu()
        self.tz, self.tz_label = resolve_timezone(config.timezone)

        self.config.plates_dir.mkdir(parents=True, exist_ok=True)
        self.config.log_plates_dir.mkdir(parents=True, exist_ok=True)
        self.config.ocr_model_dir.mkdir(parents=True, exist_ok=True)

        self.video = VideoSource(
            source=config.video_source,
            loop_video=config.loop_video,
            demo_path=config.demo_path,
            demo_url=config.demo_url,
        )
        self.detector = VehicleAndPlateDetector(
            vehicle_model_path=config.vehicle_model,
            plate_model_path=config.plate_model,
            conf_threshold=config.conf_threshold,
            iou_threshold=config.iou_threshold,
            plate_conf_threshold=config.plate_conf_threshold,
            imgsz=config.imgsz,
            process_width=config.process_width,
            roi_polygon=config.roi_polygon,
            use_gpu=self.use_gpu,
        )
        self.ocr = PlateOCRReader(
            languages=config.ocr_languages,
            use_gpu=self.use_gpu,
            model_storage_directory=str(self.config.ocr_model_dir),
        )

        self._lock = threading.Lock()
        # Live side-panel list (bounded/purged by retention)
        self._vehicles: Dict[int, TrackedVehicleRecord] = {}
        # Permanent log of every vehicle seen (never purged automatically)
        self._vehicle_log: Dict[int, TrackedVehicleRecord] = {}

        self._latest_jpeg: Optional[bytes] = None
        self._latest_detections: List[VehicleDetection] = []
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._display_fps: float = 0.0
        self._detection_fps: float = 0.0

        # Latest raw frame handoff from Thread 1 (capture) -> Thread 2 (detection)
        self._capture_cond = threading.Condition()
        self._captured_frame_id: int = 0
        self._captured_frame: Optional[np.ndarray] = None

        # Small bounded queue from Thread 2 (detection) -> Thread 3 (OCR worker)
        self._ocr_queue: queue.Queue[OCRTask] = queue.Queue(maxsize=12)

        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._detection_thread: Optional[threading.Thread] = None
        self._ocr_thread: Optional[threading.Thread] = None

        self.sheet_sync = LiveSheetSync(
            xlsx_path=config.onedrive_xlsx_path,
            get_records_fn=self._get_log_records_snapshot,
            tz=self.tz,
            tz_label=self.tz_label,
            interval_seconds=5.0,
        )

    def start(self) -> bool:
        if not self.video.start():
            logger.warning("Video source failed to open at startup: %s", self.config.video_source)
        self._running = True
        self._capture_thread = threading.Thread(
            target=self._capture_publish_loop, name="capture-display", daemon=True
        )
        self._detection_thread = threading.Thread(
            target=self._detection_loop, name="detection-track", daemon=True
        )
        self._ocr_thread = threading.Thread(
            target=self._ocr_loop, name="ocr-worker", daemon=True
        )
        self._capture_thread.start()
        self._detection_thread.start()
        self._ocr_thread.start()
        self.sheet_sync.start()
        return True

    def stop(self) -> None:
        self._running = False
        with self._capture_cond:
            self._capture_cond.notify_all()
        for t in (self._capture_thread, self._detection_thread, self._ocr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=3.0)
        self.sheet_sync.stop()
        self.video.stop()

    def switch_source(self, raw_source: Union[int, str]) -> bool:
        parsed = parse_source(str(raw_source)) if not isinstance(raw_source, int) else raw_source
        self.config.video_source = parsed
        self.reset_live()
        return self.video.switch_source(parsed)

    # ------------------------------------------------------------------
    # Thread 1: Capture & immediate MJPEG publishing at real 1x FPS
    # ------------------------------------------------------------------
    def _capture_publish_loop(self) -> None:
        last_seen_id = 0
        fps_counter = 0
        fps_t0 = time.monotonic()

        while self._running:
            frame_id, frame = self.video.read()
            if frame is None or frame_id == last_seen_id:
                time.sleep(0.004)
                continue

            last_seen_id = frame_id
            h, w = frame.shape[:2]

            # Hand off newest frame to detection thread
            with self._capture_cond:
                self._captured_frame_id = frame_id
                self._captured_frame = frame
                self._capture_cond.notify_all()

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
    # Thread 2: Detection & tracking on newest captured frame only
    # ------------------------------------------------------------------
    def _detection_loop(self) -> None:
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

            last_processed_id = frame_id
            wall_now = time.time()

            detections = self.detector.detect_and_track(frame)
            self._update_tracks_and_enqueue_ocr(frame, detections, wall_now)

            with self._lock:
                self._latest_detections = detections

            fps_counter += 1
            elapsed = time.monotonic() - fps_t0
            if elapsed >= 1.0:
                with self._lock:
                    self._detection_fps = round(fps_counter / elapsed, 1)
                fps_counter = 0
                fps_t0 = time.monotonic()
                self._cleanup_old_live_records(wall_now)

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
                live_dest = self.config.plates_dir / filename
                log_dest = self.config.log_plates_dir / filename

                if is_sharper or not live_dest.exists():
                    cv2.imwrite(str(live_dest), task.plate_crop)
                if is_sharper or not log_dest.exists():
                    cv2.imwrite(str(log_dest), task.plate_crop)

                with self._lock:
                    for target in (
                        self._vehicles.get(task.track_id),
                        self._vehicle_log.get(task.track_id),
                    ):
                        if target is not None:
                            target.plate_found = True
                            target.plate_state = plate_state
                            target.plate_text = plate_text
                            target.plate_confidence = round(plate_conf, 2)
                            target.plate_image = filename
                            target.log_plate_path = str(log_dest)
                    self.sheet_sync.mark_dirty()
            except Exception as exc:
                logger.warning("OCR worker error for track %d: %s", task.track_id, exc)
            finally:
                self._ocr_queue.task_done()

    def _update_tracks_and_enqueue_ocr(
        self,
        full_frame: np.ndarray,
        detections: List[VehicleDetection],
        wall_now: float,
    ) -> None:
        for det in detections:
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
                    with self._lock:
                        existing_rec = self._vehicles.get(det.track_id)
                        already_solid = (
                            existing_rec is not None
                            and existing_rec.plate_state == "read"
                            and existing_rec.plate_confidence >= 0.75
                        )
                    if not already_solid and pw >= 36:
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
                for store in (self._vehicles, self._vehicle_log):
                    existing = store.get(det.track_id)
                    if existing is None:
                        store[det.track_id] = TrackedVehicleRecord(
                            track_id=det.track_id,
                            type=det.vehicle_type,
                            plate_text="",
                            plate_state=STATE_LOOKING,
                            plate_found=plate_found,
                            plate_confidence=0.0,
                            plate_image=None,
                            log_plate_path=None,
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
                        existing.box_width = bw
                        existing.box_height = bh
                        if plate_found:
                            existing.plate_found = True
                            existing.plate_width = pw
                            existing.plate_height = ph
                        existing.confidence = round(det.confidence, 2)
                        existing.last_seen = wall_now
            if detections:
                self.sheet_sync.mark_dirty()

    def _annotate_frame(
        self, frame: np.ndarray, detections: List[VehicleDetection]
    ) -> np.ndarray:
        canvas = frame.copy()

        with self._lock:
            records_snapshot = dict(self._vehicles)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = TYPE_COLORS.get(det.vehicle_type, (255, 255, 255))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            rec = records_snapshot.get(det.track_id)
            label_parts = [f"{det.vehicle_type} #{det.track_id}"]
            if rec is not None:
                if rec.plate_state == "read" and rec.plate_text:
                    label_parts.append(rec.plate_text)
                elif rec.plate_state == "uncertain":
                    label_parts.append("?")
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

    def _cleanup_old_live_records(self, now: float) -> None:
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
                }
                for r in largest
            ]

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            records = list(self._vehicle_log.values())
            counters = {
                "tracked": len(records),
                "plates_found": sum(1 for r in records if r.plate_found),
                "plates_read": sum(1 for r in records if r.plate_state == "read"),
                "logged": len(self._vehicle_log),
            }
            return {
                "mode": self.video.mode,
                "source": str(self.config.video_source),
                "source_status": self.video.status_message,
                "fps": self._display_fps,
                "display_fps": self._display_fps,
                "detection_fps": self._detection_fps,
                "video_fps": round(self.video.video_fps, 2),
                "gpu": self.use_gpu,
                "timezone": self.tz_label,
                "sheet_sync": self.sheet_sync.get_status(),
                "counters": counters,
                "frame_width": self._frame_size[0],
                "frame_height": self._frame_size[1],
            }

    def _get_log_records_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(
                (asdict(r) for r in self._vehicle_log.values()),
                key=lambda d: d["first_seen"],
            )

    def export_excel_bytes(self) -> bytes:
        records = self._get_log_records_snapshot()
        return build_excel_bytes(records, self.tz, self.tz_label)

    def reset_live(self) -> None:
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
        self.detector.reset_types()
        for p in self.config.plates_dir.glob("plate_*.jpg"):
            p.unlink(missing_ok=True)

    def clear_log(self) -> None:
        self.reset_live()
        with self._lock:
            self._vehicle_log.clear()
        for p in self.config.log_plates_dir.glob("plate_*.jpg"):
            p.unlink(missing_ok=True)
