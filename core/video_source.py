"""Thread-safe video source reader with exact 1x perf_counter pacing and frame drop."""

from __future__ import annotations

import logging
import math
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def ensure_demo_video(demo_path: Path, demo_url: str) -> Path:
    """Download the demo video on first run if it does not already exist."""
    if demo_path.exists() and demo_path.stat().st_size > 10_000:
        return demo_path
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = demo_path.with_suffix(".mp4.tmp")
    logger.info("Downloading demo video from %s to %s...", demo_url, demo_path)
    urllib.request.urlretrieve(demo_url, str(tmp_path))
    tmp_path.replace(demo_path)
    logger.info("Demo video downloaded (%d bytes).", demo_path.stat().st_size)
    return demo_path


class VideoSource:
    """Reads frames in a background thread at real 1x playback rate for files."""

    def __init__(
        self,
        source: Union[int, str],
        loop_video: bool = True,
        demo_path: Optional[Path] = None,
        demo_url: str = "",
    ) -> None:
        self.raw_source = source
        self.loop_video = loop_video
        self.demo_path = demo_path or Path("demo/demo.mp4")
        self.demo_url = demo_url

        self.source: Union[int, str] = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._is_file = False
        self._source_fps: float = 25.0
        self.status_message: str = "initializing"
        self.mode: str = "demo" if str(source).lower() == "demo" else "camera"

    @property
    def is_file(self) -> bool:
        return self._is_file

    @property
    def video_fps(self) -> float:
        return self._source_fps

    def _resolve_source(self, raw: Union[int, str]) -> Union[int, str]:
        if isinstance(raw, str) and raw.strip().lower() == "demo":
            self.mode = "demo"
            self.loop_video = True
            return str(ensure_demo_video(self.demo_path, self.demo_url))
        self.mode = "camera"
        return raw

    @staticmethod
    def _check_is_file(source: Union[int, str]) -> bool:
        if isinstance(source, int):
            return False
        s = str(source).lower()
        if s.startswith(("rtsp://", "http://", "https://")):
            return False
        return Path(str(source)).exists()

    def start(self) -> bool:
        self._running = True
        ok = self._open_resolved(self.raw_source)
        self._thread = threading.Thread(
            target=self._reader_loop, name="video-capture", daemon=True
        )
        self._thread.start()
        return ok

    def switch_source(self, new_source: Union[int, str]) -> bool:
        """Switch video input live between 'demo', webcam index, or URL/path."""
        self.raw_source = new_source
        with self._lock:
            self._latest_frame = None
        return self._open_resolved(new_source)

    def _open_resolved(self, raw: Union[int, str]) -> bool:
        try:
            resolved = self._resolve_source(raw)
        except Exception as exc:
            self.status_message = f"failed to prepare source: {exc}"
            logger.error(self.status_message)
            return False

        self.source = resolved
        self._is_file = self._check_is_file(resolved)
        return self._open()

    def _open(self) -> bool:
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                self.status_message = f"failed to open source: {self.source}"
                logger.error(self.status_message)
                return False

            raw_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if (
                raw_fps is None
                or math.isnan(raw_fps)
                or raw_fps <= 0.0
                or raw_fps > 120.0
            ):
                logger.warning(
                    "Invalid/bad FPS reported (%.4f) for %s; assuming 25.0 FPS.",
                    raw_fps if raw_fps is not None else 0.0,
                    self.source,
                )
                self._source_fps = 25.0
            else:
                self._source_fps = float(raw_fps)

            self.status_message = "streaming"
            logger.info("Opened video source %s (%.2f FPS)", self.source, self._source_fps)
            return True

    def _reader_loop(self) -> None:
        start_time = time.perf_counter()
        frame_idx = 0

        while self._running:
            if self._is_file:
                fps = self._source_fps
                frame_interval = 1.0 / fps
                target_time = start_time + (frame_idx / fps)
                now = time.perf_counter()

                # Never play faster than real time
                if now < target_time:
                    time.sleep(target_time - now)
                    now = time.perf_counter()

                with self._cap_lock:
                    cap = self._cap
                    if cap is None or not cap.isOpened():
                        ok = False
                        frame = None
                    else:
                        # If behind by > 1 frame, drop frames with grab() to catch up
                        while now - (start_time + (frame_idx / fps)) > frame_interval:
                            grabbed = cap.grab()
                            if not grabbed:
                                if self.loop_video:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                    start_time = time.perf_counter()
                                    frame_idx = 0
                                    break
                                else:
                                    break
                            frame_idx += 1

                        ok, frame = cap.read()
                        if (not ok or frame is None) and self.loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            start_time = time.perf_counter()
                            frame_idx = 0
                            ok, frame = cap.read()

                if not ok or frame is None:
                    self.status_message = "ended"
                    time.sleep(0.05)
                    continue

                frame_idx += 1
            else:
                with self._cap_lock:
                    cap = self._cap
                    if cap is None or not cap.isOpened():
                        ok = False
                        frame = None
                    else:
                        ok, frame = cap.read()

                if not ok or frame is None:
                    self.status_message = "reconnecting"
                    time.sleep(1.0)
                    self._open()
                    start_time = time.perf_counter()
                    frame_idx = 0
                    continue

            with self._lock:
                self._frame_id += 1
                self._latest_frame = frame
                self.status_message = "streaming"

    def read(self) -> Tuple[int, Optional[np.ndarray]]:
        """Return (frame_id, full_res_frame_copy)."""
        with self._lock:
            if self._latest_frame is None:
                return 0, None
            return self._frame_id, self._latest_frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
