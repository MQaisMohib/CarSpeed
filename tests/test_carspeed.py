"""Unit and integration tests for CarSpeed plate logger."""

from __future__ import annotations

import io
import json
import sys
import time
from datetime import date, time as dt_time
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from config import Config
from core.ocr_reader import vote_plate_reads
from core.video_source import VideoSource


def test_vote_plate_reads_noisy_to_correct() -> None:
    """Noisy reads of one plate must vote to the single correct plate."""
    noisy_reads = [
        ("AB12CD", 0.85),
        ("AB1ZCD", 0.45),
        ("A812CD", 0.50),
        ("AB12C0", 0.40),
        ("AB12CD", 0.90),
        ("AB12CD", 0.82),
        ("AB12C", 0.30),
    ]
    plate, conf = vote_plate_reads(noisy_reads)
    assert plate == "AB12CD"
    assert conf > 0.6


def test_1x_playback_pacing_10s_clip(tmp_path: Path) -> None:
    """Play a 10s synthetic clip (300 frames @ 30fps) and verify 10s +/- 3% elapsed."""
    clip = tmp_path / "clip10s.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(300):
        f = frame.copy()
        cv2.putText(f, str(i), (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(f)
    writer.release()

    vs = VideoSource(source=str(clip), loop_video=False)
    assert vs.start()
    t0 = time.perf_counter()
    try:
        while vs.status_message != "ended" and (time.perf_counter() - t0) < 15.0:
            time.sleep(0.02)
    finally:
        elapsed = time.perf_counter() - t0
        vs.stop()

    assert 9.7 <= elapsed <= 10.3, f"Expected 10.0s +/- 3%, got {elapsed:.3f}s"


def test_app_demo_stream_and_excel_export(tmp_path: Path) -> None:
    """Run demo video 30s, verify 1x display, plates, and Excel export with openpyxl."""
    demo_video = PROJECT_ROOT / "demo" / "demo.mp4"
    if not demo_video.exists():
        pytest.skip("demo/demo.mp4 not present")

    cfg = Config(
        video_source="demo",
        demo_path=demo_video,
        plates_dir=tmp_path / "plates",
        log_plates_dir=tmp_path / "log_plates",
    )
    app = create_app(cfg, start_pipeline=True)
    pipeline = app.config["PIPELINE"]
    client = app.test_client()

    try:
        res = client.get("/")
        assert res.status_code == 200
        assert b"Download Excel" in res.data

        # Run for 30 seconds so vehicles, plates, and permanent log populate
        time.sleep(30.0)

        status = client.get("/api/status").get_json()
        assert status["counters"]["tracked"] > 0
        assert status["counters"]["plates_found"] > 0
        assert status["display_fps"] > 15.0

        # Check MJPEG stream
        stream_res = client.get("/video_feed", buffered=False)
        assert stream_res.status_code == 200
        assert "multipart/x-mixed-replace" in stream_res.content_type
        chunk = next(stream_res.response)
        assert b"Content-Type: image/jpeg" in chunk
        stream_res.close()

        # Check Excel export
        xlsx_res = client.get("/api/export.xlsx")
        assert xlsx_res.status_code == 200
        wb = load_workbook(io.BytesIO(xlsx_res.data))
        ws = wb.active
        assert ws.freeze_panes == "A2"
        assert ws.max_row >= 2
        assert isinstance(ws.cell(row=2, column=7).value, date)
        assert isinstance(ws.cell(row=2, column=8).value, dt_time)
        assert "UTC" in str(ws.cell(row=2, column=11).value)
        assert len(ws._images) > 0

        # Check Clear log
        clr = client.post("/api/clear_log")
        assert clr.status_code == 200
        assert client.get("/api/status").get_json()["counters"]["logged"] == 0
    finally:
        pipeline.stop()
