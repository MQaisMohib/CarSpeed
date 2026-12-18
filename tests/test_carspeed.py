"""Unit and integration tests for CarSpeed."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from config import Config
from core.ocr_reader import vote_plate_reads
from core.speed_estimator import SpeedEstimator


def test_vote_plate_reads_noisy_to_correct() -> None:
    """Noisy reads of one plate must vote to the single correct plate."""
    noisy_reads = [
        ("AB12CD", 0.85),
        ("AB1ZCD", 0.45),
        ("A812CD", 0.50),
        ("AB12C0", 0.40),
        ("AB12CD", 0.90),
        ("AB12CD", 0.82),
        ("AB12C", 0.30),  # wrong length, lower weight
    ]
    plate, conf = vote_plate_reads(noisy_reads)
    assert plate == "AB12CD"
    assert conf > 0.6


def test_speed_estimator_sliding_window_and_lines(tmp_path: Path) -> None:
    """Test 1.5s box-center window, diagonal scaling, <3km/h deadband, and exact line crossing."""
    est = SpeedEstimator(
        calibration_file=tmp_path / "cal.json",
        line_a=0.40,
        line_b=0.70,
        line_distance_m=10.0,
    )

    # 0. Before 0.5s of history -> "measuring" (never 0)
    t0 = 1000.0
    r_init = est.update(10, "car", (100, 100, 220, 200), 720, t0)
    assert r_init.speed_kmh is None
    assert r_init.display == "measuring"

    # 1. Stationary vehicle -> 0 km/h (< 3 km/h deadband)
    for i in range(6):
        r = est.update(1, "car", (100, 100, 220, 200), 720, t0 + i * 0.2)
    assert r.speed_kmh == 0.0
    assert r.display == "0 km/h"
    assert r.is_exact is False

    # 2. Moving vehicle at 100 px/s for 2 s -> non-zero speed within 5% of expected
    # Box 120x90 => diagonal = 150 px; car diagonal = 4.5 m => scale = 4.5/150 = 0.03 m/px
    # Expected speed = 100 px/s * 0.03 m/px * 3.6 = 10.8 km/h
    expected_kmh = 100.0 * (4.5 / 150.0) * 3.6
    r_mov = None
    for step in range(21):  # 0.0s .. 2.0s at 0.1s intervals
        dt = step * 0.1
        y = int(round(50 + 100.0 * dt))
        r_mov = est.update(2, "car", (200, y, 320, y + 90), 1000, t0 + dt)
    assert r_mov is not None and r_mov.speed_kmh is not None
    assert r_mov.speed_kmh > 0.0
    assert r_mov.speed_kmh == pytest.approx(expected_kmh, rel=0.05)
    assert r_mov.is_exact is False
    assert r_mov.display.startswith("~")
    assert r_mov.display.endswith("km/h")

    # 3. Crossing LINE_A (0.40 * 1000 = 400) and LINE_B (0.70 * 1000 = 700) in 1.0s -> 36 km/h exact
    est.update(3, "car", (200, 300, 300, 400), 1000, t0)       # cy = 350 (0.35)
    est.update(3, "car", (200, 400, 300, 500), 1000, t0 + 0.5) # cy = 450 (0.45, crossed LINE_A)
    r_exact = est.update(3, "car", (200, 700, 300, 800), 1000, t0 + 1.5)  # cy = 750 (0.75, crossed LINE_B, dt=1.0s)
    assert r_exact.is_exact is True
    assert r_exact.speed_kmh == pytest.approx(36.0, abs=0.2)
    assert r_exact.display == "36 km/h"


def test_app_demo_stream_tracking_and_source_switch(tmp_path: Path) -> None:
    """Confirm page loads, demo video streams, vehicles are tracked, speeds & side panel update."""
    demo_video = PROJECT_ROOT / "demo" / "demo.mp4"
    if not demo_video.exists():
        pytest.skip("demo/demo.mp4 not downloaded yet")

    cfg = Config(
        video_source="demo",
        demo_path=demo_video,
        calibration_file=tmp_path / "cal.json",
        plates_dir=tmp_path / "plates",
    )
    app = create_app(cfg, start_pipeline=True)
    pipeline = app.config["PIPELINE"]
    client = app.test_client()

    try:
        res = client.get("/")
        assert res.status_code == 200
        assert b"CarSpeed" in res.data

        # Wait up to 25s for frames and at least 1 tracked vehicle with speed
        deadline = time.monotonic() + 25.0
        vehicles = []
        while time.monotonic() < deadline:
            if pipeline.get_latest_jpeg() is not None:
                vehicles = client.get("/api/vehicles").get_json()["vehicles"]
                if any(v["speed_kmh"] is not None and v["speed_kmh"] > 0 for v in vehicles):
                    break
            time.sleep(0.3)

        assert pipeline.get_latest_jpeg() is not None
        assert len(vehicles) > 0, "Expected tracked vehicles from demo.mp4"
        assert any(v["speed_kmh"] is not None and v["speed_kmh"] > 0 for v in vehicles), "Expected speed > 0 for moving vehicles"

        status = client.get("/api/status").get_json()
        assert status["counters"]["tracked"] > 0
        assert status["counters"]["speeds"] > 0

        dbg = client.get("/api/debug").get_json()
        assert "top_vehicles" in dbg
        assert len(dbg["top_vehicles"]) > 0

        # Check MJPEG stream
        stream_res = client.get("/video_feed", buffered=False)
        assert stream_res.status_code == 200
        assert "multipart/x-mixed-replace" in stream_res.content_type
        chunk = next(stream_res.response)
        assert b"Content-Type: image/jpeg" in chunk
        stream_res.close()

        # Check POST /api/source switch
        sw_res = client.post(
            "/api/source",
            data=json.dumps({"mode": "demo"}),
            content_type="application/json",
        )
        assert sw_res.status_code == 200
        assert sw_res.get_json()["ok"] is True
    finally:
        pipeline.stop()
