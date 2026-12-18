"""Flask entry point for CarSpeed."""

from __future__ import annotations

import logging
import time
from typing import Generator, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from config import Config
from core.pipeline import TrafficPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _placeholder_jpeg(message: str = "Waiting for video stream...") -> bytes:
    img = np.zeros((480, 854, 3), dtype=np.uint8)
    img[:] = (15, 23, 42)
    cv2.putText(
        img,
        message,
        (40, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (148, 163, 184),
        2,
        cv2.LINE_AA,
    )
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def create_app(config: Optional[Config] = None, start_pipeline: bool = True) -> Flask:
    cfg = config or Config()
    app = Flask(__name__)
    pipeline = TrafficPipeline(cfg)
    app.config["PIPELINE"] = pipeline
    app.config["CFG"] = cfg

    if start_pipeline:
        pipeline.start()

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed() -> Response:
        def generate() -> Generator[bytes, None, None]:
            while True:
                frame_bytes = pipeline.get_latest_jpeg()
                if frame_bytes is None:
                    frame_bytes = _placeholder_jpeg(
                        f"Source ({cfg.video_source}): {pipeline.video.status_message}"
                    )
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.03)

        return Response(
            generate(), mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/api/vehicles")
    def api_vehicles() -> Response:
        return jsonify({"vehicles": pipeline.get_vehicles()})

    @app.route("/api/status")
    def api_status() -> Response:
        return jsonify(pipeline.get_status())

    @app.route("/api/debug")
    def api_debug() -> Response:
        return jsonify({"top_vehicles": pipeline.get_debug_info()})

    @app.route("/api/source", methods=["POST"])
    def api_source() -> Response:
        data = request.get_json(silent=True) or {}
        mode = str(data.get("mode", "")).strip().lower()
        source = data.get("source")

        if mode == "demo":
            target = "demo"
        elif mode == "camera":
            target = str(source).strip() if source is not None and str(source).strip() else "0"
        elif source is not None and str(source).strip():
            target = str(source).strip()
        else:
            return jsonify({"error": "Provide mode ('demo'|'camera') or source."}), 400

        ok = pipeline.switch_source(target)
        return jsonify({"ok": ok, "status": pipeline.get_status()})

    @app.route("/api/calibration", methods=["GET", "POST"])
    def api_calibration() -> Response:
        if request.method == "GET":
            return jsonify(pipeline.get_status()["calibration"])

        data = request.get_json(silent=True) or {}
        try:
            line_a = float(data.get("line_a", cfg.line_a))
            line_b = float(data.get("line_b", cfg.line_b))
            line_distance_m = float(data.get("line_distance_m", cfg.line_distance_m))
            pipeline.set_line_calibration(line_a, line_b, line_distance_m)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "calibration": pipeline.get_status()["calibration"]})

    @app.route("/api/reset", methods=["POST"])
    def api_reset() -> Response:
        pipeline.reset()
        return jsonify({"ok": True})

    @app.route("/plates/<path:filename>")
    def serve_plate(filename: str) -> Response:
        return send_from_directory(cfg.plates_dir, filename)

    return app


if __name__ == "__main__":
    cfg = Config()
    application = create_app(cfg, start_pipeline=True)
    logger.info("Starting CarSpeed on http://%s:%s", cfg.host, cfg.port)
    try:
        application.run(host=cfg.host, port=cfg.port, threaded=True, use_reloader=False)
    finally:
        application.config["PIPELINE"].stop()
