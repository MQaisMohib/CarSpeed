"""Flask entry point for CarSpeed plate logger."""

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
                time.sleep(0.025)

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

    @app.route("/api/export.xlsx")
    def api_export_excel() -> Response:
        xlsx_bytes = pipeline.export_excel_bytes()
        return Response(
            xlsx_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": 'attachment; filename="vehicle_plate_log.xlsx"'
            },
        )

    @app.route("/api/clear_log", methods=["POST"])
    def api_clear_log() -> Response:
        pipeline.clear_log()
        return jsonify({"ok": True})

    @app.route("/api/reset", methods=["POST"])
    def api_reset() -> Response:
        pipeline.reset_live()
        return jsonify({"ok": True})

    @app.route("/plates/<path:filename>")
    def serve_plate(filename: str) -> Response:
        return send_from_directory(cfg.plates_dir, filename)

    return app


if __name__ == "__main__":
    cfg = Config()
    application = create_app(cfg, start_pipeline=True)
    logger.info("Starting CarSpeed Plate Logger on http://%s:%s", cfg.host, cfg.port)
    try:
        application.run(host=cfg.host, port=cfg.port, threaded=True, use_reloader=False)
    finally:
        application.config["PIPELINE"].stop()
