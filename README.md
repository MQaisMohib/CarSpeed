# CarSpeed — Number Plate Logger

Real-time vehicle detection, tracking, license plate OCR, 1x smooth video playback, and Excel export dashboard built with Flask, OpenCV, Ultralytics YOLOv8, EasyOCR, and openpyxl.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running

By default (`SOURCE=demo`), `CarSpeed` downloads the demo video (`720p.mp4`) to `demo/demo.mp4` on first run and loops it at real 1x playback speed.

```powershell
# Default Demo mode
python app.py

# Webcam
$env:SOURCE="0"; python app.py

# RTSP camera or local video file
$env:SOURCE="rtsp://user:pass@192.168.1.50:554/stream1"; python app.py
```

Open `http://127.0.0.1:5000` in your browser. Use **Download Excel** to export the permanent vehicle log (`GET /api/export.xlsx`) and **Clear log** to reset it.

## Demo Video

- **Source URL**: `http://download.openalpr.com/bench/720p.mp4`
- **License**: OpenALPR public benchmark sample video (free for benchmarking & testing)
- **Specs**: `1280x720`, `29.98 FPS`, `37.5 s` daytime street-level traffic with front/rear license plates.

## Environment Settings

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SOURCE` | `demo` | `demo`, camera index (`0`), RTSP URL, or video file path. |
| `LOOP_VIDEO` | `true` | Loop video files automatically at EOF. |
| `DEMO_URL` | `http://download.openalpr.com/bench/720p.mp4` | Demo video URL downloaded to `demo/demo.mp4`. |
| `VEHICLE_MODEL` | `yolov8n.pt` | YOLOv8 model weights for vehicle detection. |
| `PLATE_MODEL` | `models/license_plate_detector.pt` | YOLOv8 license plate detector weights. |
| `IMGSZ` | `960` | Inference image size for vehicle detection. |
| `CONF_THRESHOLD` | `0.35` | Vehicle detection confidence threshold. |
| `PLATE_CONF_THRESHOLD` | `0.15` | Plate detection confidence threshold. |
| `PROCESS_WIDTH` | `1280` | Max width for downscaled vehicle detection copy. |
| `TIMEZONE` | *(local)* | IANA timezone name (e.g. `Asia/Karachi`). Defaults to machine local timezone. |
| `USE_GPU` | `auto` | `auto`, `true`, or `false`. |

## Limits

- If a plate is only a few pixels wide in the video, it cannot be read by any software.
- License plates are personal data, so follow local privacy rules.
