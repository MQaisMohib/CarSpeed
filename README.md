# CarSpeed

Real-time vehicle detection, tracking, license plate OCR, and speed estimation web dashboard built with Flask, OpenCV, Ultralytics YOLOv8, and EasyOCR.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running

By default (`SOURCE=demo`), `CarSpeed` downloads the sample traffic video (`vehicles-2.mp4`) to `demo/demo.mp4` on first run and loops it.

```powershell
# Default Demo mode
python app.py

# Webcam
$env:SOURCE="0"; python app.py

# RTSP camera or local video file
$env:SOURCE="rtsp://user:pass@192.168.1.50:554/stream1"; python app.py
```

Open `http://127.0.0.1:5000` in your browser. Use the **Demo / Camera** switch in the top bar (or `POST /api/source`) to toggle between the demo video and live camera.

## Environment Settings

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SOURCE` | `demo` | `demo`, camera index (`0`), RTSP URL, or video file path. |
| `LOOP_VIDEO` | `true` | Loop video files automatically at EOF. |
| `DEMO_URL` | `https://media.roboflow.com/supervision/video-examples/vehicles-2.mp4` | Demo video URL downloaded to `demo/demo.mp4`. |
| `VEHICLE_MODEL` | `yolov8n.pt` | YOLOv8 model weights for vehicle detection. |
| `PLATE_MODEL` | `models/license_plate_detector.pt` | Optional YOLOv8 license plate detector weights (falls back to OpenCV contour finder). |
| `IMGSZ` | `960` | Inference image size for vehicle detection. |
| `CONF_THRESHOLD` | `0.35` | Vehicle detection confidence threshold. |
| `PLATE_CONF_THRESHOLD` | `0.3` | Plate detection confidence threshold. |
| `METERS_PER_PIXEL` | `0` | Optional fixed ground scale (`> 0` overrides per-vehicle diagonal scaling). |
| `LINE_A` | `0.45` | Normalized Y (`0.0–1.0`) of upper speed calibration line. |
| `LINE_B` | `0.75` | Normalized Y (`0.0–1.0`) of lower speed calibration line. |
| `LINE_DISTANCE_M` | `10.0` | Real-world distance in meters between `LINE_A` and `LINE_B`. |
| `FRAME_SKIP` | `1` | Process every Nth frame. |
| `PROCESS_WIDTH` | `1280` | Max frame width before inference. |
| `USE_GPU` | `auto` | `auto`, `true`, or `false`. |

## Limits

- If a plate is only a few pixels wide in the video, it cannot be read by any software.
- `"~"` speeds are estimates (about +/- 30%). Exact speed needs calibrated lines.
- Speeds are not valid for law enforcement. Plates are personal data, so follow local privacy rules.
