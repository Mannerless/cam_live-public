# Local Multi-Camera Surveillance Pipeline & Active Feed Monitor

Production-grade local multi-camera pipeline and active feed monitoring watcher service built for Linux, with native support for local V4L2 webcams, USB mobile cameras (Android UVC and ADB streaming), and dedicated Night Vision / IR processing.

## Repository Privacy and Portability Requirement

This repository must never store personal or device-specific identifiers, including:

- email addresses
- local filesystem, home, or external-drive paths
- MAC addresses
- SSIDs
- private IP addresses

The software must automatically detect and adopt whatever device or environment it is placed onto at runtime. Camera nodes, USB devices, audio sources, storage directories, and service ports are resolved through runtime detection, repository-relative defaults, configuration, or environment variables. Hardcoded host-specific values are not allowed.

Optional runtime overrides:

```bash
export CAM_PRIMARY_VIDEO_DEVICE=""          # auto-detect first local V4L2 camera
export CAM_SECONDARY_VIDEO_DEVICE=""        # auto-detect USB/mobile UVC camera
export CAM_USB_VENDOR_ID=""                 # optional USB vendor filter
export CAM_USB_PRODUCT_IDS=""               # optional comma-separated product filters
export CAM_AUDIO_DEVICE=""                  # auto-detect host default input
export CAM_SNAPSHOTS_DIR="$PWD/snapshots"
export CAM_EVENTS_DIR="$PWD/events"
export CAM_RECORDINGS_DIR="$PWD/recordings"
export CAM_LOGS_DIR="$PWD/logs"
export CAM_HOST="0.0.0.0"
export CAM_PORT="8088"
```

---

## Hardware Integration Architecture

| Camera ID | Hardware / Source | Subsystem | Resolution / FPS | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`laptop`** | Runtime-detected local V4L2 webcam | Linux V4L2 (MJPEG) | 1280x720 @ 30 FPS | Primary local surveillance view |
| **`s24`** | Runtime-detected USB mobile camera | USB UVC / ADB Stream | 1280x720 @ 15–30 FPS | Mobile secondary optical angle |
| **`ir`** | Dedicated Night Vision / IR Engine | CLAHE / P-43 Phosphor LUT | 1280x720 @ 60–90 FPS | Low-light infrared & night tracking |
| **`composite`**| Multi-Camera Aggregator | Side-by-side / 2x2 HUD Grid | 1280x720 / 640x360 | Synchronized tactical situational view |

---

## Samsung Galaxy S24+ USB Operating Modes

### Option 1: Android 14 Native UVC Webcam Mode (Zero-Latency, Hardware-Direct)
1. Plug your Galaxy S24+ into the laptop via USB-C cable.
2. Pull down the Android notification drawer.
3. Tap **"Charging this device via USB"** / **"USB Settings"**.
4. Select **"Webcam"**.
5. Linux `uvcvideo` assigns a `/dev/video*` node at runtime and the pipeline transitions from standby to zero-latency V4L2 streaming instantly.

### Option 2: ADB Camera Streaming Mode
1. Enable **Developer Options** on your S24+ (Settings > About Phone > Software Information > tap "Build Number" 7 times).
2. Turn on **USB Debugging** in Developer Options.
3. Accept the RSA authorization prompt on the phone screen.
4. If running an IP camera application (IP Webcam, DroidCam, etc.), forward port 8080 (`adb forward tcp:8080 tcp:8080`). Direct screencap and camera polling auto-engages.

### Option 3: USB MTP Standby
When plugged in standard MTP file-transfer mode, the pipeline detects physical presence at runtime, presents real-time instructions on the live stream, and continuously polls for mode changes without crashing.

---

## Night Vision & Infrared Enhancement Engine

The digital IR processing engine operates at over 60–90 FPS with optimized 8-bit lookup tables:
- **`GREEN_PHOSPHOR`**: Military Gen-3 P-43 phosphor night vision green palette with unsharp-mask edge crispening.
- **`THERMAL_IRONBOW`**: Pseudocolor false-infrared thermal heat mapping (Inferno LUT) based on scene radiance gradients.
- **`IR_GRAYSCALE`**: Monochromatic active infrared sensor view with CLAHE dynamic range expansion.
- **`HIGH_GAIN`**: Low-light luminance boost preserving color saturation.
- **Auto-Night Trigger**: Evaluates scene luminance; if mean illuminance drops below threshold (< 35/255), flags low-light and auto-engages IR enhancement.

---

## Active Feed Watcher & Presence Monitor

Runs continuously in a decoupled thread inspecting all feeds at 10 Hz:
- **Background Subtraction**: Adaptive MOG2 background modeling with morphological noise suppression.
- **Motion Metrics**: Optical area change percentage (`motion_score`), sharpness (Laplacian variance), contrast (standard deviation), and mean luminance.
- **Presence Localization**: Tracks moving contours and paints tactical bounding boxes with corner crosshairs.
- **Event Archival**: Saves event snapshots with bounding box overlays to `events/` and updates live stamps in `snapshots/`.
- **Structured Logs**: Writes human-readable alerts to `logs/activity.log` and structured telemetry to `logs/events.jsonl`.

---

## Control & Operations CLI (`cam_ctl.sh`)

```bash
# Start background daemon and web dashboard
./cam_ctl.sh start

# Check real-time camera status and metrics
./cam_ctl.sh status

# Open interactive terminal HUD monitor
./cam_ctl.sh cli

# Trigger manual full-res snapshot across all cameras
./cam_ctl.sh snapshot

# Stop background service
./cam_ctl.sh stop

# Restart background service
./cam_ctl.sh restart

# Reset Samsung USB bus if desynced
./cam_ctl.sh s24-reset

# Trigger manual hardware hotplug rescan
./cam_ctl.sh rescan

# Follow live activity log stream
./cam_ctl.sh logs
```

---

## Tactical Web Dashboard

Access at **`http://localhost:8088`** from any browser.
- **Direct Live Stream URLs**:
  - Laptop: `http://localhost:8088/stream/laptop`
  - Galaxy S24+: `http://localhost:8088/stream/s24`
  - Night Vision / IR: `http://localhost:8088/stream/ir`
  - Composite Multi-View: `http://localhost:8088/stream/composite`
- **REST Endpoints**:
  - `GET /api/status`: JSON telemetry across all sensors
  - `POST /api/rescan`: Trigger immediate hardware probe & device reconnection
  - `POST /api/night_mode`: `{"camera_id": "ir", "mode": "THERMAL_IRONBOW"}`
  - `POST /api/snapshot`: Trigger instant manual snapshot
  - `GET /snapshots/<file>`: Retrieve latest snapshots

---

## Storage Directories

By default, operational files stay inside the repository:

- `snapshots/`
- `events/`
- `recordings/`
- `logs/`

Override any of those locations with environment variables when you want them on another disk:

```bash
export CAM_SNAPSHOTS_DIR="$PWD/snapshots"
export CAM_EVENTS_DIR="$PWD/events"
export CAM_RECORDINGS_DIR="$PWD/recordings"
export CAM_LOGS_DIR="$PWD/logs"
export CAM_AUDIO_DEVICE="default"
```

---

## Running Verification Tests

```bash
cd cam_live
./.venv/bin/pytest -v
```
Automated unit and regression tests cover capture pipelines, hotplug transitions, frame pacing, night vision transformations, motion & presence state machines, and REST APIs.
