"""Flask Web Dashboard and Streaming Server for Multi-Camera Pipeline.

Provides low-latency MJPEG video streams, REST API for telemetry/events,
and a tactical dark-theme responsive surveillance monitoring dashboard.
"""

import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Generator

import cv2
from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory
import numpy as np

from config import AppConfig, DEFAULT_CONFIG
from manager import CameraManager
from night_vision import NightVisionMode


def create_app(manager: CameraManager, config: AppConfig = DEFAULT_CONFIG) -> Flask:
    app = Flask(__name__)
    app.logger.setLevel(logging.WARNING)

    # Disable werkzeug access logs to avoid spamming console
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    def generate_mjpeg(camera_id: str) -> Generator[bytes, None, None]:
        """Yields multipart MJPEG frame stream."""
        cam = manager.get_camera(camera_id)
        try:
            while True:
                if not cam:
                    time.sleep(0.5)
                    continue

                ret, frame, _ = cam.get_frame(apply_night_vision=True)
                if not ret or frame is None:
                    time.sleep(0.04)
                    continue

                # Scale for streaming efficiency
                sh, sw = config.web.stream_height, config.web.stream_width
                h, w = frame.shape[:2]
                if w > sw:
                    target_w = sw
                    target_h = int(h * (sw / w))
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

                ret_enc, jpeg = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.web.mjpeg_quality]
                )
                if not ret_enc:
                    time.sleep(0.04)
                    continue

                frame_bytes = jpeg.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.033)  # Cap stream ~30 FPS
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            return

    def generate_composite_mjpeg() -> Generator[bytes, None, None]:
        """Yields composite multi-camera stream."""
        try:
            while True:
                cams = [manager.laptop_cam, manager.s24_cam, manager.ir_cam]
                frames = []
                for c in cams:
                    ret, f, _ = c.get_frame(apply_night_vision=True)
                    if ret and f is not None:
                        frames.append(f)

                if frames:
                    comp = manager.monitor._build_composite_grid(frames)
                    if comp is not None:
                        ret_enc, jpeg = cv2.imencode(
                            ".jpg", comp, [cv2.IMWRITE_JPEG_QUALITY, config.web.mjpeg_quality]
                        )
                        if ret_enc:
                            yield (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                            )
                time.sleep(0.04)
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            return

    @app.route("/")
    def index():
        return render_template_string(DASHBOARD_HTML_TEMPLATE, config=config)

    @app.route("/stream/<camera_id>")
    def stream_camera(camera_id: str):
        if camera_id == "composite":
            return Response(
                generate_composite_mjpeg(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )
        cam = manager.get_camera(camera_id)
        if not cam:
            return jsonify({"error": f"Camera '{camera_id}' not found"}), 404
        return Response(
            generate_mjpeg(camera_id),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/status")
    def api_status():
        return jsonify(manager.get_system_status())

    @app.route("/api/rescan", methods=["POST"])
    def api_rescan():
        res = manager.rescan_hardware()
        res["system_status"] = manager.get_system_status()
        return jsonify(res)

    @app.route("/api/night_mode", methods=["POST"])
    def api_night_mode():
        data = request.get_json(force=True, silent=True) or {}
        camera_id = data.get("camera_id", "ir")
        mode = data.get("mode", "GREEN_PHOSPHOR")
        success = manager.set_night_mode(camera_id, mode)
        if success:
            return jsonify({"status": "ok", "camera_id": camera_id, "mode": mode})
        return jsonify({"error": "Failed to update night vision mode"}), 400

    @app.route("/api/s24/facing", methods=["POST"])
    def api_s24_facing():
        data = request.get_json(force=True, silent=True) or {}
        facing = data.get("facing", "rear")
        success = manager.set_s24_lens_facing(facing)
        return jsonify({"status": "ok" if success else "error", "facing": facing})

    @app.route("/api/snapshot", methods=["POST"])
    def api_snapshot():
        data = request.get_json(force=True, silent=True) or {}
        camera_id = data.get("camera_id")
        results = manager.trigger_snapshot(camera_id)
        urls = {cid: f"/snapshots/{Path(p).name}" for cid, p in results.items()}
        return jsonify({"status": "ok", "snapshots": urls})

    @app.route("/snapshots/<path:filename>")
    def serve_snapshot(filename: str):
        return send_from_directory(config.snapshots_dir, filename)

    @app.route("/events/<path:filename>")
    def serve_event_image(filename: str):
        return send_from_directory(config.events_dir, filename)

    @app.route("/api/audio/status")
    def api_audio_status():
        return jsonify(manager.audio_recorder.get_status())

    @app.route("/api/recordings")
    def api_recordings():
        return jsonify(manager.list_audio_recordings())

    @app.route("/recordings/<path:filename>")
    def serve_recording(filename: str):
        return send_from_directory(config.recordings_dir, filename)

    @app.route("/api/audio/toggle", methods=["POST"])
    def api_audio_toggle():
        manager.toggle_audio_recording()
        return jsonify({"status": "ok", "recording": manager.audio_recorder.is_recording()})

    @app.route("/api/clear_events", methods=["POST"])
    def api_clear_events():
        manager.clear_events()
        return jsonify({"status": "ok", "message": "Activity log and screen cleared"})

    return app


DASHBOARD_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Cam Tactical Feed Monitor</title>
    <style>
        :root {
            --bg-primary: #0a0d14;
            --bg-secondary: #121824;
            --bg-panel: #172131;
            --border-color: #24344d;
            --accent-green: #00ff88;
            --accent-cyan: #00d9ff;
            --accent-orange: #ff9d00;
            --accent-red: #ff3366;
            --text-main: #e2e8f0;
            --text-dim: #8ba2c4;
            --font-mono: "JetBrains Mono", "Courier New", monospace;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background-color: var(--bg-primary);
            color: var(--text-main);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }

        header {
            background-color: var(--bg-secondary);
            border-bottom: 1px solid var(--border-color);
            padding: 12px 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header-title {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .pulse-dot {
            width: 12px;
            height: 12px;
            background-color: var(--accent-green);
            border-radius: 50%;
            box-shadow: 0 0 10px var(--accent-green);
            animation: pulse 1.5s infinite;
        }

        @keyframes pulse {
            0% { transform: scale(0.95); opacity: 0.8; }
            50% { transform: scale(1.2); opacity: 1; }
            100% { transform: scale(0.95); opacity: 0.8; }
        }

        h1 {
            font-size: 1.25rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            font-weight: 700;
            color: var(--accent-cyan);
        }

        .header-actions {
            display: flex;
            gap: 12px;
        }

        .btn {
            background-color: var(--bg-panel);
            color: var(--text-main);
            border: 1px solid var(--border-color);
            padding: 8px 16px;
            border-radius: 4px;
            font-size: 0.85rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .btn:hover {
            border-color: var(--accent-cyan);
            color: var(--accent-cyan);
            box-shadow: 0 0 8px rgba(0, 217, 255, 0.3);
        }

        .btn-alert {
            background-color: rgba(255, 51, 102, 0.15);
            border-color: var(--accent-red);
            color: var(--accent-red);
        }

        .btn-alert:hover {
            background-color: var(--accent-red);
            color: #fff;
            box-shadow: 0 0 12px var(--accent-red);
        }

        main {
            flex: 1;
            padding: 20px;
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            transition: all 0.2s ease;
        }

        main.logs-hidden {
            grid-template-columns: 1fr;
        }

        main.logs-hidden .telemetry-panel {
            display: none !important;
        }

        @media (max-width: 1024px) {
            main {
                grid-template-columns: 1fr;
            }
        }

        .video-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
        }

        @media (max-width: 768px) {
            .video-grid {
                grid-template-columns: 1fr;
            }
        }

        .cam-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            position: relative;
        }

        .cam-header {
            background-color: var(--bg-panel);
            padding: 8px 14px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            font-family: var(--font-mono);
            font-size: 0.8rem;
        }

        .cam-name {
            font-weight: bold;
            color: var(--accent-cyan);
        }

        .cam-badge {
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 0.75rem;
            font-weight: bold;
            text-transform: uppercase;
        }

        .badge-streaming {
            background: rgba(0, 255, 136, 0.15);
            color: var(--accent-green);
            border: 1px solid var(--accent-green);
        }

        .badge-standby {
            background: rgba(255, 157, 0, 0.15);
            color: var(--accent-orange);
            border: 1px solid var(--accent-orange);
        }

        .badge-presence {
            background: rgba(255, 51, 102, 0.2);
            color: var(--accent-red);
            border: 1px solid var(--accent-red);
            animation: pulse 1s infinite;
        }

        .cam-viewport {
            position: relative;
            background-color: #000;
            width: 100%;
            padding-top: 56.25%; /* 16:9 Aspect Ratio */
            overflow: hidden;
        }

        .cam-viewport img {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
        }

        .cam-controls {
            padding: 8px 14px;
            background-color: var(--bg-panel);
            border-top: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
        }

        .select-mode {
            background: var(--bg-secondary);
            color: var(--text-main);
            border: 1px solid var(--border-color);
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
        }

        .telemetry-panel {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .panel-header {
            background-color: var(--bg-panel);
            padding: 12px 16px;
            border-bottom: 1px solid var(--border-color);
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.85rem;
            color: var(--accent-cyan);
            letter-spacing: 0.05em;
        }

        .events-list {
            flex: 1;
            overflow-y: auto;
            max-height: 480px;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .event-card {
            background-color: var(--bg-panel);
            border-left: 3px solid var(--accent-cyan);
            padding: 10px;
            border-radius: 0 4px 4px 0;
            font-size: 0.8rem;
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .event-card.event-presence {
            border-left-color: var(--accent-red);
            background-color: rgba(255, 51, 102, 0.08);
        }

        .event-time {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            color: var(--text-dim);
        }

        .event-desc {
            font-weight: 600;
        }

        .status-footer {
            background-color: var(--bg-secondary);
            border-top: 1px solid var(--border-color);
            padding: 10px 24px;
            font-size: 0.8rem;
            color: var(--text-dim);
            display: flex;
            justify-content: space-between;
            font-family: var(--font-mono);
        }

        /* Modal Styles */
        .modal-backdrop {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.75);
            backdrop-filter: blur(4px);
            z-index: 9999;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .modal-content {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            width: 90%;
            max-width: 720px;
            max-height: 85vh;
            display: flex;
            flex-direction: column;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6);
            overflow: hidden;
        }

        .modal-header {
            background-color: var(--bg-panel);
            padding: 14px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
        }

        .modal-close-btn {
            background: none;
            border: none;
            color: var(--text-dim);
            font-size: 1.5rem;
            line-height: 1;
            cursor: pointer;
            transition: color 0.2s;
        }

        .modal-close-btn:hover {
            color: var(--accent-red);
        }

        .modal-body {
            padding: 16px 20px;
            overflow-y: auto;
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .audio-control-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 14px;
            background: var(--bg-primary);
            border: 1px solid var(--border-color);
            border-radius: 4px;
        }

        .recordings-table-container {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-height: 380px;
            overflow-y: auto;
        }

        .recording-row {
            background: var(--bg-panel);
            border: 1px solid var(--border-color);
            border-radius: 4px;
            padding: 10px 14px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: border-color 0.2s;
        }

        .recording-row:hover {
            border-color: var(--accent-cyan);
        }

        .recording-meta {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .recording-name {
            font-family: var(--font-mono);
            font-size: 0.8rem;
            color: var(--text-main);
            font-weight: 600;
        }

        .recording-details {
            font-family: var(--font-mono);
            font-size: 0.7rem;
            color: var(--text-dim);
        }

        .recording-actions {
            display: flex;
            gap: 8px;
        }
    </style>
</head>
<body>
    <header>
        <div class="header-title">
            <div class="pulse-dot"></div>
            <h1>Surveillance HUD // Multi-Camera Engine</h1>
        </div>
        <div class="header-actions">
            <span id="badge-audio" class="cam-badge badge-streaming" style="display:flex; align-items:center; gap:6px; cursor:pointer;" onclick="openAudioModal()" title="Microphone recording silent background AAC">
                <span class="pulse-dot" style="width:8px; height:8px; background:var(--accent-orange);"></span>
                <span id="audio-status-text">MIC: SILENT REC</span>
            </span>
            <button class="btn" onclick="openAudioModal()">Audio Recordings</button>
            <button id="btn-toggle-logs" class="btn" onclick="toggleLogPanel()">Show Logs</button>
            <button class="btn" onclick="captureSnapshot()">Instant Snapshot</button>
            <button class="btn btn-alert" onclick="refreshHardware()">Rescan Hardware</button>
        </div>
    </header>

    <main class="logs-hidden">
        <div class="video-grid">
            <!-- Laptop Camera Feed -->
            <div class="cam-card">
                <div class="cam-header">
                    <span class="cam-name">PRIMARY WEBCAM</span>
                    <span id="badge-laptop" class="cam-badge badge-streaming">STREAMING</span>
                </div>
                <div class="cam-viewport">
                    <img id="stream-laptop" src="/stream/laptop" alt="Laptop Stream">
                </div>
                <div class="cam-controls">
                    <span id="metrics-laptop">1280x720 | 30 FPS</span>
                    <div>
                        <label>NV Mode: </label>
                        <select class="select-mode" onchange="setNightMode('laptop', this.value)">
                            <option value="OFF">Original Color</option>
                            <option value="GREEN_PHOSPHOR">Green Phosphor NVG</option>
                            <option value="THERMAL_IRONBOW">Thermal Ironbow</option>
                            <option value="IR_GRAYSCALE">IR Grayscale</option>
                            <option value="HIGH_GAIN">High Gain Amplified</option>
                        </select>
                    </div>
                </div>
            </div>

            <!-- Samsung Galaxy S24+ USB Feed -->
            <div class="cam-card">
                <div class="cam-header">
                    <span class="cam-name">USB MOBILE CAMERA</span>
                    <span id="badge-s24" class="cam-badge badge-standby">POLLING</span>
                </div>
                <div class="cam-viewport">
                    <img id="stream-s24" src="/stream/s24" alt="Samsung S24+ Stream">
                </div>
                <div class="cam-controls">
                    <span id="metrics-s24">USB Mode: Polling</span>
                    <div style="display:flex; gap:8px; align-items:center;">
                        <div>
                            <label>Lens: </label>
                            <select id="select-s24-facing" class="select-mode" onchange="setS24Facing(this.value)">
                                <option value="rear" selected>Rear Main Sensor</option>
                                <option value="front">Front Selfie Sensor</option>
                            </select>
                        </div>
                        <div>
                            <label>NV Mode: </label>
                            <select class="select-mode" onchange="setNightMode('s24', this.value)">
                                <option value="OFF">Original Color</option>
                                <option value="GREEN_PHOSPHOR">Green Phosphor NVG</option>
                                <option value="THERMAL_IRONBOW">Thermal Ironbow</option>
                                <option value="IR_GRAYSCALE">IR Grayscale</option>
                                <option value="HIGH_GAIN">High Gain Amplified</option>
                            </select>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Dedicated Night Vision / IR Feed -->
            <div class="cam-card">
                <div class="cam-header">
                    <span class="cam-name">NIGHT VISION / IR FEED</span>
                    <span id="badge-ir" class="cam-badge badge-streaming">ENHANCED</span>
                </div>
                <div class="cam-viewport">
                    <img id="stream-ir" src="/stream/ir" alt="Night Vision Stream">
                </div>
                <div class="cam-controls">
                    <span id="metrics-ir">IR Processing Active</span>
                    <div>
                        <label>Filter: </label>
                        <select class="select-mode" onchange="setNightMode('ir', this.value)">
                            <option value="GREEN_PHOSPHOR" selected>Gen-3 Green Phosphor</option>
                            <option value="THERMAL_IRONBOW">Thermal Heatmap Ironbow</option>
                            <option value="IR_GRAYSCALE">Monochrome IR Sensor</option>
                            <option value="HIGH_GAIN">High Gain Low-Light Boost</option>
                            <option value="OFF">Raw Stream</option>
                        </select>
                    </div>
                </div>
            </div>

            <!-- Composite Grid Stream -->
            <div class="cam-card">
                <div class="cam-header">
                    <span class="cam-name">COMPOSITE MULTI-VIEW HUD</span>
                    <span class="cam-badge badge-streaming">SYNCHRONIZED</span>
                </div>
                <div class="cam-viewport">
                    <img id="stream-composite" src="/stream/composite" alt="Composite Grid">
                </div>
                <div class="cam-controls">
                    <span>All Available Sensors Aggregated</span>
                    <button class="btn" style="padding: 2px 8px; font-size: 0.75rem;" onclick="captureSnapshot()">Snap Grid</button>
                </div>
            </div>
        </div>

        <!-- Telemetry & Event Log -->
        <div class="telemetry-panel">
            <div class="panel-header" style="display:flex; justify-content:space-between; align-items:center;">
                <span>Real-time Activity & Presence Log</span>
                <button class="btn" style="padding: 3px 8px; font-size: 0.7rem;" onclick="clearEventLogs()" title="Wipe event log cards from screen">Clear Screen</button>
            </div>
            <div id="events-container" class="events-list">
                <div class="event-card">
                    <div class="event-time">System Ready</div>
                    <div class="event-desc">Screen cleared. Monitoring active sensors silently.</div>
                </div>
            </div>
        </div>
    </main>

    <footer class="status-footer">
        <span id="footer-system">PIPELINE: ACTIVE | V4L2 + USB SUBSYSTEM</span>
        <span id="footer-time">TIME: --:--:--</span>
    </footer>

    <script>
        function updateTime() {
            const now = new Date();
            document.getElementById('footer-time').textContent = 'TIME: ' + now.toLocaleTimeString() + ' (UTC' + (now.getTimezoneOffset()/-60 >= 0 ? '+' : '') + (now.getTimezoneOffset()/-60) + ')';
        }
        setInterval(updateTime, 1000);
        updateTime();

        async function pollTelemetry() {
            try {
                const res = await fetch('/api/status');
                if (!res.ok) return;
                const data = await res.json();

                // Update Camera Badges & Info
                for (const [camId, info] of Object.entries(data.cameras || {})) {
                    const badge = document.getElementById(`badge-${camId}`);
                    const metrics = document.getElementById(`metrics-${camId}`);
                    if (badge) {
                        badge.textContent = info.state || info.status;
                        if (info.has_presence) {
                            badge.className = 'cam-badge badge-presence';
                        } else if (info.status === 'STREAMING') {
                            badge.className = 'cam-badge badge-streaming';
                        } else {
                            badge.className = 'cam-badge badge-standby';
                        }
                    }
                    if (metrics) {
                        metrics.textContent = `${info.resolution[0]}x${info.resolution[1]} | ${info.fps} FPS | Lum: ${info.luminance}`;
                    }
                }

                // Update Event Log
                const container = document.getElementById('events-container');
                if (container) {
                    if (data.recent_events && data.recent_events.length > 0) {
                        let html = '';
                        for (const evt of data.recent_events) {
                            const isPresence = evt.event_type === 'ACTIVE_PRESENCE';
                            html += `
                                <div class="event-card ${isPresence ? 'event-presence' : ''}">
                                    <div class="event-time">[${evt.iso_time}] ${evt.camera_name}</div>
                                    <div class="event-desc">${evt.description}</div>
                                </div>
                            `;
                        }
                        container.innerHTML = html;
                    } else {
                        container.innerHTML = `
                            <div class="event-card">
                                <div class="event-time">System Ready</div>
                                <div class="event-desc">Screen cleared. Feed is quiet. Monitoring active sensors.</div>
                            </div>
                        `;
                    }
                }

                // Update Audio Status
                if (data.audio) {
                    const audioBadge = document.getElementById('badge-audio');
                    const audioText = document.getElementById('audio-status-text');
                    const modalStatus = document.getElementById('modal-audio-status');
                    if (data.audio.recording) {
                        const mins = Math.floor(data.audio.uptime_seconds / 60);
                        const secs = data.audio.uptime_seconds % 60;
                        const timeStr = `${mins}m ${secs}s`;
                        if (audioText) audioText.textContent = `MIC: SILENT REC (${timeStr})`;
                        if (audioBadge) {
                            audioBadge.className = 'cam-badge badge-streaming';
                            audioBadge.title = `Silent mic capture (${data.audio.codec} 128k)`;
                        }
                        if (modalStatus) modalStatus.textContent = `Status: RECORDING (${timeStr}) • Zero speaker loopback`;
                    } else {
                        if (audioText) audioText.textContent = 'MIC: STOPPED';
                        if (audioBadge) audioBadge.className = 'cam-badge badge-standby';
                        if (modalStatus) modalStatus.textContent = 'Status: IDLE (Paused)';
                    }
                }
            } catch (e) {
                console.warn('Telemetry poll error', e);
            }
        }
        setInterval(pollTelemetry, 1500);

        function openAudioModal() {
            document.getElementById('audio-modal').style.display = 'flex';
            fetchRecordings();
        }

        function closeAudioModal() {
            document.getElementById('audio-modal').style.display = 'none';
            const player = document.getElementById('audio-player');
            if (player) player.pause();
        }

        function handleModalBackdrop(event) {
            if (event.target.id === 'audio-modal') {
                closeAudioModal();
            }
        }

        function playRecording(url, filename) {
            const container = document.getElementById('now-playing-container');
            const player = document.getElementById('audio-player');
            const filenameSpan = document.getElementById('playing-filename');
            container.style.display = 'block';
            filenameSpan.textContent = filename;
            player.src = url;
            player.play();
        }

        async function fetchRecordings() {
            try {
                const res = await fetch('/api/recordings');
                if (!res.ok) return;
                const items = await res.json();
                const list = document.getElementById('recordings-list');
                if (!items || items.length === 0) {
                    list.innerHTML = '<div style="color:var(--text-dim); font-size:0.8rem; padding:16px; text-align:center;">No recordings captured yet. Audio segments appear as they finish.</div>';
                    return;
                }

                let html = '';
                for (const item of items) {
                    const downloadUrl = `/recordings/${encodeURIComponent(item.filename)}`;
                    html += `
                        <div class="recording-row">
                            <div class="recording-meta">
                                <span class="recording-name">${item.filename}</span>
                                <span class="recording-details">${item.created_time} • ${item.size_mb} MB</span>
                            </div>
                            <div class="recording-actions">
                                <button class="btn" style="padding:4px 10px; font-size:0.75rem;" onclick="playRecording('${downloadUrl}', '${item.filename}')">▶ Play</button>
                                <a href="${downloadUrl}" download class="btn" style="padding:4px 10px; font-size:0.75rem; text-decoration:none;">Download</a>
                            </div>
                        </div>
                    `;
                }
                list.innerHTML = html;
            } catch (e) {
                console.error('Failed to load audio recordings', e);
            }
        }

        async function toggleAudioRecording() {
            try {
                const res = await fetch('/api/audio/toggle', { method: 'POST' });
                const data = await res.json();
                await pollTelemetry();
                await fetchRecordings();
            } catch (e) {
                console.error('Failed to toggle audio recording', e);
            }
        }

        async function setNightMode(camId, mode) {
            try {
                await fetch('/api/night_mode', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({camera_id: camId, mode: mode})
                });
            } catch (e) {
                alert('Failed to set night mode: ' + e);
            }
        }

        async function setS24Facing(facing) {
            try {
                await fetch('/api/s24/facing', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({facing: facing})
                });
            } catch (e) {
                console.warn('Failed to set S24 facing:', e);
            }
        }

        async function captureSnapshot() {
            try {
                const res = await fetch('/api/snapshot', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({})
                });
                const data = await res.json();
                alert('Snapshot saved successfully!');
            } catch (e) {
                alert('Snapshot trigger failed: ' + e);
            }
        }

        async function refreshHardware() {
            const btn = document.querySelector('.btn-alert');
            if (btn) btn.textContent = 'Scanning...';
            try {
                const res = await fetch('/api/rescan', {method: 'POST'});
                const data = await res.json();
                if (btn) btn.textContent = 'Rescan Hardware';
                await pollTelemetry();
            } catch (e) {
                console.error('Hardware rescan failed', e);
                if (btn) btn.textContent = 'Rescan Hardware';
            }
        }

        async function clearEventLogs() {
            try {
                await fetch('/api/clear_events', { method: 'POST' });
                const container = document.getElementById('events-container');
                if (container) {
                    container.innerHTML = `
                        <div class="event-card">
                            <div class="event-time">System Ready</div>
                            <div class="event-desc">Screen cleared. Feed is quiet. Monitoring active sensors.</div>
                        </div>
                    `;
                }
            } catch (e) {
                console.error('Failed to clear logs:', e);
            }
        }

        function toggleLogPanel() {
            const m = document.querySelector('main');
            const btnHeader = document.getElementById('btn-toggle-logs');
            const isHidden = m.classList.toggle('logs-hidden');
            if (btnHeader) {
                btnHeader.textContent = isHidden ? 'Show Logs' : 'Hide Logs';
            }
        }
    </script>

    <!-- Audio Recordings Modal -->
    <div id="audio-modal" class="modal-backdrop" style="display:none;" onclick="handleModalBackdrop(event)">
        <div class="modal-content" onclick="event.stopPropagation()">
            <div class="modal-header">
                <div style="display:flex; align-items:center; gap:8px;">
                    <div class="pulse-dot" style="width:10px; height:10px; background:var(--accent-orange);"></div>
                    <span style="font-weight:700; text-transform:uppercase; font-size:0.85rem; color:var(--accent-cyan); letter-spacing:0.05em;">Audio Archive // Silent Microphone Captures</span>
                </div>
                <button class="modal-close-btn" onclick="closeAudioModal()">&times;</button>
            </div>
            <div class="modal-body">
                <div class="audio-control-bar">
                    <span id="modal-audio-status" style="font-family:var(--font-mono); font-size:0.8rem; color:var(--text-dim);">Status: ACTIVE (Silent AAC 128k)</span>
                    <div style="display:flex; gap:8px;">
                        <button class="btn" style="padding:4px 10px; font-size:0.75rem;" onclick="toggleAudioRecording()">Toggle Recording</button>
                        <button class="btn" style="padding:4px 10px; font-size:0.75rem;" onclick="fetchRecordings()">Refresh List</button>
                    </div>
                </div>

                <div id="now-playing-container" style="display:none; padding:12px; background:var(--bg-panel); border:1px solid var(--accent-cyan); border-radius:4px;">
                    <div style="font-size:0.75rem; color:var(--accent-cyan); font-family:var(--font-mono); margin-bottom:6px;">NOW PLAYING: <span id="playing-filename">--</span></div>
                    <audio id="audio-player" controls style="width:100%; height:36px; outline:none;"></audio>
                </div>

                <div id="recordings-list" class="recordings-table-container">
                    <div style="color:var(--text-dim); font-size:0.8rem; padding:16px; text-align:center;">Loading recordings...</div>
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""
