"""Silent Background Audio Recording Engine for Multi-Cam Tactical Monitor.
Captures physical microphone audio continuously into rolling segmented files
without routing any sound to system speakers or output sinks.
"""

import os
import signal
import subprocess
import threading
import time
import math
import struct
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from config import AudioConfig
from hardware import detect_audio_source

logger = logging.getLogger("cam_live.audio")


class AudioRecorder:
    """Manages silent continuous background audio recording with zero speaker loopback."""

    def __init__(self, config: AudioConfig):
        self.config = config
        self.recordings_dir = Path(config.recordings_dir).resolve()
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self._proc: Optional[subprocess.Popen] = None
        self._running = False
        self._lock = threading.Lock()
        self._watcher_thread: Optional[threading.Thread] = None
        self._current_file: Optional[str] = None
        self._start_time: float = 0.0
        self._volume_level: float = 0.0  # Normalized 0.0 to 1.0

    def is_recording(self) -> bool:
        with self._lock:
            return self._running and self._proc is not None and self._proc.poll() is None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            duration = int(time.time() - self._start_time) if self._running and self._start_time > 0 else 0
            return {
                "recording": self._running and (self._proc is not None and self._proc.poll() is None),
                "device": self.config.device,
                "current_file": self._current_file,
                "uptime_seconds": duration,
                "codec": self.config.codec,
                "bitrate": self.config.bitrate,
                "silent_mode": True,  # Zero speaker loopback guaranteed
                "volume_level_pct": round(self._volume_level * 100.0, 1),
                "recordings_dir": str(self.recordings_dir)
            }

    def start(self) -> bool:
        with self._lock:
            if self._running:
                logger.warning("Audio recorder is already running.")
                return True

            logger.info("Starting silent audio background recording...")
            self._running = True
            self._start_time = time.time()

            cmd = self._build_ffmpeg_cmd()
            logger.info("Spawning audio recording pipeline: %s", " ".join(cmd[:10]))

            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    preexec_fn=os.setsid
                )
            except Exception as e:
                logger.error("Failed to spawn audio recorder subprocess: %s", e)
                self._running = False
                return False

            self._watcher_thread = threading.Thread(target=self._segment_watcher_loop, name="AudioWatcher", daemon=True)
            self._watcher_thread.start()
            return True

    def _build_ffmpeg_cmd(self) -> List[str]:
        # Segment filename template
        template = str(self.recordings_dir / "audio_%Y-%m-%d_%H-%M-%S.m4a")

        # Resolve the current host input at runtime, then fall back to Pulse default
        device = self.config.device or detect_audio_source()
        try:
            res = subprocess.run(["pactl", "list", "sources", "short"], capture_output=True, text=True, timeout=1)
            if device not in res.stdout and device != "default":
                logger.warning("Preferred audio device %s not in sources list; using fallback 'default'", device)
                device = self.config.fallback_device
        except Exception:
            device = self.config.fallback_device

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "pulse",
            "-i", device,
            "-c:a", "aac",
            "-b:a", self.config.bitrate,
            "-ar", str(self.config.sample_rate),
            "-ac", str(self.config.channels),
            "-f", "segment",
            "-segment_time", str(self.config.segment_duration_sec),
            "-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof",
            "-reset_timestamps", "1",
            "-strftime", "1",
            template
        ]
        return cmd

    def stop(self) -> bool:
        logger.info("Stopping silent audio recorder...")
        with self._lock:
            self._running = False
            proc = self._proc
            self._proc = None

        if proc:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=2.0)
            except Exception as e:
                logger.debug("Error terminating audio recorder process: %s", e)

        with self._lock:
            self._current_file = None
            self._start_time = 0.0

        return True

    def list_recordings(self) -> List[Dict[str, Any]]:
        """Lists all recorded audio files ordered newest-first with duration and size."""
        items = []
        if not self.recordings_dir.is_dir():
            return items

        for f in sorted(self.recordings_dir.glob("*.m4a"), reverse=True):
            try:
                stat = f.stat()
                items.append({
                    "filename": f.name,
                    "path": str(f),
                    "size_bytes": stat.st_size,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "created_time": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": stat.st_mtime
                })
            except Exception:
                pass
        return items

    def _segment_watcher_loop(self):
        """Monitors active audio segments and auto-recovers FFmpeg if process dies unexpectedly."""
        while self._running:
            try:
                with self._lock:
                    proc = self._proc
                    is_running = self._running

                if is_running and (proc is None or proc.poll() is not None):
                    exit_code = proc.poll() if proc else "None"
                    logger.warning(
                        "Audio recording process exited unexpectedly (code: %s). Auto-recovering...",
                        exit_code
                    )
                    cmd = self._build_ffmpeg_cmd()
                    try:
                        new_proc = subprocess.Popen(
                            cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                            preexec_fn=os.setsid
                        )
                        with self._lock:
                            self._proc = new_proc
                        logger.info("Audio recording pipeline auto-recovered successfully.")
                    except Exception as e:
                        logger.error("Failed to auto-recover audio recording process: %s", e)

                files = sorted(self.recordings_dir.glob("*.m4a"), key=os.path.getmtime, reverse=True)
                if files:
                    latest = files[0]
                    with self._lock:
                        self._current_file = latest.name
            except Exception:
                pass
            time.sleep(3.0)
