"""Daemon Service Runner for Multi-Camera Pipeline and Web Dashboard."""

import argparse
import logging
import os
from pathlib import Path
import signal
import sys
import time

from config import DEFAULT_CONFIG, AppConfig
from manager import CameraManager
from web_dashboard import create_app

PID_FILE = DEFAULT_CONFIG.logs_dir / "service.pid"


def handle_signals(manager: CameraManager, pid_file: Path):
    def _shutdown(signum, frame):
        print(f"\nReceived termination signal ({signum}). Shutting down gracefully...")
        manager.stop_all()
        if pid_file.exists():
            try:
                pid_file.unlink()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def main():
    parser = argparse.ArgumentParser(description="Multi-Camera Surveillance Daemon")
    parser.add_argument("--host", default=DEFAULT_CONFIG.web.host, help="Web dashboard host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_CONFIG.web.port, help="Web dashboard port (default: 8088)")
    parser.add_argument("--no-web", action="store_true", help="Run watcher and capture pipelines only, without web server")
    args = parser.parse_args()

    # Configure root logging
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(name)s/%(levelname)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("SurveillanceService")

    # Record PID
    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))

    logger.info("Initializing Multi-Camera Management Hub...")
    manager = CameraManager(DEFAULT_CONFIG)
    handle_signals(manager, PID_FILE)

    manager.start_all()
    logger.info("All camera pipelines and active feed watcher are running.")

    if args.no_web:
        logger.info("Running in headless watcher mode (press Ctrl+C to stop)...")
        while True:
            time.sleep(1.0)
    else:
        app = create_app(manager, DEFAULT_CONFIG)
        logger.info(f"Launching Tactical Web Dashboard at http://{args.host}:{args.port}")
        logger.info(f"Live Streams:")
        logger.info(f"  • Laptop Camera: http://localhost:{args.port}/stream/laptop")
        logger.info(f"  • Galaxy S24+:   http://localhost:{args.port}/stream/s24")
        logger.info(f"  • Night Vision:  http://localhost:{args.port}/stream/ir")
        logger.info(f"  • Composite:     http://localhost:{args.port}/stream/composite")
        app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
