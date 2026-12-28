"""Tactical Terminal CLI Monitor for Multi-Camera Pipeline.

Renders high-frequency terminal dashboard with camera metrics, motion VU meters,
presence alerts, and keyboard controls. Supports both daemon-polled and standalone modes.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any

from config import DEFAULT_CONFIG
from manager import CameraManager
from night_vision import NightVisionMode


# ANSI Color Codes
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_GREEN = "\033[38;5;48m"
C_CYAN = "\033[38;5;51m"
C_YELLOW = "\033[38;5;220m"
C_RED = "\033[38;5;196m"
C_BG_RED = "\033[48;5;196m\033[38;5;15m"
C_GRAY = "\033[38;5;242m"
C_CLEAR = "\033[2J\033[H"


def render_vu_meter(score: float, width: int = 15) -> str:
    """Renders a visual motion intensity meter."""
    filled = int(min(1.0, score * 10) * width)
    if filled == 0:
        return f"{C_GRAY}[{'.' * width}]{C_RESET}"
    elif filled < width // 2:
        return f"{C_GREEN}[{'#' * filled}{'.' * (width - filled)}]{C_RESET}"
    elif filled < int(width * 0.8):
        return f"{C_YELLOW}[{'#' * filled}{'.' * (width - filled)}]{C_RESET}"
    else:
        return f"{C_RED}[{'#' * filled}{'.' * (width - filled)}]{C_RESET}"


def format_status_lines(status: Dict[str, Any], daemon_url: str = "") -> str:
    """Formats system status dictionary into an ANSI dashboard string."""
    cams: Dict[str, Any] = status.get("cameras", {})
    events = status.get("recent_events", [])

    lines = []
    lines.append(f"{C_CYAN}{C_BOLD}╔══════════════════════════════════════════════════════════════════════════════════════╗{C_RESET}")
    lines.append(f"{C_CYAN}{C_BOLD}║              MULTI-CAMERA SURVEILLANCE & ACTIVE FEED MONITOR TERMINAL                 ║{C_RESET}")
    lines.append(f"{C_CYAN}{C_BOLD}╚══════════════════════════════════════════════════════════════════════════════════════╝{C_RESET}")
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    mode_info = f"Daemon: {daemon_url}" if daemon_url else "Standalone Process"
    lines.append(f"{C_GRAY}System Time: {now_str} | Active Sensors: {len(cams)} | {mode_info}{C_RESET}\n")

    # Camera Status Table
    lines.append(f"{C_BOLD}{'CAM ID':<9} {'NAME':<24} {'STATUS':<14} {'RES / FPS':<16} {'LUM':<7} {'MOTION':<22} {'PRESENCE':<10}{C_RESET}")
    lines.append(f"{C_GRAY}{'─'*9} {'─'*24} {'─'*14} {'─'*16} {'─'*7} {'─'*22} {'─'*10}{C_RESET}")

    for cid, c in cams.items():
        res_fps = f"{c['resolution'][0]}x{c['resolution'][1]}@{c['fps']:.0f}"
        mot_bar = render_vu_meter(c.get("motion_score", 0.0), 12)
        mot_txt = f"{c.get('motion_score', 0.0) * 100:>4.1f}% {mot_bar}"

        # Status color
        st = c["status"]
        if st == "STREAMING":
            st_colored = f"{C_GREEN}{st:<14}{C_RESET}"
        elif "STANDBY" in st:
            st_colored = f"{C_YELLOW}{st:<14}{C_RESET}"
        else:
            st_colored = f"{C_RED}{st:<14}{C_RESET}"

        # Presence indicator
        if c.get("has_presence", False):
            pres_badge = f"{C_BG_RED} ALERT! {C_RESET}"
        elif c.get("has_motion", False):
            pres_badge = f"{C_YELLOW} MOTION {C_RESET}"
        else:
            pres_badge = f"{C_GRAY}   --   {C_RESET}"

        name_clipped = c["name"][:23]
        lines.append(
            f"{C_CYAN}{cid:<9}{C_RESET} {name_clipped:<24} {st_colored} {res_fps:<16} "
            f"{c.get('luminance', 0.0):<7.1f} {mot_txt} {pres_badge}"
        )
        if c.get("connection_info"):
            backend_info = f" | Backend: {c['active_backend']}" if c.get("active_backend") else ""
            lines.append(f"  {C_GRAY}↳ {c['connection_info']}{backend_info} | NV Mode: {c.get('night_vision_mode', 'OFF')}{C_RESET}")

    # Audio Recording Status
    audio = status.get("audio", {})
    if audio:
        if audio.get("recording"):
            u_sec = audio.get("uptime_seconds", 0)
            u_str = f"{u_sec // 60}m {u_sec % 60}s"
            cur = audio.get("current_file") or "capturing..."
            lines.append(f"\n{C_BOLD}AUDIO SUBSYSTEM:{C_RESET} {C_GREEN}● ACTIVE SILENT RECORDING{C_RESET} ({audio.get('codec','aac').upper()} {audio.get('bitrate','128k')}) | Uptime: {u_str} | Target: {cur}")
        else:
            lines.append(f"\n{C_BOLD}AUDIO SUBSYSTEM:{C_RESET} {C_YELLOW}IDLE / PAUSED{C_RESET}")

    # Recent Events Log Feed
    lines.append(f"\n{C_BOLD}RECENT ACTIVITY LOG:{C_RESET}")
    lines.append(f"{C_GRAY}{'─'*88}{C_RESET}")
    if not events:
        lines.append(f"  {C_GRAY}No recent alert triggers recorded yet. Feed is quiet.{C_RESET}")
    else:
        for evt in events[:5]:
            is_p = evt.get("event_type") == "ACTIVE_PRESENCE"
            color = C_RED if is_p else C_YELLOW
            lines.append(
                f"  {color}• [{evt.get('iso_time', '')[:19]}]{C_RESET} "
                f"{C_CYAN}{evt.get('camera_name')}:{C_RESET} {evt.get('description')}"
            )

    lines.append(f"\n{C_GRAY}{'─'*88}{C_RESET}")
    lines.append(f"{C_BOLD}[CONTROLS]{C_RESET} {C_CYAN}[Ctrl+C]{C_RESET} Exit | Snapshots auto-saving to {DEFAULT_CONFIG.snapshots_dir}/")
    return "\n".join(lines)


def display_remote_dashboard(port: int = DEFAULT_CONFIG.web.port) -> None:
    """Live interactive loop rendering real-time metrics polled from running daemon."""
    print(C_CLEAR, end="")
    try:
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2.0) as req:
                    status = json.loads(req.read().decode("utf-8"))
            except Exception as e:
                sys.stdout.write(f"\033[H{C_RED}[!] Could not reach daemon at port {port}: {e}{C_RESET}\033[J")
                sys.stdout.flush()
                time.sleep(1.0)
                continue

            content = format_status_lines(status, f"http://127.0.0.1:{port}")
            sys.stdout.write("\033[H" + content + "\033[J")
            sys.stdout.flush()
            time.sleep(0.4)
    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}Exiting CLI Monitor.{C_RESET}")


def display_standalone_dashboard(manager: CameraManager) -> None:
    """Live interactive loop rendering real-time metrics in standalone process."""
    print(C_CLEAR, end="")
    try:
        while True:
            status = manager.get_system_status()
            content = format_status_lines(status, "")
            sys.stdout.write("\033[H" + content + "\033[J")
            sys.stdout.flush()
            time.sleep(0.4)
    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}Exiting CLI Monitor.{C_RESET}")


def is_daemon_running(port: int = DEFAULT_CONFIG.web.port) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Camera Terminal Monitor")
    parser.add_argument("--snapshot", action="store_true", help="Capture an instant snapshot from all cameras and exit")
    parser.add_argument("--status", action="store_true", help="Print single-shot system status JSON and exit")
    parser.add_argument("--port", type=int, default=DEFAULT_CONFIG.web.port, help="Daemon port to connect to")
    args = parser.parse_args()

    daemon_active = is_daemon_running(args.port)

    if daemon_active:
        if args.status:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=2.0) as r:
                    print(r.read().decode("utf-8"))
            except Exception as e:
                print(f"Error querying daemon: {e}")
            return

        elif args.snapshot:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/api/snapshot",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    print(r.read().decode("utf-8"))
            except Exception as e:
                print(f"Error triggering snapshot: {e}")
            return

        else:
            display_remote_dashboard(args.port)
            return

    # Fallback to standalone mode if daemon is not running
    manager = CameraManager()
    manager.start_all()
    time.sleep(1.0)

    try:
        if args.snapshot:
            results = manager.trigger_snapshot()
            for cid, path in results.items():
                print(f"Captured {cid} -> {path}")
        elif args.status:
            print(json.dumps(manager.get_system_status(), indent=2))
        else:
            display_standalone_dashboard(manager)
    finally:
        manager.stop_all()


if __name__ == "__main__":
    main()
