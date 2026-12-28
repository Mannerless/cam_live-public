#!/usr/bin/env bash
# ==============================================================================
# Multi-Camera Surveillance & Active Feed Monitor Control Script
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "${SCRIPT_DIR}/.venv/bin/python3" ]]; then
    PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python3"
else
    PYTHON_BIN="$(command -v python3)"
fi
LOGS_DIR="${CAM_LOGS_DIR:-${SCRIPT_DIR}/logs}"
PID_FILE="${LOGS_DIR}/service.pid"
LOG_FILE="${LOGS_DIR}/service.log"
PORT="${CAM_PORT:-8088}"

# Color definitions
C_GREEN="\033[38;5;48m"
C_CYAN="\033[38;5;51m"
C_YELLOW="\033[38;5;220m"
C_RED="\033[38;5;196m"
C_RESET="\033[0m"
C_BOLD="\033[1m"

is_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid=$(cat "${PID_FILE}")
        if kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

start_service() {
    if is_running; then
        local pid
        pid=$(cat "${PID_FILE}")
        echo -e "${C_YELLOW}[!] Service is already running with PID ${pid}.${C_RESET}"
        return 0
    fi

    echo -e "${C_CYAN}[+] Starting Multi-Camera Surveillance Service...${C_RESET}"
    mkdir -p "${LOGS_DIR}"
    setsid "${PYTHON_BIN}" "${SCRIPT_DIR}/run_service.py" --port "${PORT}" </dev/null >> "${LOG_FILE}" 2>&1 &
    local new_pid=$!
    echo "${new_pid}" > "${PID_FILE}"

    # Wait up to 5 seconds for health
    local count=0
    while ! curl -s "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; do
        sleep 0.5
        count=$((count + 1))
        if [[ ${count} -ge 10 ]]; then
            break
        fi
    done

    if is_running; then
        echo -e "${C_GREEN}[✓] Multi-Camera Service started successfully (PID: ${new_pid})${C_RESET}"
        echo -e "${C_CYAN}    • Web Dashboard:  http://localhost:${PORT}${C_RESET}"
        echo -e "${C_CYAN}    • Live Feeds:     http://localhost:${PORT}/stream/composite${C_RESET}"
        echo -e "${C_CYAN}    • Activity Log:   ${LOGS_DIR}/activity.log${C_RESET}"
    else
        echo -e "${C_RED}[✗] Failed to start service. Check ${LOG_FILE} for details.${C_RESET}"
        exit 1
    fi
}

stop_service() {
    if ! is_running; then
        echo -e "${C_YELLOW}[!] Service is not currently running.${C_RESET}"
        rm -f "${PID_FILE}"
        return 0
    fi

    local pid
    pid=$(cat "${PID_FILE}")
    echo -e "${C_YELLOW}[-] Stopping service (PID: ${pid})...${C_RESET}"
    kill -15 "${pid}" 2>/dev/null || true

    local timeout=10
    while kill -0 "${pid}" 2>/dev/null && [[ ${timeout} -gt 0 ]]; do
        sleep 0.5
        timeout=$((timeout - 1))
    done

    if kill -0 "${pid}" 2>/dev/null; then
        echo -e "${C_RED}[!] Force killing PID ${pid}...${C_RESET}"
        kill -9 "${pid}" 2>/dev/null || true
    fi

    rm -f "${PID_FILE}"
    echo -e "${C_GREEN}[✓] Service stopped cleanly.${C_RESET}"
}

status_service() {
    if is_running; then
        local pid
        pid=$(cat "${PID_FILE}")
        echo -e "${C_GREEN}[✓] Multi-Camera Service is ACTIVE (PID: ${pid})${C_RESET}"
        echo -e "${C_CYAN}    • Web Dashboard: http://localhost:${PORT}${C_RESET}"
        echo -e ""
        "${PYTHON_BIN}" "${SCRIPT_DIR}/cli.py" --status
    else
        echo -e "${C_RED}[✗] Multi-Camera Service is NOT running.${C_RESET}"
        # Still show hardware detection
        echo -e "\n${C_BOLD}Hardware Detection Summary:${C_RESET}"
        ls -la /dev/video* 2>/dev/null || echo "No /dev/video* nodes"
        echo -e "USB Devices:"
        lsusb || echo "No USB devices found"
    fi
}

snapshot_all() {
    echo -e "${C_CYAN}[+] Triggering manual snapshot across all cameras...${C_RESET}"
    if is_running; then
        curl -s -X POST "http://127.0.0.1:${PORT}/api/snapshot" | python3 -m json.tool
    else
        "${PYTHON_BIN}" "${SCRIPT_DIR}/cli.py" --snapshot
    fi
}

s24_recovery() {
    echo -e "${C_CYAN}[+] Checking USB mobile camera state...${C_RESET}"
    local dev_line
    if [[ -n "${CAM_USB_VENDOR_ID:-}" ]]; then
        dev_line=$(lsusb | grep -i "${CAM_USB_VENDOR_ID}" || true)
    else
        dev_line=$(lsusb | grep -Ei "android|adb|mtp|phone|galaxy|pixel|samsung|xiaomi|oneplus|motorola" || true)
    fi
    if [[ -z "${dev_line}" ]]; then
        echo -e "${C_RED}[✗] No USB mobile camera detected on this host.${C_RESET}"
        return 1
    fi

    echo -e "Found: ${dev_line}"
    local vid_pid
    vid_pid=$(echo "${dev_line}" | grep -oE "[0-9a-fA-F]{4}:[0-9a-fA-F]{4}" | head -n 1)
    echo -e "${C_YELLOW}[+] Executing non-interactive usbreset for detected device ${vid_pid}...${C_RESET}"
    sudo usbreset "${vid_pid}"
    sleep 2
    echo -e "${C_CYAN}[+] Checking ADB devices...${C_RESET}"
    adb devices -l
    echo -e "${C_CYAN}[+] Checking /dev/video* nodes...${C_RESET}"
    if is_running; then
        echo -e "${C_CYAN}[+] Triggering hardware rescan in running daemon...${C_RESET}"
        curl -s -X POST "http://127.0.0.1:${PORT}/api/rescan" | python3 -m json.tool || true
    fi
}

rescan_hardware() {
    echo -e "${C_CYAN}[+] Triggering hardware rescan...${C_RESET}"
    if is_running; then
        curl -s -X POST "http://127.0.0.1:${PORT}/api/rescan" | python3 -m json.tool
    else
        "${PYTHON_BIN}" -c "
from manager import CameraManager
mgr = CameraManager()
mgr.start_all()
res = mgr.rescan_hardware()
print(res)
mgr.stop_all()
"
    fi
}

open_cli() {
    "${PYTHON_BIN}" "${SCRIPT_DIR}/cli.py"
}

show_help() {
    echo -e "${C_BOLD}Multi-Camera Surveillance & Active Feed Monitor Control CLI${C_RESET}"
    echo -e "Usage: $0 {start|stop|restart|status|cli|snapshot|s24-reset|rescan|logs}"
    echo -e ""
    echo -e "Commands:"
    echo -e "  ${C_CYAN}start${C_RESET}       Start background daemon and web dashboard"
    echo -e "  ${C_CYAN}stop${C_RESET}        Stop background service"
    echo -e "  ${C_CYAN}restart${C_RESET}     Restart background service"
    echo -e "  ${C_CYAN}status${C_RESET}      Show real-time camera metrics and hardware state"
    echo -e "  ${C_CYAN}cli${C_RESET}         Open tactical live terminal monitoring HUD"
    echo -e "  ${C_CYAN}snapshot${C_RESET}    Capture immediate snapshot from all cameras"
    echo -e "  ${C_CYAN}s24-reset${C_RESET}   Reset Samsung USB connection via usbreset"
    echo -e "  ${C_CYAN}rescan${C_RESET}      Trigger hotplug hardware probe across all interfaces"
    echo -e "  ${C_CYAN}logs${C_RESET}        Follow real-time activity and detection logs"
}

case "${1:-help}" in
    start)
        start_service
        ;;
    stop)
        stop_service
        ;;
    restart)
        stop_service
        sleep 1
        start_service
        ;;
    status)
        status_service
        ;;
    cli)
        open_cli
        ;;
    snapshot)
        snapshot_all
        ;;
    s24-reset)
        s24_recovery
        ;;
    rescan)
        rescan_hardware
        ;;
    logs)
        tail -f "${LOGS_DIR}/activity.log"
        ;;
    *)
        show_help
        ;;
esac
