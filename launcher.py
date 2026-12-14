"""1-click desktop launcher for the AI-Powered Incident Surveillance System."""

from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

BIND_HOST = "0.0.0.0"
HOST = "127.0.0.1"
PORT = 8000
APP_URL = f"http://{HOST}:{PORT}"
STATUS_URL = f"{APP_URL}/api/stream/status"
BASE_DIR = Path(__file__).resolve().parent


def get_python_executable() -> str:
    """Return the project's venv Python interpreter if available."""
    venv_python = BASE_DIR / "venv" / "Scripts" / "python.exe"
    if venv_python.is_file():
        return str(venv_python)
    return sys.executable


def free_port(port: int) -> None:
    """Terminate any existing process listening on the given TCP port."""
    if sys.platform != "win32":
        return
    try:
        output = subprocess.check_output(
            ["netstat", "-ano", "-p", "TCP"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return

    current_pid = os.getpid()
    pids_to_kill: set[int] = set()
    pattern = re.compile(rf"^\s*TCP\s+\S+:{port}\s+\S+\s+LISTENING\s+(\d+)\s*$", re.IGNORECASE)
    for line in output.splitlines():
        match = pattern.match(line)
        if match:
            pid = int(match.group(1))
            if pid > 0 and pid != current_pid:
                pids_to_kill.add(pid)

    for pid in pids_to_kill:
        print(f"[INFO] Stopping existing process on port {port} (PID {pid})...")
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
        )
    if pids_to_kill:
        time.sleep(0.8)


def stop_server_process(proc: subprocess.Popen | None) -> None:
    """Cleanly terminate the uvicorn subprocess tree."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        pass


def wait_for_server(proc: subprocess.Popen, timeout_seconds: float = 45.0) -> bool:
    """Poll the backend status endpoint every 0.5s until it responds."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(STATUS_URL, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    """Launch FastAPI backend, wait for readiness, open browser, and keep alive."""
    os.chdir(BASE_DIR)
    python_exe = get_python_executable()
    free_port(PORT)

    print("[INFO] Starting AI-Powered Incident Surveillance System...")
    proc = subprocess.Popen(
        [
            python_exe,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            BIND_HOST,
            "--port",
            str(PORT),
        ],
        cwd=str(BASE_DIR),
    )

    atexit.register(stop_server_process, proc)

    # Ensure clicking the console window 'X' button stops uvicorn cleanly on Windows
    _ctrl_handler_ref = None
    if sys.platform == "win32":
        try:
            handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

            def _on_console_event(_ctrl_type: int) -> bool:
                stop_server_process(proc)
                return False

            _ctrl_handler_ref = handler_type(_on_console_event)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(_ctrl_handler_ref, True)
        except Exception:
            pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda _s, _f: sys.exit(0))
        except Exception:
            pass

    if not wait_for_server(proc):
        print("[ERROR] Surveillance server failed to start cleanly.")
        stop_server_process(proc)
        return 1

    webbrowser.open(APP_URL)
    print()
    print("=================================================================")
    print("  Surveillance System is RUNNING. Close this window to stop everything.")
    print(f"  Dashboard URL: {APP_URL}")
    print("=================================================================")
    print()

    try:
        while proc.poll() is None:
            time.sleep(0.5)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        stop_server_process(proc)
        print("[INFO] Surveillance System stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
