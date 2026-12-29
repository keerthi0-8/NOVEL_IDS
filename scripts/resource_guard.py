from __future__ import annotations

import csv
import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

# Set before importing NumPy / PyTorch in long-running scripts.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


@dataclass
class ResourceSnapshot:
    timestamp: str
    free_ram_gib: float
    free_disk_gib: float
    gpu_used_gib: float | None
    gpu_total_gib: float | None
    gpu_name: str | None
    heavy_processes: list[dict]


def free_ram_gib() -> float:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return status.ullAvailPhys / (1024 ** 3)
    if hasattr(os, "sysconf"):
        return (os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / (1024 ** 3)
    raise RuntimeError("Cannot determine free RAM on this platform")


def gpu_memory() -> tuple[float | None, float | None, str | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=True,
        )
        first = result.stdout.strip().splitlines()[0]
        name, used, total = [x.strip() for x in first.split(",", 2)]
        return int(used) / 1024, int(total) / 1024, name
    except Exception:
        return None, None, None


def heavy_processes() -> list[dict]:
    """Return likely compute-heavy processes, excluding tiny Python wrapper processes."""
    names = {
        "python.exe", "pythonw.exe", "jupyter.exe", "jupyter-lab.exe",
        "ipykernel_launcher.exe", "streamlit.exe", "torchrun.exe",
        "python", "python3", "jupyter", "jupyter-lab", "streamlit", "torchrun",
    }
    found: list[dict] = []
    if os.name == "nt":
        try:
            query = (
                "$items = Get-CimInstance Win32_Process | "
                r"Where-Object { $_.Name -match '^(python|pythonw|jupyter|jupyter-lab|ipykernel_launcher|streamlit|torchrun)\.exe$' } | "
                "Select-Object @{n='name';e={$_.Name}}, @{n='pid';e={$_.ProcessId}}, "
                "@{n='ram_mb';e={[math]::Round($_.WorkingSetSize/1MB,1)}}, "
                "@{n='cmd';e={$_.CommandLine}}; "
                "$items | ConvertTo-Csv -NoTypeInformation"
            )
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", query],
                capture_output=True, text=True, timeout=15, check=True,
            )
            for row in csv.DictReader(result.stdout.splitlines()):
                name = str(row.get("name", "")).strip()
                try:
                    pid = int(row.get("pid", "0"))
                    ram_mb = float(row.get("ram_mb", "0"))
                except ValueError:
                    continue
                command = str(row.get("cmd", "") or "")
                # Small Python processes are interpreter wrappers / IDE helpers,
                # not heavy workloads. Explicit notebook/server runners are listed
                # even before they allocate 512 MiB.
                explicit_runner = name.lower() in {
                    "jupyter.exe", "jupyter-lab.exe", "ipykernel_launcher.exe",
                    "streamlit.exe", "torchrun.exe",
                }
                is_compute_command = any(
                    token in command.lower()
                    for token in ("train.py", "training", "evaluate.py", "run_stage",
                                  "improve_phase", "phase1_", "phase2_", "phase3_")
                )
                tiny_inline_wrapper = ram_mb < 512.0 and (
                    " -c " in command.lower() or command.lower().rstrip().endswith(" -")
                )
                if (pid != os.getpid() and name.lower() in names
                        and (ram_mb >= 512.0 or explicit_runner or (is_compute_command and not tiny_inline_wrapper))):
                    found.append({"name": name, "pid": pid, "ram_mb": ram_mb, "command": command[:180]})
        except Exception:
            # Fallback: list named Python-like processes if CIM access is unavailable.
            try:
                result = subprocess.run(
                    ["tasklist", "/FO", "CSV", "/NH"], capture_output=True,
                    text=True, timeout=10, check=True,
                )
                for row in csv.reader(result.stdout.splitlines()):
                    if len(row) < 2:
                        continue
                    name = row[0].strip()
                    try:
                        pid = int(row[1].replace(",", ""))
                    except ValueError:
                        continue
                    if name.lower() in names and pid != os.getpid():
                        found.append({"name": name, "pid": pid, "ram_mb": None})
            except Exception:
                pass
    return found


def snapshot(disk_path: str | Path = "C:\\") -> ResourceSnapshot:
    used, total, name = gpu_memory()
    disk = shutil.disk_usage(str(disk_path))
    return ResourceSnapshot(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        free_ram_gib=free_ram_gib(),
        free_disk_gib=disk.free / (1024 ** 3),
        gpu_used_gib=used,
        gpu_total_gib=total,
        gpu_name=name,
        heavy_processes=heavy_processes(),
    )


def _format(s: ResourceSnapshot) -> str:
    gpu = "unavailable" if s.gpu_used_gib is None else (
        f"{s.gpu_used_gib:.2f}/{s.gpu_total_gib:.2f} GiB used ({s.gpu_name})"
    )
    return (
        f"[{s.timestamp}] RAM free={s.free_ram_gib:.2f} GiB; "
        f"disk free={s.free_disk_gib:.2f} GiB; GPU={gpu}; "
        f"heavy_processes={s.heavy_processes}"
    )


def preflight(
    log_path: str | Path,
    *,
    disk_path: str | Path = "C:\\",
    min_start_ram_gib: float = 2.5,
    min_disk_gib: float = 10.0,
    max_gpu_used_gib: float = 5.5,
    wait_seconds: int = 600,
    poll_seconds: int = 10,
) -> ResourceSnapshot:
    """Print/log preflight; wait up to ten minutes for RAM only."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    while True:
        current = snapshot(disk_path)
        line = _format(current)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
        if current.free_disk_gib < min_disk_gib:
            raise RuntimeError(f"RESOURCE_STOP: free disk below {min_disk_gib:.1f} GiB")
        if current.gpu_used_gib is not None and current.gpu_used_gib >= max_gpu_used_gib:
            raise RuntimeError(f"RESOURCE_STOP: GPU usage at/above {max_gpu_used_gib:.1f} GiB")
        if current.heavy_processes:
            raise RuntimeError(f"RESOURCE_STOP: another heavy process is active: {current.heavy_processes}")
        if current.free_ram_gib >= min_start_ram_gib:
            return current
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"RESOURCE_STOP: free RAM did not recover to {min_start_ram_gib:.1f} GiB "
                f"within {wait_seconds} seconds"
            )
        time.sleep(poll_seconds)


class ResourceGuard:
    """30-second watchdog; the main loop must call check_stop() between batches."""

    def __init__(
        self,
        *,
        log_path: str | Path,
        resume_path: str | Path,
        resume_command: str,
        checkpoint_callback: Callable[[], None] | None = None,
        disk_path: str | Path = "C:\\",
        interval_seconds: int = 30,
        min_running_ram_gib: float = 2.0,
        min_disk_gib: float = 10.0,
        max_gpu_used_gib: float = 6.0,
    ):
        self.log_path = Path(log_path)
        self.resume_path = Path(resume_path)
        self.resume_command = resume_command
        self.checkpoint_callback = checkpoint_callback
        self.disk_path = str(disk_path)
        self.interval_seconds = interval_seconds
        self.min_running_ram_gib = min_running_ram_gib
        self.min_disk_gib = min_disk_gib
        self.max_gpu_used_gib = max_gpu_used_gib
        self.stop_event = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.stop_reason: str | None = None

    def _log(self, line: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
        print(line, flush=True)

    def _write_resume(self, reason: str) -> None:
        self.resume_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            "# Safe resource stop\n\n"
            f"Reason: {reason}\n\n"
            "The run stopped safely after a resource threshold was breached. "
            "The last atomic checkpoint is retained.\n\n"
            "## Exact resume command\n\n"
            f"`{self.resume_command}`\n"
        )
        self.resume_path.write_text(content, encoding="utf-8")

    def _run(self) -> None:
        while not self._done.wait(self.interval_seconds):
            try:
                current = snapshot(self.disk_path)
                self._log(_format(current))
                reasons = []
                if current.free_ram_gib < self.min_running_ram_gib:
                    reasons.append(f"free RAM {current.free_ram_gib:.2f} GiB < {self.min_running_ram_gib:.2f} GiB")
                if current.free_disk_gib < self.min_disk_gib:
                    reasons.append(f"free disk {current.free_disk_gib:.2f} GiB < {self.min_disk_gib:.2f} GiB")
                if current.gpu_used_gib is not None and current.gpu_used_gib > self.max_gpu_used_gib:
                    reasons.append(f"GPU used {current.gpu_used_gib:.2f} GiB > {self.max_gpu_used_gib:.2f} GiB")
                if reasons:
                    self.stop_reason = "; ".join(reasons)
                    if self.checkpoint_callback is not None:
                        self.checkpoint_callback()
                    for stream in (sys.stdout, sys.stderr):
                        try:
                            stream.flush()
                        except Exception:
                            pass
                    self._write_resume(self.stop_reason)
                    self._log("RESOURCE_GUARD_SAFE_STOP " + self.stop_reason)
                    self.stop_event.set()
                    return
            except Exception as exc:
                self.stop_reason = f"watchdog error: {type(exc).__name__}: {exc}"
                self._write_resume(self.stop_reason)
                self.stop_event.set()
                return

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ResourceGuard watchdog already started")
        self._thread = threading.Thread(target=self._run, name="resource-guard", daemon=True)
        self._thread.start()

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise SystemExit(3)

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 2)


def atomic_torch_save(torch_module, state, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch_module.save(state, temporary)
    os.replace(temporary, path)


def atomic_json_write(payload, path: str | Path) -> None:
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)
