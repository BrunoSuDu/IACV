"""Recent window timings and optional background resource sampling."""
from __future__ import annotations

from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
from threading import Event, Lock, Thread

import numpy as np
import psutil

STAGES = (
    ("read", "Read frame"),
    ("detection", "Detection"),
    ("alignment_embedding", "Alignment and embedding"),
    ("age_gender", "Apparent age and gender label"),
    ("expression", "Facial expression"),
    ("draw", "Draw overlays"),
    ("display_latency", "Frame to window"),
)


@dataclass(frozen=True)
class WindowReport:
    fps: float
    stages: dict[str, tuple[float, float]]


class WindowStats:
    """Count one update per submission to the window, excluding skipped or dropped frames."""

    def __init__(self, seconds: float = 5):
        self.seconds = seconds
        self._frames: deque[tuple[float, dict[str, float]]] = deque(maxlen=600)

    def add(self, submitted_at: float, timings: dict[str, float]) -> None:
        self._frames.append((submitted_at, timings))

    def clear(self) -> None:
        self._frames.clear()

    def report(self, now: float) -> WindowReport:
        while self._frames and self._frames[0][0] < now - self.seconds:
            self._frames.popleft()
        span = now - self._frames[0][0] if self._frames else 0.0
        fps = (len(self._frames) - 1) / span if len(self._frames) >= 2 and span > 0 else 0.0
        stages = {}
        for stage, _ in STAGES:
            values = [timing[stage] for _, timing in self._frames if stage in timing]
            if values:
                median, p95 = np.percentile(values, [50, 95])
                stages[stage] = float(median), float(p95)
        return WindowReport(fps, stages)


class NvmlReader:
    def __init__(self):
        self.module = None
        self.handle = None
        try:
            nvml = import_module("pynvml")
            nvml.nvmlInit()
            self.module = nvml
            self.handle = nvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            # NVML is optional. Import, driver, and device failures all leave no reading.
            self.close()

    def read(self) -> tuple[int | None, int | None, int | None]:
        if self.module is None or self.handle is None:
            return None, None, None
        try:
            util = self.module.nvmlDeviceGetUtilizationRates(self.handle).gpu
            memory = self.module.nvmlDeviceGetMemoryInfo(self.handle)
            return int(util), int(memory.used), int(memory.total)
        except Exception:
            return None, None, None

    def close(self) -> None:
        if self.module is not None:
            with suppress(Exception):
                self.module.nvmlShutdown()
        self.module = None
        self.handle = None


@dataclass(frozen=True)
class Resources:
    cpu_percent: float | None = None
    memory_bytes: int | None = None
    gpu_percent: int | None = None
    gpu_used: int | None = None
    gpu_total: int | None = None


def format_resources(resources: Resources) -> str:
    cpu = "N/A" if resources.cpu_percent is None else f"{resources.cpu_percent:.0f}%"
    ram = "N/A" if resources.memory_bytes is None else f"{resources.memory_bytes / 2**20:.0f} MiB"
    gpu = "N/A" if resources.gpu_percent is None else f"{resources.gpu_percent}%"
    used, total = resources.gpu_used, resources.gpu_total
    vram = "N/A" if used is None or total is None else f"{used / 2**20:.0f} / {total / 2**20:.0f} MiB"
    return f"CPU  {cpu}   Memory  {ram}   GPU  {gpu}   VRAM  {vram}"


class ResourceMonitor:
    def __init__(self, interval: float = 1):
        self._interval = interval
        self._stop = Event()
        self._lock = Lock()
        self._values = Resources()
        self._thread = Thread(target=self._sample, name="resource-sampler")

    def start(self) -> None:
        self._thread.start()

    def report(self) -> Resources:
        with self._lock:
            return self._values

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def join(self) -> None:
        self._thread.join()

    def _sample(self) -> None:
        nvml = NvmlReader()
        try:
            process = psutil.Process()
            process.cpu_percent()
            while not self._stop.is_set():
                cpu = memory = None
                with suppress(psutil.Error, OSError):
                    cpu = process.cpu_percent()
                    memory = process.memory_info().rss
                values = Resources(cpu, memory, *nvml.read())
                with self._lock:
                    self._values = values
                if self._stop.wait(self._interval):
                    break
        finally:
            nvml.close()
