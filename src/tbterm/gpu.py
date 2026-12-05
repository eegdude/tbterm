"""Discover per-device TensorBoard histories and sample local NVIDIA memory."""

from __future__ import annotations

import math
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass

from .logs import HISTORY_LIMIT, Series


_DEVICE = re.compile(
    r"(?<![a-z0-9])(?:gpu|cuda)(?:[ _-]id)?[ =._:/-]*(?P<index>[0-9]+)(?![a-z0-9])", re.I,
)
_UNITS = {s.lower(): s for s in ("B", "KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "TiB")}
_UNITS.update({"byte": "B", "bytes": "B", "percent": "%", "percentage": "%", "%": "%"})
_MEMORY = {"mem", "memory", "vram"}
_MEASURES = {"usage", "used", "allocated", "reserved", "occupied", "free", "available",
             "total", "cached", "active", "current", "peak", "max", "min", "mean", "avg"}
_OTHER = {"cpu", "host", "systemram", "bandwidth", "clock", "utilization", "throughput",
          "temperature", "latency", "ecc", "pinned"}


def _memory_unit(name: str, *, device_in_run: bool = False) -> str | None:
    # Strip the device before parsing so device-first and device-last tags work.
    name = _DEVICE.sub(" ", name)
    name = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", name)
    words = re.findall(r"[a-z0-9]+|%", name.lower())
    if _OTHER.intersection(words):
        return None
    for i, word in enumerate(words):
        if word not in _MEMORY:
            continue
        # A GPU-named run can also contain system/memory_used or process/memory.
        # Accept a bare memory metric there, or one explicitly qualified as GPU memory.
        if device_in_run and word != "vram" and not {"gpu", "cuda"}.intersection(words):
            if any(w not in _MEASURES for w in words[:i]):
                continue
        suffix = words[i + 1:]
        if all(w in _MEASURES or w in _UNITS for w in suffix):
            return next((_UNITS[w] for w in reversed(suffix) if w in _UNITS), "")
    return None


def _template(name: str, device: re.Match[str]) -> str:
    return name[:device.start("index")] + "{gpu}" + name[device.end("index"):]


@dataclass
class GpuGroup:
    title: str
    unit: str
    curves: dict[int, Series]


def logged_groups(runs: Mapping[str, Mapping[str, Series]], selected_run: str | None) -> dict[str, GpuGroup]:
    """Find like-for-like metrics in one run or its immediate per-device run family."""
    groups: dict[str, GpuGroup] = {}
    if selected_run is None:
        return groups
    for tag, points in sorted(runs.get(selected_run, {}).items()):
        devices = list(_DEVICE.finditer(tag))
        if len(devices) != 1:
            continue
        unit = _memory_unit(tag)
        if unit is not None:
            device = devices[0]
            title = _template(tag, device)
            group = groups.setdefault(f"tag/{title}", GpuGroup(title, unit, {}))
            group.curves[int(device["index"])] = points

    parent, _, name = selected_run.rpartition("/")
    selected_device = _DEVICE.fullmatch(name)
    scope = parent if selected_device else ("" if selected_run == "." else selected_run)
    for run, tags in sorted(runs.items()):
        run_parent, _, run_name = run.rpartition("/")
        if run_parent != scope:
            continue
        device = _DEVICE.fullmatch(run_name)
        if not device:
            continue
        family = _template(run_name, device)
        if selected_device and family != _template(name, selected_device):
            continue
        for tag, points in sorted(tags.items()):
            if _DEVICE.search(tag):
                continue
            unit = _memory_unit(tag, device_in_run=True)
            if unit is not None:
                # The layout already stores the selected experiment separately.
                title = f"{family} · {tag}"
                group = groups.setdefault(f"run/{title}", GpuGroup(title, unit, {}))
                group.curves[int(device["index"])] = points
    for group in groups.values():
        group.curves = dict(sorted(group.curves.items()))
    return groups


def _read_used_gib() -> tuple[dict[int, float], str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError:
        return {}, "nvidia-smi was not found on this host"
    except subprocess.TimeoutExpired:
        return {}, "nvidia-smi timed out"
    except OSError as exc:
        return {}, f"Could not run nvidia-smi: {exc}"
    if result.returncode:
        return {}, f"nvidia-smi failed (exit {result.returncode})"

    values = {}
    skipped = False
    for line in result.stdout.splitlines():
        try:
            index, used = line.split(",")
            device, mib = int(index), float(used)
            if device < 0 or not math.isfinite(mib) or mib < 0:
                raise ValueError
        except ValueError:
            skipped = True
            continue
        values[device] = mib / 1024
    if not values:
        return {}, "nvidia-smi reported no GPU memory readings"
    return values, "Some GPU memory readings are unavailable" if skipped else ""


class LiveGpuMemory:
    """Publish bounded, immutable histories indexed by seconds from the first poll."""

    def __init__(self) -> None:
        self._start: float | None = None
        self.curves: dict[int, Series] = {}
        self.message = ""

    def sample(self) -> None:
        """Perform one blocking read. Call from a single background worker."""
        values, message = _read_used_gib()
        now = time.monotonic()
        if self._start is None:
            self._start = now
        elapsed = int(now - self._start)
        curves = {}
        for device in sorted(self.curves.keys() | values.keys()):
            previous = self.curves.get(device, ())
            value = values.get(device, math.nan)
            # Keep a break even when an outage and recovery fall in one second.
            if previous and previous[-1][0] == elapsed:
                if math.isfinite(previous[-1][1]) == math.isfinite(value):
                    previous = previous[:-1]
            curves[device] = (previous + ((elapsed, value),))[-HISTORY_LIMIT:]
        self.curves = curves
        self.message = message
