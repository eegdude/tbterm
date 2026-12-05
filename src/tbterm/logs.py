"""Incrementally read local TensorBoard scalar series."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from google.protobuf.message import DecodeError
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.backend.event_processing.io_wrapper import IsSummaryEventsFile
from tensorboard.compat import tf
from tensorboard.compat.proto import event_pb2
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.util import tensor_util


HISTORY_LIMIT = 4096
Series = tuple[tuple[int, float], ...]


class _Stamp(NamedTuple):
    inode: int
    size: int
    modified_ns: int

    @classmethod
    def read(cls, path: Path) -> _Stamp:
        stat = path.stat()
        return cls(stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _scalar(value: Summary.Value, plugin: str) -> float | None:
    kind = value.WhichOneof("value")
    if kind == "simple_value":
        return value.simple_value
    if kind != "tensor" or plugin not in ("", "scalars"):
        return None
    shape = value.tensor.tensor_shape
    if shape.unknown_rank or shape.dim:
        return None
    # Check the shape before decoding: image and histogram tensors may be large.
    try:
        item = tensor_util.make_ndarray(value.tensor).item()
        if isinstance(item, (bool, float, int)):
            return float(item)
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


class _RunReader:
    def __init__(self) -> None:
        self.files: dict[Path, _Stamp] = {}
        self.loader: LegacyEventFileLoader | None = None
        self.history: dict[str, dict[int, float]] = {}
        self.plugins: dict[str, str] = {}
        self.series: dict[str, Series] = {}

    def needs_replay(self, files: dict[Path, _Stamp]) -> bool:
        # Files are in TensorBoard's lexicographic read order. The cursor is
        # retained for the last file; older files have already been closed.
        old_paths = list(self.files)
        if not old_paths:
            return False
        if list(files)[: len(old_paths)] != old_paths:
            return True
        if any(self.files[p] != files[p] for p in old_paths[:-1]):
            return True
        old = self.files[old_paths[-1]]
        new = files[old_paths[-1]]
        return new.inode != old.inode or new.size < old.size or (
            new.size == old.size and new.modified_ns != old.modified_ns
        )

    def update(self, files: dict[Path, _Stamp]) -> None:
        if self.files == files:
            return
        dirty: set[str] = set()
        for path, stamp in files.items():
            if self.files.get(path) == stamp:
                continue
            if path not in self.files or self.loader is None:
                self.loader = LegacyEventFileLoader(str(path))
            for event in self.loader.Load():
                if (
                    event.HasField("session_log")
                    and event.session_log.status == event_pb2.SessionLog.START
                ):
                    # A training job resumed from a checkpoint. Remove points
                    # from the discarded branch, including its restart step.
                    for tag, history in self.history.items():
                        self.history[tag] = {s: v for s, v in history.items() if s < event.step}
                        dirty.add(tag)
                for value in event.summary.value:
                    tag = value.tag
                    plugin = value.metadata.plugin_data.plugin_name
                    if plugin:
                        self.plugins[tag] = plugin
                    number = _scalar(value, self.plugins.get(tag, ""))
                    if number is None:
                        continue
                    history = self.history.setdefault(tag, {})
                    history[event.step] = number
                    dirty.add(tag)
                    if len(history) >= HISTORY_LIMIT * 2:
                        self.history[tag] = dict(sorted(history.items())[-HISTORY_LIMIT:])
        if dirty:
            updated = self.series.copy()
            for tag in dirty:
                points = tuple(sorted(self.history[tag].items())[-HISTORY_LIMIT:])
                self.history[tag] = dict(points)
                if points:
                    updated[tag] = points
                else:
                    updated.pop(tag, None)
            self.series = updated
        self.files = files


class LogStore:
    """A refresh publishes a new snapshot, safe for the UI to keep displaying."""

    def __init__(self, logdir: Path) -> None:
        self.logdir = Path(logdir).expanduser()
        self.runs: dict[str, dict[str, Series]] = {}
        self.warnings: list[str] = []
        self._readers: dict[str, _RunReader] = {}

    def refresh(self) -> None:
        warnings: list[str] = []
        runs: dict[str, dict[str, Series]] = {}
        readers: dict[str, _RunReader] = {}

        def discovery_error(exc: OSError) -> None:
            warnings.append(str(exc))

        for directory, _, names in os.walk(self.logdir, onerror=discovery_error):
            folder = Path(directory)
            paths = [folder / name for name in sorted(names) if IsSummaryEventsFile(name)]
            if not paths:
                continue
            run = folder.relative_to(self.logdir).as_posix()
            try:
                files = {path: _Stamp.read(path) for path in paths}
                reader = self._readers.get(run)
                if reader is None or reader.needs_replay(files):
                    reader = _RunReader()
                reader.update(files)
                runs[run] = reader.series
                readers[run] = reader
            except (OSError, DecodeError, tf.errors.OpError) as exc:
                warnings.append(f"{run}: {exc}")
                # Retry from disk after a failed read. A snapshot already on
                # display remains valid even when a writer is rotating a file.
                if run in self.runs:
                    runs[run] = self.runs[run]
        self._readers = readers
        self.warnings = warnings
        self.runs = runs
