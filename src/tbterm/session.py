"""Store dashboard preferences on the machine that owns the event logs."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from platformdirs import user_state_path


@dataclass
class Session:
    run: str | None
    metrics: list[str | None]
    active: int
    zoomed: bool
    layout: dict
    automatic: bool
    overlays: dict[int, str] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: object) -> "Session":
        if not isinstance(record, dict):
            raise ValueError("Invalid dashboard state")
        version = record.get("version")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported dashboard state version")
        fields = {"version", "run", "metrics", "active", "zoomed", "layout", "automatic"}
        if version == 2:
            fields.add("overlays")
        if set(record) != fields:
            raise ValueError("Invalid dashboard state fields")
        run = record["run"]
        metrics = record["metrics"]
        active = record["active"]
        if run is not None and not isinstance(run, str):
            raise ValueError("Invalid saved run")
        if not isinstance(metrics, list) or any(m is not None and not isinstance(m, str) for m in metrics):
            raise ValueError("Invalid saved metrics")
        if type(active) is not int or not 0 <= active < max(1, len(metrics)):
            raise ValueError("Invalid saved active graph")
        if not isinstance(record["layout"], dict):
            raise ValueError("Invalid saved layout")
        if not isinstance(record["zoomed"], bool) or not isinstance(record["automatic"], bool):
            raise ValueError("Invalid saved display options")
        overlays = {}
        sources = record.get("overlays", {})
        if not isinstance(sources, dict):
            raise ValueError("Invalid GPU graph sources")
        for key, source in sources.items():
            if not isinstance(key, str) or not key.isascii() or not key.isdecimal():
                raise ValueError("Invalid GPU graph index")
            index = int(key)
            if str(index) != key or index >= len(metrics) or metrics[index] is not None:
                raise ValueError("Invalid GPU graph index")
            if not isinstance(source, str) or not (
                source == "live" or (source.startswith("logged:") and source[7:])
            ):
                raise ValueError("Invalid GPU graph source")
            overlays[index] = source
        return cls(run, metrics, active, record["zoomed"], record["layout"], record["automatic"], overlays)


class SessionStore:
    def __init__(self, logdir: Path, directory: Path | None = None) -> None:
        canonical = os.path.normcase(os.fspath(logdir.expanduser().resolve()))
        key = hashlib.sha256(os.fsencode(canonical)).hexdigest()
        if directory is None:
            directory = user_state_path("tbterm", appauthor=False)
        self.path = directory / "layouts" / f"{key}.json"

    def load(self) -> Session | None:
        try:
            with self.path.open(encoding="utf-8") as file:
                record = json.load(file)
        except FileNotFoundError:
            return None
        except RecursionError as exc:
            raise ValueError("Dashboard state is nested too deeply") from exc
        return Session.from_record(record)

    def save(self, session: Session) -> None:
        if not isinstance(session.overlays, dict) or any(type(i) is not int for i in session.overlays):
            raise ValueError("Invalid GPU graph indices")
        record = {"version": 2, **vars(session), "overlays": {str(i): s for i, s in session.overlays.items()}}
        Session.from_record(record)
        try:
            payload = json.dumps(record, allow_nan=False, separators=(",", ":"))
        except (TypeError, RecursionError) as exc:
            raise ValueError("Invalid dashboard state") from exc
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # A concurrent reader or a disconnected SSH process must see a complete file.
        temporary = tempfile.NamedTemporaryFile(
            dir=self.path.parent, prefix=f".{self.path.stem}.", suffix=".tmp",
            mode="w", encoding="utf-8", delete=False,
        )
        try:
            with temporary as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary.name, self.path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
