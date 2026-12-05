import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tbterm.session import Session, SessionStore


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "state"
        self.store = SessionStore(self.root / "project" / "runs", self.directory)
        self.session = Session("run A", ["loss", "val/α", None], 1, True, {"custom": True}, False)

    def test_isolates_directories_and_recognizes_equivalent_paths(self):
        self.assertIsNone(self.store.load())
        self.store.save(self.session)
        same = SessionStore(self.root / "project" / "temp" / ".." / "runs", self.directory)
        other = SessionStore(self.root / "other" / "runs", self.directory)
        self.assertEqual(same.load(), self.session)
        self.assertIsNone(other.load())
        self.assertFalse((self.root / "project").exists())

    def test_preserves_an_intentionally_empty_dashboard(self):
        empty = Session(None, [], 0, False, {}, False)
        self.store.save(empty)
        self.assertEqual(self.store.load(), empty)

    def test_round_trips_gpu_panes_and_loads_older_scalar_dashboards(self):
        overlay_session = replace(self.session, metrics=[None, "loss", None], overlays={0: "live", 2: "logged:gpu/memory"})
        self.store.save(overlay_session)
        self.assertEqual(self.store.load(), overlay_session)
        encoded = json.loads(self.store.path.read_text(encoding="utf-8"))
        self.assertEqual(encoded["overlays"], {"0": "live", "2": "logged:gpu/memory"})

        older = {"version": 1, **vars(self.session)}
        del older["overlays"]
        self.store.path.write_text(json.dumps(older), encoding="utf-8")
        self.assertEqual(self.store.load(), self.session)

    def test_rejects_bad_gpu_indices_sources_and_scalar_conflicts(self):
        self.store.save(self.session)
        record = json.loads(self.store.path.read_text(encoding="utf-8"))
        for sources in [{"1": "live"}, {"3": "live"}, {"02": "live"}, {"2": "logged:"}, {"2": ""}]:
            with self.subTest(sources=sources):
                self.store.path.write_text(json.dumps({**record, "overlays": sources}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.load()

    def test_failed_replace_keeps_previous_complete_state(self):
        self.store.save(self.session)
        with patch("tbterm.session.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.store.save(replace(self.session, run="run B"))
        self.assertEqual(self.store.load(), self.session)
        self.assertEqual(list(self.store.path.parent.iterdir()), [self.store.path])

    def test_rejects_malformed_and_unsupported_records(self):
        self.store.save(self.session)
        original = json.loads(self.store.path.read_text(encoding="utf-8"))
        for field, value in [("version", 3), ("metrics", "loss"), ("active", True), ("active", 3)]:
            with self.subTest(field=field, value=value):
                self.store.path.write_text(json.dumps({**original, field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.load()
        self.store.path.write_text("{", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.load()
