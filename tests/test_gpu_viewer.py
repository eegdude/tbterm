import subprocess
import tempfile
import unittest
from contextlib import asynccontextmanager, closing
from pathlib import Path
from unittest.mock import patch

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from tbterm.ui import RunViewer


class GpuViewerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.logs = self.root / "logs"
        with closing(EventFileWriter(str(self.logs / "train"))) as writer:
            for step in (10, 20):
                values = {"loss": 1 / step, "gpu/0/memory_used_gib": 1 + step, "gpu/1/memory_used_gib": 2 + step}
                summary = summary_pb2.Summary(value=[
                    summary_pb2.Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()
                ])
                writer.add_event(event_pb2.Event(step=step, summary=summary))

    @asynccontextmanager
    async def open_dashboard(self):
        app = RunViewer(self.logs, refresh_seconds=60, state_dir=self.root / "state")
        async with app.run_test(size=(110, 38)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            yield app, pilot

    async def test_logged_overlay_is_saved_and_retains_each_device_history(self):
        with patch("tbterm.gpu._read_used_gib") as read_live:
            async with self.open_dashboard() as (app, pilot):
                count = app.dashboard.count
                await pilot.press("g", "enter")
                self.assertEqual(app.dashboard.active, count)
                pane = app.panes[count]
                curves = {0: ((10, 11.0), (20, 21.0)), 1: ((10, 12.0), (20, 22.0))}
                self.assertEqual(pane.chart.overlay.curves, curves)
                self.assertEqual(pane.chart.overlay.unit, "GiB")
                stored = app.sessions.load()
                self.assertTrue(stored.overlays[count].startswith("logged:"))
                self.assertIsNone(stored.metrics[count])
            async with self.open_dashboard() as (app, pilot):
                self.assertEqual(app._gpu_panes, stored.overlays)
                self.assertEqual(app.panes[count].chart.overlay.curves, curves)
            read_live.assert_not_called()

    async def test_switching_to_live_and_closing_an_earlier_pane_remaps_the_source(self):
        with patch("tbterm.gpu._read_used_gib", return_value=({1: 1.5, 3: 7.25}, "")) as read_live:
            async with self.open_dashboard() as (app, pilot):
                await pilot.press("g", "enter", "2", "end", "enter", "r")
                await app.workers.wait_for_complete()
                await pilot.pause()
                slot = app.dashboard.active
                self.assertEqual(app._gpu_panes, {slot: "live"})
                reading = app.panes[slot].chart.overlay
                self.assertEqual({device: points[-1][1] for device, points in reading.curves.items()},
                                 {1: 1.5, 3: 7.25})
                read_live.assert_called()
                await pilot.click("#close-1")
                self.assertEqual(app.sessions.load().overlays, {slot - 1: "live"})
            async with self.open_dashboard() as (app, pilot):
                self.assertEqual(app._gpu_panes, {slot - 1: "live"})
                await pilot.press("r")
                await app.workers.wait_for_complete()
                self.assertEqual(set(app.panes[slot - 1].chart.overlay.curves), {1, 3})

    async def test_empty_directory_live_probe_recovers_and_stops_when_closed(self):
        self.logs = self.root / "empty"
        self.logs.mkdir()
        async with self.open_dashboard() as (app, pilot):
            with patch("tbterm.gpu.subprocess.run", side_effect=FileNotFoundError) as probe:
                await pilot.press("g")
                self.assertEqual(list(app.screen.choices), ["live"])
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                await pilot.pause(.2)
                slot = app.dashboard.active
                chart = app.panes[slot].chart
                self.assertIn("nvidia-smi was not found", chart.content.plain)

                probe.side_effect = None
                probe.return_value = subprocess.CompletedProcess("nvidia-smi", 0, stdout="0, 2048\n")
                await pilot.press("r")
                await app.workers.wait_for_complete()
                self.assertEqual(chart.overlay.curves[0][-1][1], 2.0)
                self.assertEqual(chart.overlay.message, "")

                await pilot.click(f"#close-{slot}")
                before_refresh = probe.call_count
                await pilot.press("r")
                await app.workers.wait_for_complete()
                self.assertEqual(app._gpu_panes, {})
                self.assertEqual(probe.call_count, before_refresh)
