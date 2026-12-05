import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from tbterm.ui import RunViewer


class RestoreViewTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.curves = {tag: ((1, float(index)),) for index, tag in enumerate("abcdef")}

    @asynccontextmanager
    async def open_dashboard(self, runs):
        viewer = RunViewer(self.root / "logs", refresh_seconds=60, state_dir=self.root / "state")
        viewer.store.runs = runs
        with patch.object(viewer.store, "refresh"):
            async with viewer.run_test(size=(110, 38)) as pilot:
                await viewer.workers.wait_for_complete()
                await pilot.pause()
                yield viewer, pilot

    async def test_restores_run_metrics_split_tabs_and_zoom_before_data_arrives(self):
        async with self.open_dashboard({"train": self.curves, "valid": self.curves}) as (app, pilot):
            await pilot.press("1", "end", "enter")
            await pilot.click("#chart-1")
            await pilot.press("2", "end", "enter")
            self.assertEqual(app.sessions.load().metrics, ["a", "f", "c", "d"])
            await pilot.press("m", "home", "enter", "enter")
            await pilot.click("#tab-0")
            self.assertEqual(app.dashboard.tab_ids(0), (0, 1))
            before_resize = app.sessions.load().layout
            await pilot.press("shift+down")
            self.assertNotEqual(app.sessions.load().layout, before_resize)
            await pilot.click("#zoom-3")

            # Inspect the disk while this SSH session is still running.
            saved = app.sessions.load()
            self.assertEqual(saved.run, "valid")
            self.assertEqual(saved.active, 3)
            self.assertTrue(saved.zoomed)
            self.assertEqual(saved.layout, app.dashboard.model.to_dict())

        async with self.open_dashboard({"train": self.curves}) as (app, pilot):
            self.assertEqual(app.sessions.load(), saved)
            self.assertEqual(app.run_selector.value, "valid")
            self.assertEqual([pane.metric for pane in app.panes[:4]], saved.metrics)
            self.assertEqual(app.dashboard.model.to_dict(), saved.layout)
            self.assertEqual(app.dashboard.model.group(1).selected, 0)
            self.assertTrue(app.dashboard.zoomed)
            self.assertTrue(app.panes[3].display)
            self.assertFalse(app.panes[1].chart.points)

            app.store.runs["valid"] = {"a": ((2, 1.0),)}
            await pilot.press("r")
            await app.workers.wait_for_complete()
            self.assertEqual(app.panes[1].metric, "f")
            self.assertFalse(app.panes[1].chart.points)
            app.store.runs["valid"]["f"] = ((3, 5.0),)
            await pilot.press("r")
            await app.workers.wait_for_complete()
            self.assertEqual(app.panes[1].chart.points, ((3, 5.0),))

    async def test_buttons_remove_middle_and_last_graph_without_resurrecting_them(self):
        runs = {"train": self.curves, "valid": self.curves}
        async with self.open_dashboard(runs) as (app, pilot):
            await pilot.click("#add-graph")
            self.assertEqual(app.sessions.load().metrics, ["a", "b", "c", "d", "e"])
            await pilot.click("#close-1")
            await pilot.press("r")
            self.assertEqual(app.sessions.load().metrics, ["a", "c", "d", "e"])

        async with self.open_dashboard(runs) as (app, pilot):
            self.assertEqual([pane.metric for pane in app.panes[:4]], ["a", "c", "d", "e"])
            for count in range(4, 0, -1):
                visible = next(pane for pane in app.panes[:count] if pane.display)
                await pilot.click(f"#close-{visible.index}")
                self.assertEqual(app.dashboard.count, count - 1)
            await pilot.press("1", "end", "enter", "r")
            await app.workers.wait_for_complete()
            self.assertEqual(app.sessions.load().metrics, [])
            self.assertFalse(any(pane.display for pane in app.panes))

        async with self.open_dashboard(runs) as (app, pilot):
            self.assertEqual(app.dashboard.count, 0)
            self.assertFalse(any(pane.display for pane in app.panes))
            await pilot.click("#add-graph")
            self.assertEqual(app.sessions.load().metrics, ["a"])
            self.assertEqual(app.dashboard.tab_ids(0), (0,))
