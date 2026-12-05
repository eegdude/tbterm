import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tbterm.chart import scalar_chart
from tbterm.ui import RunViewer


class DockViewerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = RunViewer(Path(temp.name), refresh_seconds=60, state_dir=Path(temp.name) / "state")
        curves = {f"metric-{i}": tuple((s, (s + i) % 97) for s in range(4096)) for i in range(6)}
        self.app.store.runs = {"run": curves}
        with patch.object(self.app.store, "refresh"):
            session = self.app.run_test(size=(110, 42))
            self.pilot = await session.__aenter__()
            self.addAsyncCleanup(session.__aexit__, None, None, None)
            for _ in range(100):
                if self.app.panes[3].metric is not None:
                    break
                await asyncio.sleep(.02)
            self.assertIsNotNone(self.app.panes[3].metric)
            await self.pilot.pause(.25)

    async def drag(self, source, target, at_bottom=False):
        pane = self.app.panes[target]
        x = pane.region.x + pane.region.width // 2
        y = pane.region.bottom - 2 if at_bottom else pane.region.y + pane.region.height // 2
        await self.pilot.mouse_down(f"#grip-{source}")
        await self.pilot.hover(offset=(x, y))
        await self.pilot.mouse_up(offset=(x, y))
        await self.pilot.pause()

    async def test_mouse_stacks_three_tabs_then_splits_one_below(self):
        first_metrics = [pane.metric for pane in self.app.panes]
        await self.drag(0, 1)
        await self.drag(2, 0)
        board = self.app.dashboard
        self.assertEqual(set(board.tab_ids(2)), {0, 1, 2})
        self.assertTrue(self.app.panes[2].display)
        await self.pilot.click("#tab-1")
        self.assertTrue(self.app.panes[1].display)
        self.assertFalse(self.app.panes[2].display)
        await self.drag(3, 1, at_bottom=True)
        self.assertEqual(self.app.panes[3].region.x, self.app.panes[1].region.x)
        self.assertGreater(self.app.panes[3].region.y, self.app.panes[1].region.y)
        self.assertEqual([pane.metric for pane in self.app.panes], first_metrics)

    async def test_keyboard_moves_and_adds_a_fifth_pane(self):
        await self.pilot.press("m", "enter", "enter")
        board = self.app.dashboard
        self.assertEqual(set(board.tab_ids(0)), {0, 1})
        await self.pilot.press("right_square_bracket")
        self.assertTrue(self.app.panes[1].display)
        await self.pilot.press("plus")
        self.assertEqual(set(board.tab_ids(4)), {0, 1, 4})
        self.assertEqual(self.app.panes[4].metric, "metric-4")
        await self.pilot.press("minus")
        self.assertEqual(set(board.tab_ids(0)), {0, 1})
        self.assertFalse(self.app.panes[4].display)

    async def test_three_rows_keep_their_curves_in_an_80_by_24_terminal(self):
        await self.pilot.press("minus")
        self.assertTrue(self.app.dashboard.dock(1, 0, "bottom"))
        self.assertTrue(self.app.dashboard.dock(2, 1, "bottom"))
        await self.pilot.resize_terminal(80, 24)
        await self.pilot.pause(.25)
        for pane in self.app.panes[:3]:
            self.assertTrue(pane.display)
            self.assertEqual(pane.region.width, 80)
            self.assertRegex(pane.chart.content.plain, "[\u2801-\u28ff]")

    async def test_full_histories_are_not_replotted_during_divider_drag(self):
        pane = self.app.panes[0]
        before = pane.region
        divider = self.app.query_one("#split-x")
        x, y = divider.region.offset
        with patch("tbterm.panes.scalar_chart", wraps=scalar_chart) as raster:
            await self.pilot.mouse_down(divider)
            for offset in (2, 6, 9):
                await self.pilot.hover(offset=(x + offset, y))
            await self.pilot.pause(.25)
            self.assertEqual(pane.region, before)
            self.assertEqual(raster.call_count, 0)
            await self.pilot.mouse_up(offset=(x + 9, y))
            await self.pilot.pause(.3)
            self.assertGreater(pane.region.width, before.width)
            self.assertGreater(raster.call_count, 0)
            self.assertLessEqual(raster.call_count, 4)

    async def test_cancel_drag_keeps_layout_and_releases_mouse(self):
        board = self.app.dashboard
        x, y = map(int, self.app.panes[1].region.center)
        await self.pilot.mouse_down("#grip-0")
        await self.pilot.hover(offset=(x, y))
        self.assertTrue(board.guide.display)
        await self.pilot.press("escape")
        await self.pilot.mouse_up(offset=(x, y))
        self.assertFalse(board.guide.display)
        self.assertIsNone(self.app.mouse_captured)
        self.assertEqual(board.tab_ids(0), (0,))
