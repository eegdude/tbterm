import asyncio
import unittest
from unittest.mock import patch

from textual.app import App, ComposeResult

from tbterm.chart import scalar_chart
from tbterm.panes import ScalarPlot


class ChartApp(App):
    def compose(self) -> ComposeResult:
        yield ScalarPlot()


class ResizeTest(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_resizes_share_one_render_of_the_latest_history(self):
        samples = tuple((step, float(step % 50)) for step in range(4096))
        latest = samples[1:] + ((4096, 12.5),)
        async with ChartApp().run_test(size=(80, 20)) as pilot:
            chart = pilot.app.query_one(ScalarPlot)
            chart.set_series(samples)
            with patch.object(chart, "RESIZE_DELAY", 0.5), patch(
                "tbterm.panes.scalar_chart", wraps=scalar_chart
            ) as rasterize:
                for width in (72, 65, 60):
                    await pilot.resize_terminal(width, 20)
                chart.set_series(latest)
                rasterize.assert_not_called()
                await asyncio.sleep(chart.RESIZE_DELAY + 0.05)
                rasterize.assert_called_once_with(latest, 60, 21)
                chart.redraw()
                rasterize.assert_called_once_with(latest, 60, 21)

                rasterize.reset_mock()
                chart.display = False
                await pilot.pause()
                chart.set_series(samples)
                rasterize.assert_not_called()
                chart.display = True
                await pilot.pause()
                await asyncio.sleep(chart.RESIZE_DELAY + 0.05)
                rasterize.assert_called_once_with(samples, 60, 21)
