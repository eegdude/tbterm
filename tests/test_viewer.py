import asyncio
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from textual.widgets import Select

from tbterm.ui import RunViewer, ScalarPlot


def write_value(writer, tag, step, value):
    summary = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=value)])
    writer.add_event(event_pb2.Event(step=step, summary=summary))
    writer.flush()


async def wait_for(check):
    async def poll():
        while not check():
            await asyncio.sleep(0.02)

    await asyncio.wait_for(poll(), timeout=6)


class ViewerTest(unittest.IsolatedAsyncioTestCase):
    async def test_keyboard_selection_survives_live_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = RunViewer(root, refresh_seconds=0.15, state_dir=root / "state")
            async with app.run_test(size=(60, 18)) as pilot:
                plot = app.query_one(ScalarPlot)
                self.assertFalse(plot.points)
                train = EventFileWriter(str(root / "train"))
                valid = EventFileWriter(str(root / "valid"))
                try:
                    write_value(train, "loss", 1, 0.75)
                    write_value(valid, "accuracy", 1, 0.5)
                    write_value(valid, "loss", 1, 0.625)
                    run = app.query_one("#run", Select)
                    metric = app.query_one("#metric", Select)
                    await wait_for(lambda: run.value == "train" and bool(plot.points))
                    await pilot.press("1", "down", "enter")
                    await wait_for(lambda: run.value == "valid")
                    await pilot.press("2", "home", "enter")
                    await wait_for(lambda: metric.value == "accuracy" and list(plot.points) == [(1, 0.5)])

                    write_value(valid, "accuracy", 2, 0.875)
                    await wait_for(lambda: len(plot.points) == 2)
                    self.assertEqual((run.value, metric.value), ("valid", "accuracy"))
                    self.assertEqual(plot.points[-1], (2, 0.875))
                    await pilot.resize_terminal(40, 14)
                    await pilot.press("r", "q")
                finally:
                    train.close()
                    valid.close()

    async def test_panes_keep_independent_metrics_across_refresh_and_run_changes(self):
        tags = ("accuracy", "learning_rate", "loss", "val_loss", "weight_norm")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("run-a", "run-b"):
                with closing(EventFileWriter(str(root / name))) as writer:
                    for index, tag in enumerate(tags):
                        write_value(writer, tag, 1, index)

            app = RunViewer(root, refresh_seconds=0.15, state_dir=root / "state")
            async with app.run_test(size=(110, 34)) as pilot:
                panes = [app.query_one(f"#pane-{i}") for i in range(4)]
                await wait_for(lambda: all(pane.metric for pane in panes))
                await pilot.pause()
                original = [pane.metric for pane in panes]
                self.assertEqual(len(set(original)), 4)
                colors = set()
                for pane in panes:
                    chart = pane.query_one(ScalarPlot)
                    colored_trace = [span for span in chart.content.spans if span.style == chart.trace_color]
                    self.assertTrue(colored_trace)
                    colors.add(chart.trace_color)
                self.assertEqual(len(colors), 4)
                self.assertTrue(all(pane.display for pane in panes))

                await pilot.click(panes[1].query_one(ScalarPlot), offset=(2, 1))
                await pilot.press("2", "end", "enter")
                chosen = [original[0], "weight_norm", *original[2:]]
                self.assertEqual([pane.metric for pane in panes], chosen)
                chart = panes[1].query_one(ScalarPlot)

                with closing(EventFileWriter(str(root / "run-a"))) as writer:
                    write_value(writer, "weight_norm", 2, 8.5)
                    await wait_for(lambda: chart.points[-1] == (2, 8.5))
                self.assertEqual([pane.metric for pane in panes], chosen)
                await pilot.press("1", "down", "enter")
                await wait_for(lambda: app.query_one("#run", Select).value == "run-b")
                self.assertEqual([pane.metric for pane in panes], chosen)
                self.assertEqual(list(chart.points), [(1, 4.0)])

    async def test_drag_resize_zoom_and_compact_navigation(self):
        with tempfile.TemporaryDirectory() as temp:
            with closing(EventFileWriter(temp)) as writer:
                for tag in ("a", "b", "c", "d"):
                    write_value(writer, tag, 1, 0.5)

            app = RunViewer(Path(temp), refresh_seconds=60, state_dir=Path(temp) / "state")
            async with app.run_test(size=(110, 34)) as pilot:
                panes = [app.query_one(f"#pane-{i}") for i in range(4)]
                await wait_for(lambda: all(pane.metric for pane in panes))
                await pilot.pause()
                before = panes[0].region
                divider = app.query_one("#split-x")
                x, y = divider.region.offset
                await pilot.mouse_down(divider)
                await pilot.hover(offset=(x + 7, y))
                await pilot.mouse_up(offset=(x + 7, y))
                self.assertGreater(panes[0].region.width, before.width)
                await pilot.press("shift+down")
                self.assertGreater(panes[0].region.height, before.height)
                split_size = panes[0].region.size

                await pilot.click("#zoom-2")
                self.assertEqual([pane.display for pane in panes], [False, False, True, False])
                self.assertGreater(panes[2].region.width, split_size.width)
                await pilot.press("z")
                self.assertTrue(all(pane.display for pane in panes))
                self.assertEqual(panes[0].region.size, split_size)

                await pilot.resize_terminal(40, 14)
                self.assertEqual([pane.display for pane in panes], [False, False, True, False])
                await pilot.press("p")
                self.assertEqual([pane.display for pane in panes], [False, False, False, True])
                await pilot.press("2")
                self.assertTrue(panes[3].query_one(Select).expanded)
                await pilot.press("escape")
                await pilot.resize_terminal(110, 34)
                self.assertTrue(all(pane.display for pane in panes))
