import math
import unittest
from unittest.mock import patch

from tbterm.chart import gpu_color, overlay_chart, overlay_legend
from tbterm.panes import ScalarPlot


class OverlayChartTest(unittest.TestCase):
    def test_device_series_share_both_axes_without_interpolating_outside_their_history(self):
        chart = overlay_chart(
            {0: [(0, 0), (2, 0)], 8: [(6, 9), (8, 9)]}, 45, 10, unit="GiB", x_label="step"
        )
        lines = chart.split("\n")
        self.assertEqual(lines[0].plain, "GPU 0 0 GiB  GPU 8 9 GiB")
        self.assertEqual(lines[-1].plain.split(), ["step", "0", "8"])
        top, bottom = (lines[i].plain.split("│") for i in (1, -3))
        self.assertEqual(top[0].strip(), "9")
        self.assertEqual(bottom[0].strip(), "0")
        self.assertTrue(top[1].startswith(" " * 25))
        self.assertTrue(bottom[1].endswith(" " * 25))
        self.assertEqual({span.style for span in lines[1].spans}, {gpu_color(8)})
        self.assertEqual({span.style for span in lines[-3].spans}, {gpu_color(0)})

    def test_coincident_lines_share_cells_and_each_device_keeps_its_color(self):
        points = [(1, 123), (10, 123)]
        curves = {gpu: points for gpu in range(16)}
        chart = overlay_chart(curves, 80, 14, unit="MiB", x_label="s")
        colors_on_curve = {
            span.style for span in chart.spans
            if "\u2800" < chart.plain[span.start] <= "\u28ff"
        }
        self.assertEqual(colors_on_curve, {gpu_color(gpu) for gpu in curves})
        self.assertEqual(len(colors_on_curve), len(curves))
        single = overlay_chart({15: points}, 80, 14, unit="MiB", x_label="s")
        self.assertIn(gpu_color(15), {span.style for span in single.spans})

    def test_missing_values_break_the_curve(self):
        chart = overlay_chart({0: [(0, 2), (1, math.nan), (2, 2)]}, 36, 7,
                              unit="GiB", x_label="step")
        trace = next(line.split("│")[1] for line in chart.plain.splitlines()
                     if "│" in line and any("\u2800" < c <= "\u28ff" for c in line))
        self.assertTrue(trace[0].strip() and trace[-1].strip())
        self.assertFalse(trace[1:-1].strip())

    def test_compact_legend_and_no_data(self):
        curves = {i: [(0, 2 + i)] for i in range(8)}
        for width, height in ((8, 2), (14, 3), (30, 8), (1, 1)):
            chart = overlay_chart(curves, width, height, unit="MiB", x_label="step")
            lines = chart.plain.splitlines()
            self.assertLessEqual(len(lines), height)
            self.assertTrue(all(len(line) <= width for line in lines))
        self.assertIn("GPU 7 9 MiB", overlay_legend(curves, "MiB").plain)
        chart = overlay_chart({}, 60, 10, unit="GiB", x_label="s", message="No NVIDIA GPU found")
        self.assertEqual(chart.plain, "No NVIDIA GPU found")
        invalid = overlay_chart({1: [(0, math.nan)]}, 50, 5, unit="GiB", x_label="step")
        self.assertIn("No finite", invalid.plain)

    def test_refresh_reuses_equal_data_and_detects_changes_to_mutable_buffers(self):
        plot = ScalarPlot()
        samples = [(2, 1.0)]
        with patch.object(plot, "redraw") as redraw:
            plot.set_overlay({0: samples}, "MiB", "step", "")
            plot.set_overlay({0: list(samples)}, "MiB", "step", "")
            redraw.assert_called_once()
            samples.append((3, 5.0))
            plot.set_overlay({0: samples}, "MiB", "step", "")
            self.assertEqual(redraw.call_count, 2)
            plot.set_series([(0, 3.0)])
            self.assertIsNone(plot.overlay)
            self.assertIsNone(plot.tooltip)


if __name__ == "__main__":
    unittest.main()
