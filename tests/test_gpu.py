import math
import subprocess
import unittest
from unittest.mock import patch

from tbterm.gpu import LiveGpuMemory, logged_groups


class LoggedGpuTest(unittest.TestCase):
    def test_device_tags_keep_units_metrics_and_experiments_separate(self):
        a = ((4, 8.0),)
        b = ((8, 24.0),)
        tags = {
            "gpu/10/memory_used_GiB": b,
            "gpu/2/memory_used_GiB": a,
            "gpu/2/memory_used_bytes": a,
            "gpu/2/memory_reserved_GiB": a,
            "system/gpu.2.memoryAllocated": a,
            "GPU_id: 2/memory.used (MB)": a,
            "gpu/2/temperature": a,
            "gpu/2/host_memory_used_gib": a,
            "gpu/2/memory_clock_mhz": a,
            "gpu/2/utilization.memory": a,
            "gpu/2/memory_loss": a,
            "gpu/2/gpu/3/memory_used_GiB": a,
            "memory_used_GiB": a,
        }
        runs = {"train": tags, "other": {"gpu/5/memory_used_GiB": a}}
        groups = logged_groups(runs, "train")
        self.assertEqual(len(groups), 5)
        used = groups["tag/gpu/{gpu}/memory_used_GiB"]
        self.assertEqual(used.unit, "GiB")
        self.assertEqual(list(used.curves), [2, 10])
        self.assertIs(used.curves[2], a)
        self.assertIs(used.curves[10], b)
        self.assertEqual(groups["tag/gpu/{gpu}/memory_used_bytes"].unit, "B")
        self.assertEqual(groups["tag/system/gpu.{gpu}.memoryAllocated"].unit, "")
        self.assertEqual(groups["tag/GPU_id: {gpu}/memory.used (MB)"].unit, "MB")
        self.assertFalse(logged_groups(runs, "missing"))
        self.assertFalse(logged_groups(runs, None))

    def test_sibling_device_runs_share_one_tag_at_a_single_scope(self):
        tag = "gpu/memory_used_gib"
        runs = {
            "GPU 0": {tag: ((1, 0.0),)},
            "exp": {"loss": ((1, 9.0),)},
            "exp/GPU 0": {tag: ((1, 1.0),)},
            "exp/GPU 3": {
                tag: ((2, 3.0),),
                "cpu/memory_used_gib": ((2, 7.0),),
                "system/memory_used_gib": ((2, 8.0),),
            },
            "other/GPU 3": {tag: ((3, 5.0),)},
        }
        key = "run/GPU {gpu} · gpu/memory_used_gib"
        for selected in ("exp", "exp/GPU 0", "exp/GPU 3"):
            with self.subTest(selected=selected):
                groups = logged_groups(runs, selected)
                self.assertEqual(list(groups), [key])
                self.assertEqual(groups[key].curves, {0: ((1, 1.0),), 3: ((2, 3.0),)})
        self.assertEqual(logged_groups(runs, "GPU 0")[key].curves, {0: ((1, 0.0),)})


def _output(rows, code=0):
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=rows, stderr="")


class LiveGpuTest(unittest.TestCase):
    @patch("tbterm.gpu.time.monotonic", side_effect=[100.5, 103.5, 111.0, 115.0])
    @patch("tbterm.gpu.subprocess.run")
    def test_numeric_identity_units_elapsed_time_outages_and_recovery(self, run, clock):
        run.side_effect = [
            _output("2, 4096\n0, 512\n"),
            _output("0, 0\n2, [N/A]\n"),
            subprocess.TimeoutExpired("nvidia-smi", 3),
            _output("2, 1024\n0, 128\n"),
        ]
        live = LiveGpuMemory()
        self.assertFalse(run.called)
        live.sample()
        self.assertEqual(live.curves, {0: ((0, 0.5),), 2: ((0, 4.0),)})
        self.assertEqual(live.message, "")
        self.assertEqual(run.call_args.args[0], [
            "nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
        ])
        self.assertGreater(run.call_args.kwargs["timeout"], 0)
        snapshot = live.curves
        live.sample()
        self.assertIn("unavailable", live.message)
        self.assertTrue(math.isnan(live.curves[2][1][1]))
        live.sample()
        self.assertIn("timed out", live.message)
        self.assertTrue(math.isnan(live.curves[0][2][1]))
        live.sample()
        self.assertEqual(live.message, "")
        self.assertEqual(live.curves[0][-1], (14, 0.125))
        self.assertEqual(live.curves[2][-1], (14, 1))
        self.assertEqual([x for x, _ in live.curves[0]], [0, 3, 10, 14])
        self.assertEqual(snapshot[2], ((0, 4.0),))

    @patch("tbterm.gpu.subprocess.run")
    def test_missing_failed_empty_malformed_or_unsupported_queries(self, run):
        for response in (FileNotFoundError(), OSError("permission"), _output("", 9),
                         _output(""), _output("0, N/A\n1, NaN\n2, -500\ngarbage\n")):
            with self.subTest(response=response):
                run.side_effect = [response]
                live = LiveGpuMemory()
                live.sample()
                self.assertTrue(live.message)
                self.assertFalse(live.curves)

    @patch("tbterm.gpu.HISTORY_LIMIT", 3)
    @patch("tbterm.gpu.time.monotonic", side_effect=[0, 0.5, 1.5, 2.5, 3.5])
    @patch("tbterm.gpu.subprocess.run", return_value=_output("0, 512"))
    def test_repeat_poll_within_one_second_and_bounded_history(self, run, clock):
        live = LiveGpuMemory()
        live.sample()
        live.sample()
        self.assertEqual(live.curves[0], ((0, 0.5),))
        for _ in range(3):
            live.sample()
        self.assertEqual(live.curves[0], ((1, 0.5), (2, 0.5), (3, 0.5)))
