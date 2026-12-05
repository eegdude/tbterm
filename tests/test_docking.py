import json
import unittest

from tbterm.docking import DockLayout


class DockLayoutTest(unittest.TestCase):
    def test_move_three_panes_into_a_tab_stack_and_split_it_back_out(self):
        layout = DockLayout(4)
        self.assertTrue(layout.dock(1, 0, "center"))
        self.assertTrue(layout.dock(2, 1, "center"))
        self.assertEqual(layout.group(0).tabs, [0, 1, 2])
        self.assertEqual(layout.group(0).selected, 2)

        layout.activate(1)
        self.assertTrue(layout.dock(1, 1, "top"))
        groups, _ = layout.frames(120, 45)
        locations = {pane: rect for group, rect in groups for pane in group.tabs}
        self.assertEqual(layout.group(0).tabs, [0, 2])
        self.assertEqual(layout.group(0).selected, 2)
        self.assertLess(locations[1].y, locations[0].y)
        self.assertEqual(locations[1].width, locations[0].width)
        self.assertFalse(layout.dock(1, 1, "bottom"))
        self.assertFalse(layout.dock(0, 2, "center"))

    def test_nested_vertical_stack_and_resize_limits(self):
        layout = DockLayout(4)
        for pane in (1, 2, 3):
            self.assertTrue(layout.dock(pane, pane - 1, "bottom"))
        groups, dividers = layout.frames(64, 34)
        self.assertEqual([group.selected for group, _ in groups], [0, 1, 2, 3])
        self.assertEqual([rect.x for _, rect in groups], [0, 0, 0, 0])
        self.assertEqual([rect.width for _, rect in groups], [64] * 4)
        self.assertEqual(len(dividers), 3)
        self.assertTrue(all(frame.axis == "y" for frame in dividers))
        for frame in dividers:
            frame.move(-100)
        groups, dividers = layout.frames(64, 34)
        self.assertTrue(all(rect.height >= 6 for _, rect in groups))
        self.assertEqual(sum(rect.height for _, rect in groups) + len(dividers), 34)

    def test_count_changes_preserve_docking_and_ratios(self):
        layout = DockLayout(6)
        self.assertEqual(layout.group(5).tabs, [3, 4, 5])
        layout.dock(5, 0, "center")
        layout.dock(1, 2, "right")
        groups, dividers = layout.frames(160, 50)
        dividers[0].move(dividers[0].start + dividers[0].minimum)
        expected = [(group.tabs, group.selected, rect) for group, rect in layout.frames(160, 50)[0]]
        layout.set_count(2)
        self.assertCountEqual([tab for group in layout.groups() for tab in group.tabs], [0, 1])
        layout.set_count(6)
        self.assertEqual(expected, [(group.tabs, group.selected, rect) for group, rect in layout.frames(160, 50)[0]])

    def test_two_panes_adapt_until_a_user_requests_a_specific_split(self):
        layout = DockLayout(2)
        self.assertEqual(layout.frames(40, 30)[1][0].axis, "y")
        self.assertEqual(layout.frames(110, 30)[1][0].axis, "x")
        layout.dock(1, 0, "left")
        self.assertEqual(layout.frames(40, 30), ([], []))
        self.assertEqual(layout.frames(110, 30)[0][0][0].selected, 1)

    def test_round_trip_keeps_tab_order_selection_and_split_ratios(self):
        layout = DockLayout(6)
        layout.dock(2, 0, "center")
        layout.dock(5, 1, "bottom")
        layout.dock(4, 2, "center")
        layout.activate(2)
        for divider in layout.frames(170, 45)[1]:
            divider.move(divider.start + divider.minimum + 2)

        snapshot = json.loads(json.dumps(layout.to_dict()))
        restored = DockLayout.from_dict(snapshot, 6)
        self.assertEqual(restored.to_dict(), snapshot)
        self.assertEqual(restored.group(0).tabs, [0, 2, 4])
        self.assertEqual(restored.group(0).selected, 2)
        for size in [(170, 45), (84, 36)]:
            rects = lambda model: [(g.tabs, g.selected, rect) for g, rect in model.frames(*size)[0]]
            self.assertEqual(rects(layout), rects(restored))

    def test_restored_default_pair_still_grows_into_a_grid(self):
        layout = DockLayout(2)
        layout.frames(100, 40)[1][0].move(60)
        restored = DockLayout.from_dict(layout.to_dict(), 2)
        self.assertEqual(restored.frames(40, 30)[1][0].axis, "y")
        restored.set_count(4)
        layout.set_count(4)
        self.assertEqual(restored.to_dict(), layout.to_dict())
        self.assertEqual(len(restored.frames(100, 40)[0]), 4)

    def test_remove_pane_compacts_survivors_and_prunes_hidden_slots(self):
        layout = DockLayout(7)
        layout.dock(1, 0, "center")
        layout.dock(2, 1, "center")
        layout.dock(6, 1, "left")
        layout.set_count(4)
        layout.activate(1)
        layout.remove_pane(1)
        self.assertEqual(layout.count, 3)
        self.assertEqual(layout.group(0).tabs, [0, 1])
        self.assertEqual(layout.group(0).selected, 1)
        self.assertEqual(layout.group(2).tabs, [2])
        self.assertEqual(len(layout.frames(120, 40)[0]), 2)
        layout.set_count(7)
        self.assertEqual(layout.group(6).tabs, [2, 3, 4, 5, 6])

    def test_can_close_all_graphs_then_reopen_one(self):
        layout = DockLayout(2)
        layout.remove_pane(0)
        self.assertEqual(layout.group(0).tabs, [0])
        layout.remove_pane(0)
        self.assertEqual(layout.frames(1, 1), ([], []))
        restored = DockLayout.from_dict(layout.to_dict(), 0)
        self.assertEqual(restored.groups(), [])
        restored.set_count(1)
        self.assertEqual(restored.group(0).tabs, [0])
        with self.assertRaises(IndexError):
            restored.remove_pane(1)

    def test_restore_rejects_invalid_trees(self):
        leaf = {"tabs": [0], "selected": 0}
        split = {"axis": "x", "ratio": 0.5, "first": leaf, "second": {"tabs": [1], "selected": 1}}
        for count, node in [
            (2, {**split, "second": leaf}), (2, leaf), (1, split), (2, {**split, "ratio": 1}),
            (2, {**split, "ratio": float("nan")}), (2, {**split, "axis": "z"}),
            (2, {**split, "second": None}), (1, {**leaf, "selected": False}),
            (1, {**leaf, "selected": 1}), (1, {"tabs": [False], "selected": 0}),
            (1, {"tabs": [], "selected": 0}), (1, None), (0, leaf),
        ]:
            with self.subTest(count=count, node=node), self.assertRaises(ValueError):
                DockLayout.from_dict({"custom": True, "root": node}, count)
