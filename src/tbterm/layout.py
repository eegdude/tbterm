"""Mouse and keyboard interaction for a docked terminal dashboard."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Container
from textual.geometry import Region
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static

from .docking import DividerFrame, DockLayout, Group, Rect
from .panes import PaneGrip, PlotPane, label


def _region(rect: Rect) -> Region:
    return Region(rect.x, rect.y, rect.width, rect.height)


class Divider(Static):
    def __init__(self, axis: str, index: int) -> None:
        suffix = f"-{index}" if index else ""
        super().__init__("↔" if axis == "x" else "↕", id=f"split-{axis}{suffix}")
        self.axis = axis
        self.frame: DividerFrame | None = None
        self.tooltip = "Drag to adjust pane widths" if axis == "x" else "Drag to adjust pane heights"

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1 and isinstance(self.parent, Dashboard):
            self.parent.begin_resize(self, event)
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if isinstance(self.parent, Dashboard) and self.parent.resizing is self:
            self.parent.preview_resize(event)
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if event.button == 1 and isinstance(self.parent, Dashboard) and self.parent.resizing is self:
            self.parent.finish_resize(event)
            event.stop()


class Dashboard(Container):
    class LayoutChanged(Message):
        """A committed change to the user's split or tab arrangement."""

    class PaneSelected(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    DEFAULT_CSS = """
    Dashboard {
        width: 1fr; height: 1fr; overflow: hidden;
        layers: panels tabs gutters guides;
    }
    Dashboard > * { position: absolute; }
    Dashboard > PlotPane { layer: panels; }
    Dashboard > Divider { layer: gutters; content-align: center middle; color: $text-muted; }
    Dashboard > Divider:hover { color: $text; background: $primary; }
    Dashboard > .stack-tab {
        layer: tabs; height: 1; padding: 0 1; background: $panel;
        color: $text-muted;
    }
    Dashboard > .stack-tab:hover { background: $boost; color: $text; }
    Dashboard > .stack-tab.current { background: $primary; color: $text; text-style: bold; }
    #dock-guide { layer: guides; content-align: center middle; color: $text; }
    #dock-guide.drop { border: heavy $accent; background: $panel; text-style: bold; }
    #dock-guide.resize { background: $accent; }
    #empty-dashboard { layer: panels; content-align: center middle; color: $text-muted; }
    """

    def __init__(self) -> None:
        super().__init__(id="dashboard")
        self.model = DockLayout(1)
        self.panes = [PlotPane(i) for i in range(4)]
        self.tab_widgets = [self._new_tab(i) for i in range(4)]
        self.dividers = {axis: [Divider(axis, i) for i in range(3)] for axis in ("x", "y")}
        self.guide = Static(id="dock-guide")
        self.empty_message = Static("Choose Add graph or press + to create a chart.", id="empty-dashboard")
        self.count = 1
        self.active = 0
        self.zoomed = False
        self.resizing: Divider | None = None
        self._drag_source: int | None = None
        self._drag_start = (0, 0)
        self._preview_target: tuple[int, str] | None = None
        self._groups: list[tuple[Group, Region]] = []
        self._placements: dict[Widget, Region | None] = {}

    @staticmethod
    def _new_tab(index: int) -> PaneGrip:
        tab = PaneGrip(index, id=f"tab-{index}", classes="stack-tab")
        tab.tooltip = "Click to switch tabs or drag to move this plot"
        return tab

    def compose(self) -> ComposeResult:
        yield from self.panes
        yield from self.tab_widgets
        for handles in self.dividers.values():
            yield from handles
        yield self.guide
        yield self.empty_message

    async def ensure_pane_count(self, count: int) -> None:
        additions: list[Widget] = []
        for index in range(len(self.panes), count):
            pane, tab = PlotPane(index), self._new_tab(index)
            self.panes.append(pane)
            self.tab_widgets.append(tab)
            additions.extend((pane, tab))
            for axis, handles in self.dividers.items():
                handle = Divider(axis, len(handles))
                handles.append(handle)
                additions.append(handle)
        if additions:
            for widget in additions:
                widget.display = False
            await self.mount(*additions)

    def configure(self, count: int, active: int, zoomed: bool) -> None:
        count = max(0, min(len(self.panes), count))
        if count != self.count or zoomed != self.zoomed:
            self.cancel_gesture()
        if count != self.count:
            self.model.set_count(count)
        self.count, self.active, self.zoomed = count, max(0, min(count - 1, active)), zoomed
        if self.count:
            self.model.activate(self.active)
        self._arrange_panes()
        for pane in self.panes[:count]:
            pane.set_active(pane.index == self.active)
            pane.set_zoomed(zoomed and pane.index == self.active)
            pane.zoom_button.display = count > 1

    def on_mount(self) -> None:
        self._place(self.guide, None)
        self.configure(self.count, self.active, self.zoomed)

    def on_resize(self, event: events.Resize) -> None:
        self.cancel_gesture()
        self._arrange_panes()

    def tab_ids(self, pane_index: int) -> tuple[int, ...]:
        if not self.count:
            return ()
        return tuple(self.model.group(pane_index).tabs)

    def remove_pane(self, index: int) -> int:
        """Remove a graph and keep surviving assignments aligned with dense model IDs."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        self.cancel_gesture()
        active = self.active
        if active == index:
            tabs = self.tab_ids(index)
            slot = tabs.index(index)
            if slot + 1 < len(tabs):
                active = tabs[slot + 1]
            elif slot > 0:
                active = tabs[slot - 1]
        self.model.remove_pane(index)
        for i in range(index, self.count - 1):
            self.panes[i].copy_assignment_from(self.panes[i + 1])
        self.panes[self.count - 1].sync({})
        self.configure(self.count - 1, active - int(active > index), self.zoomed and self.count > 2)
        self.post_message(self.LayoutChanged())
        return self.active

    def dock(self, source: int, target: int, zone: str) -> bool:
        if not (0 <= source < self.count and 0 <= target < self.count):
            return False
        if not self.model.dock(source, target, zone):
            return False
        self.configure(self.count, source, False)
        self.post_message(self.LayoutChanged())
        return True

    def _place(self, widget: Widget, region: Region | None) -> None:
        # Repeated focus changes and pointer events leave unrelated widgets alone.
        if widget in self._placements and self._placements[widget] == region:
            return
        self._placements[widget] = region
        widget.display = region is not None
        if region is not None:
            widget.styles.offset = (region.x, region.y)
            widget.styles.width = region.width
            widget.styles.height = region.height

    def _arrange_panes(self) -> None:
        width, height = self.content_size
        if not width or not height:
            return
        full = Region(0, 0, width, height)
        self._place(self.empty_message, None if self.count else full)
        groups, dividers = ([], []) if self.zoomed or not self.count else self.model.frames(width, height)
        self._groups = [(group, _region(rect)) for group, rect in groups]
        if not self._groups and self.count:
            self._groups = [(self.model.group(self.active), full)]

        positions: dict[Widget, Region] = {}
        for group, rect in self._groups:
            pane = self.panes[group.selected]
            if len(group.tabs) > 1:
                # Large stacks get a window around the selected tab. Scrolling
                # the strip reveals its neighbors without reducing tabs to one cell.
                visible_count = max(1, min(len(group.tabs), rect.width // 8))
                selected_slot = group.tabs.index(group.selected)
                start = max(0, min(len(group.tabs) - visible_count, selected_slot - visible_count // 2))
                for slot, index in enumerate(group.tabs[start:start + visible_count]):
                    tab = self.tab_widgets[index]
                    left = rect.width * slot // visible_count
                    right = rect.width * (slot + 1) // visible_count
                    positions[tab] = Region(rect.x + left, rect.y, right - left, 1)
                    tab.set_class(index == group.selected, "current")
                    self._label_tab(index, right - left)
                rect = Region(rect.x, rect.y + 1, rect.width, max(0, rect.height - 1))
            positions[pane] = rect

        for axis, handles in self.dividers.items():
            frames = iter(frame for frame in dividers if frame.axis == axis)
            for handle in handles:
                handle.frame = next(frames, None)
                if handle.frame is not None:
                    positions[handle] = _region(handle.frame.rect)
                self._place(handle, positions.get(handle))
        for pane, tab in zip(self.panes, self.tab_widgets):
            self._place(pane, positions.get(pane))
            self._place(tab, positions.get(tab))

    def _label_tab(self, index: int, width: int) -> None:
        tab = self.tab_widgets[index]
        metric = self.panes[index].display_name
        title = label(f"{index + 1} {metric}" if metric else f"Pane {index + 1}")
        tab.tooltip = label(f"{title.plain} · Scroll to switch tabs or drag to move")
        # Truncate before Textual gets a chance to wrap a long tag at its
        # first space, which would leave only the pane number on the one-row tab.
        title.truncate(max(1, width - 2), overflow="ellipsis")
        if tab.content != title:
            tab.update(title)

    def on_plot_pane_metric_changed(self, event: PlotPane.MetricChanged) -> None:
        region = self._placements.get(self.tab_widgets[event.index])
        if region is not None:
            self._label_tab(event.index, region.width)

    def _scroll_tabs(self, event: events.MouseEvent, delta: int) -> None:
        tab = event.widget
        if isinstance(tab, PaneGrip) and tab.has_class("stack-tab"):
            group = self.model.group(tab.index)
            index = (group.tabs.index(group.selected) + delta) % len(group.tabs)
            self.post_message(self.PaneSelected(group.tabs[index]))
            event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._scroll_tabs(event, -1)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._scroll_tabs(event, 1)

    def _local(self, x: int, y: int) -> tuple[int, int]:
        return x - self.content_region.x, y - self.content_region.y

    def begin_resize(self, divider: Divider, event: events.MouseDown) -> None:
        self.cancel_gesture()
        if divider.frame is not None:
            self.resizing = divider
            divider.capture_mouse()
            self.guide.set_classes("resize")
            self.guide.update("")
            self.preview_resize(event)

    def _resize_position(self, event: events.MouseEvent, frame: DividerFrame) -> int:
        x, y = self._local(event.screen_x, event.screen_y)
        return frame.clamp(x if frame.axis == "x" else y)

    def preview_resize(self, event: events.MouseEvent) -> None:
        frame = self.resizing.frame if self.resizing else None
        if frame is None:
            return
        position = self._resize_position(event, frame)
        rect = frame.rect
        guide = (Region(position, rect.y, 1, rect.height) if frame.axis == "x"
                 else Region(rect.x, position, rect.width, 1))
        self._place(self.guide, guide)

    def finish_resize(self, event: events.MouseUp) -> None:
        frame = self.resizing.frame if self.resizing else None
        self.cancel_gesture()
        if frame is not None:
            self._commit_resize(frame, self._resize_position(event, frame))

    def _commit_resize(self, frame: DividerFrame, position: int) -> None:
        old_position = frame.rect.x if frame.axis == "x" else frame.rect.y
        if frame.clamp(position) == old_position:
            return
        frame.move(position)
        self._arrange_panes()
        self.post_message(self.LayoutChanged())

    def nudge(self, axis: str, delta: int) -> None:
        pane_rect = self._placements.get(self.panes[self.active])
        if pane_rect is None:
            return
        frames = [handle.frame for handle in self.dividers[axis] if handle.frame is not None]
        if axis == "x":
            candidates = [f for f in frames if f.rect.y <= pane_rect.y < f.rect.y + f.rect.height]
            coordinate = pane_rect.x + pane_rect.width // 2
        else:
            candidates = [f for f in frames if f.rect.x <= pane_rect.x < f.rect.x + f.rect.width]
            coordinate = pane_rect.y + pane_rect.height // 2
        if candidates:
            def position(frame: DividerFrame) -> int:
                return frame.rect.x if axis == "x" else frame.rect.y

            frame = min(candidates, key=lambda f: abs(coordinate - position(f)))
            self._commit_resize(frame, position(frame) + delta * max(1, round(frame.extent * 0.05)))

    def cancel_gesture(self) -> bool:
        if self.resizing is None and self._drag_source is None:
            return False
        if self.resizing is not None:
            self.resizing.release_mouse()
            self.resizing = None
        if self._drag_source is not None and isinstance(self.app.mouse_captured, PaneGrip):
            self.app.mouse_captured.cancel_drag()
        self._drag_source = None
        self._preview_target = None
        self._place(self.guide, None)
        return True

    def on_pane_grip_started(self, event: PaneGrip.Started) -> None:
        self._drag_source = event.index
        self._drag_start = self._local(event.screen_x, event.screen_y)
        self._preview_target = None

    def _drop_at(self, x: int, y: int) -> tuple[int, str, Region] | None:
        for group, rect in self._groups:
            if not rect.contains(x, y):
                continue
            # Use relative distances so the top/bottom zones are as easy to hit
            # in a wide terminal as the left/right ones.
            rx = (x - rect.x + 0.5) / rect.width
            ry = (y - rect.y + 0.5) / rect.height
            distance, zone = min((rx, "left"), (1 - rx, "right"), (ry, "top"), (1 - ry, "bottom"))
            if distance > 0.25:
                zone = "center"
            target = group.selected
            if len(group.tabs) > 1 and y == rect.y:
                # A tab strip, like the chart center, accepts other panes as tabs.
                zone = "center"
                for index in group.tabs:
                    tab_rect = self._placements.get(self.tab_widgets[index])
                    if tab_rect is not None and tab_rect.contains(x, y):
                        target = index
                        break
            if self._drag_source in group.tabs:
                if zone == "center" or len(group.tabs) == 1:
                    return None
                target = next(i for i in group.tabs if i != self._drag_source)
            w, h = max(1, rect.width // 2), max(1, rect.height // 2)
            previews = {
                "left": Region(rect.x, rect.y, w, rect.height),
                "right": Region(rect.right - w, rect.y, w, rect.height),
                "top": Region(rect.x, rect.y, rect.width, h),
                "bottom": Region(rect.x, rect.bottom - h, rect.width, h),
                "center": Region(rect.x + rect.width // 4, rect.y + rect.height // 4, w, h),
            }
            return target, zone, previews[zone]
        return None

    def on_pane_grip_moved(self, event: PaneGrip.Moved) -> None:
        if self._drag_source != event.index:
            return
        point = self._local(event.screen_x, event.screen_y)
        result = self._drop_at(*point) if point != self._drag_start else None
        target = result[:2] if result else None
        if target != self._preview_target:
            self._preview_target = target
            if result:
                _, zone, rect = result
                self.guide.set_classes("drop")
                self.guide.update("Stack as tabs" if zone == "center" else f"Split {zone}")
                self._place(self.guide, rect)
            else:
                self._place(self.guide, None)

    def on_pane_grip_dropped(self, event: PaneGrip.Dropped) -> None:
        if self._drag_source != event.index:
            return
        point = self._local(event.screen_x, event.screen_y)
        clicked = point == self._drag_start
        target = self._drop_at(*point) if not clicked else None
        self.cancel_gesture()
        if clicked or (target and self.dock(event.index, target[0], target[1])):
            self.post_message(self.PaneSelected(event.index))
