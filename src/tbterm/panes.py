"""Independently selectable scalar charts for the terminal dashboard."""

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, Select, Static

from .chart import Points, overlay_chart, overlay_legend, scalar_chart


TRACE_COLORS = ("#55d8dc", "#ffae6f", "#be9eff", "#93d583")
BRAILLE = re.compile(r"[\u2801-\u28ff]+")


def label(value: str) -> Text:
    """Keep terminal controls and markup in log names out of the display."""
    plain = "".join(char if char.isprintable() else " " for char in value)
    return Text(plain, no_wrap=True, overflow="ellipsis")


@dataclass(frozen=True)
class _Overlay:
    curves: Mapping[int, Points]
    unit: str
    x_label: str
    message: str


class ScalarPlot(Static):
    RESIZE_DELAY = 0.10
    DEFAULT_CSS = """
    ScalarPlot { height: 1fr; min-height: 0; color: $text-muted; }
    """

    def __init__(self, trace_color: str = TRACE_COLORS[0], *, id: str = "chart") -> None:
        super().__init__(id=id)
        self.trace_color = trace_color
        self.points: Points = ()
        self._rendered_points: Points | None = None
        self.overlay: _Overlay | None = None
        self._rendered_overlay: _Overlay | None = None
        self._rendered_size = (0, 0)
        self._resize_redraw: asyncio.TimerHandle | None = None

    def set_series(self, points: Points) -> None:
        if self.points is not points or self.overlay is not None:
            if self.overlay is not None:
                self.overlay = None
                self.tooltip = None
            self.points = points
            if not points:
                # Closed panes may stay off screen indefinitely.
                self._rendered_points = None
                self._rendered_overlay = None
                self.update("")
            elif self._resize_redraw is None or not self._rendered_points:
                self.redraw()

    def set_overlay(self, curves: Mapping[int, Points], unit: str, x_label: str, message: str) -> None:
        # Snapshot mutable input, also allowing a collector to append to its own buffer.
        overlay = _Overlay({gpu: tuple(points) for gpu, points in curves.items()},
                           unit, x_label, message)
        if self.overlay == overlay:
            return
        self.overlay = overlay
        self.points = ()
        readings = overlay_legend(overlay.curves, unit)
        if message:
            if readings:
                readings.append("\n")
            readings.append(message)
        self.tooltip = readings if readings else None
        if self._resize_redraw is None or self._rendered_overlay is None:
            self.redraw()

    def on_resize(self, event: events.Resize) -> None:
        if self._resize_redraw is not None:
            self._resize_redraw.cancel()
        # Leave the last frame on screen while the terminal changes size.
        self._resize_redraw = asyncio.get_running_loop().call_later(
            self.RESIZE_DELAY, self._finish_resize
        )

    def _finish_resize(self) -> None:
        self._resize_redraw = None
        self.redraw()

    def on_show(self) -> None:
        if self._resize_redraw is None:
            self.redraw()

    def on_unmount(self) -> None:
        if self._resize_redraw is not None:
            self._resize_redraw.cancel()
            self._resize_redraw = None

    def redraw(self) -> None:
        if not self.is_on_screen:
            return
        size = self.content_size
        if (self._rendered_points is self.points and self._rendered_overlay is self.overlay
                and self._rendered_size == size):
            return
        self._rendered_points = self.points
        self._rendered_overlay = self.overlay
        self._rendered_size = size
        width, height = size
        if self.overlay is not None:
            self.update(overlay_chart(self.overlay.curves, width, height, unit=self.overlay.unit,
                                      x_label=self.overlay.x_label, message=self.overlay.message))
            return
        if not (width and height and self.points):
            self.update("")
            return
        # A short pane still needs room for the curve when three share an SSH terminal.
        lines = scalar_chart(self.points, width, max(5, height + 1)).splitlines()
        if lines and lines[0].strip() == "value":
            lines = lines[1:]
            if height == 3:
                # Keep the step labels and drop the horizontal rule.
                lines = [*lines[:-2], lines[-1]]
        chart = "\n".join(lines[:height])
        curve = Text(chart, no_wrap=True, overflow="crop")
        curve.highlight_regex(BRAILLE, style=self.trace_color)
        self.update(curve)


class _DragEvent(Message):
    def __init__(self, index: int, screen_x: int, screen_y: int) -> None:
        super().__init__()
        self.index = index
        self.screen_x = screen_x
        self.screen_y = screen_y


class PaneGrip(Static):
    class Started(_DragEvent):
        pass

    class Moved(_DragEvent):
        pass

    class Dropped(_DragEvent):
        pass

    def __init__(self, index: int, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(
            Text("⠿", style=TRACE_COLORS[index % len(TRACE_COLORS)]),
            id=id or f"grip-{index}", classes=classes,
        )
        self.index = index
        self._dragging = False
        self.tooltip = "Drag to a pane edge to split, or to its center to stack tabs"

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1:
            self._dragging = True
            self.capture_mouse()
            self.post_message(self.Started(self.index, event.screen_x, event.screen_y))
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging:
            self.post_message(self.Moved(self.index, event.screen_x, event.screen_y))
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._dragging and event.button == 1:
            self.cancel_drag()
            self.post_message(self.Dropped(self.index, event.screen_x, event.screen_y))
            event.stop()

    def cancel_drag(self) -> None:
        if self._dragging:
            self._dragging = False
            self.release_mouse()


class PlotPane(Vertical, can_focus=True):
    DEFAULT_CSS = """
    PlotPane {
        height: 1fr; width: 1fr; padding: 0 1;
        border: round $panel-lighten-2;
        border-subtitle-align: left;
        border-subtitle-color: $foreground;
    }
    PlotPane > .pane-header { height: 1; }
    PlotPane .curve-key { width: 2; height: 1; }
    PlotPane Select, PlotPane .overlay-title { width: 1fr; min-width: 1; height: 1; }
    PlotPane .overlay-title { padding: 0; text-align: left; }
    PlotPane .zoom { width: 6; min-width: 6; margin-left: 1; height: 1; padding: 0; }
    PlotPane .close-graph { width: 3; min-width: 3; height: 1; margin-left: 1; padding: 0; }
    """

    class Activated(Message):
        def __init__(self, pane: "PlotPane") -> None:
            super().__init__()
            self.pane = pane

    class ToggleZoom(Message):
        def __init__(self, pane: "PlotPane") -> None:
            super().__init__()
            self.pane = pane

    class ChooseSource(Message):
        def __init__(self, pane: "PlotPane") -> None:
            super().__init__()
            self.pane = pane

    class CloseRequested(Message):
        def __init__(self, pane: "PlotPane") -> None:
            super().__init__()
            self.pane = pane

    class MetricChanged(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    class MetricPicked(Message):
        """A selection from the metric menu, distinct from a log refresh."""

        def __init__(self, index: int, metric: str) -> None:
            super().__init__()
            self.index = index
            self.metric = metric

    def __init__(self, index: int) -> None:
        super().__init__(id=f"pane-{index}")
        self.index = index
        self.trace_color = TRACE_COLORS[index % len(TRACE_COLORS)]
        self.grip = PaneGrip(index, classes="curve-key")
        suffix = f"-{index}" if index else ""
        self.selector = Select(
            [("Waiting for metrics", None)], id=f"metric{suffix}",
            allow_blank=False, disabled=True, compact=True, tooltip="Choose metric",
        )
        self._overlay_title: str | None = None
        self.overlay_title_button = Button(
            "GPU memory", id=f"source-{index}", classes="overlay-title",
            compact=True, tooltip="Choose graph source",
        )
        self.overlay_title_button.display = False
        self.chart = ScalarPlot(self.trace_color, id=f"chart{suffix}")
        self.zoom_button = Button("Zoom", id=f"zoom-{index}", compact=True, classes="zoom")
        self.close_button = Button(
            "×", name="Close graph", id=f"close-{index}", classes="close-graph",
            compact=True, tooltip="Close this graph",
        )
        self._metrics: Mapping[str, Points] = {}
        self._options: tuple[str, ...] = ()
        self._is_active = False
        self._shown_metric: str | None = None
        self.set_zoomed(False)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="pane-header"):
            yield self.grip
            yield self.selector
            yield self.overlay_title_button
            yield self.zoom_button
            yield self.close_button
        yield self.chart

    @property
    def metric(self) -> str | None:
        if self._overlay_title is not None:
            return None
        value = self.selector.value
        return value if isinstance(value, str) else None

    @property
    def display_name(self) -> str | None:
        return self._overlay_title if self._overlay_title is not None else self.metric

    def sync(
        self, metrics: Mapping[str, Points], preferred: str | None = None, *, keep_missing: bool = False,
    ) -> None:
        if self._overlay_title is not None:
            self._overlay_title = None
            self.overlay_title_button.display = False
            self.selector.display = True
        self._metrics = metrics
        names = tuple(sorted(metrics))
        target = preferred if preferred is not None else self.metric
        if keep_missing and target is not None and target not in metrics:
            names += (target,)
        elif target not in metrics:
            target = self.metric
        if target not in names:
            target = names[0] if names else None
        with self.selector.prevent(Select.Changed):
            if names != self._options:
                options = [(label(name), name) for name in names]
                self.selector.set_options(options or [("Waiting for metrics", None)])
                self._options = names
            if self.metric != target:
                self.selector.value = target
            self.selector.disabled = not metrics
        self._show_series()

    def sync_overlay(self, title: str, curves: Mapping[int, Points], *, unit: str, x_label: str,
                     message: str = "") -> None:
        if self._overlay_title != title:
            self._overlay_title = title
            self.overlay_title_button.label = label(title)
            self.selector.display = False
            self.overlay_title_button.display = True
        self._metrics = {}
        self._notify_name_changed()
        message = label(message).plain
        devices = len(curves)
        summary = message or (f"{devices} GPU{'s' if devices != 1 else ''} · {unit}".rstrip(" ·"))
        if self.border_subtitle != summary:
            self.border_subtitle = label(summary)
        self.chart.set_overlay(curves, unit, x_label, message)

    def copy_assignment_from(self, pane: "PlotPane") -> None:
        overlay = pane.chart.overlay
        if pane._overlay_title is not None and overlay is not None:
            self.sync_overlay(pane._overlay_title, overlay.curves, unit=overlay.unit,
                              x_label=overlay.x_label, message=overlay.message)
        else:
            self.sync(pane._metrics, pane.metric, keep_missing=True)

    def pick_metric(self) -> None:
        if self._overlay_title is not None:
            self.post_message(self.ChooseSource(self))
        elif not self.selector.disabled:
            self.selector.focus()
            self.selector.expanded = True

    def set_active(self, active: bool) -> None:
        if self._is_active != active:
            self._is_active = active
            if active:
                self.styles.border = ("heavy", self.trace_color)
            else:
                self.styles.border = None

    def set_zoomed(self, zoomed: bool) -> None:
        self.zoom_button.label = "Back" if zoomed else "Zoom"
        self.zoom_button.tooltip = "Restore pane layout" if zoomed else "Expand this pane"

    def _notify_name_changed(self) -> None:
        name = self.display_name
        if name != self._shown_metric:
            self._shown_metric = name
            self.post_message(self.MetricChanged(self.index))

    def _show_series(self) -> None:
        self._notify_name_changed()
        metric = self.metric
        points = self._metrics.get(metric, ())
        if points:
            step, value = points[-1]
            summary = f"Latest {value:.7g} · Step {step:,}"
        else:
            summary = "Waiting for scalar data"
        if self.border_subtitle != summary:
            self.border_subtitle = summary
        self.chart.set_series(points)

    def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        if self._overlay_title is None and event.value == self.selector.value:
            self._show_series()
            if isinstance(event.value, str):
                self.post_message(self.MetricPicked(self.index, event.value))

    def on_focus(self) -> None:
        self.post_message(self.Activated(self))

    def on_descendant_focus(self) -> None:
        self.post_message(self.Activated(self))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1:
            self.post_message(self.Activated(self))

    def on_click(self, event: events.Click) -> None:
        if event.widget is self.chart and event.button == 1 and event.chain == 2:
            self.post_message(self.ToggleZoom(self))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button is self.close_button:
            self.post_message(self.CloseRequested(self))
        elif event.button is self.zoom_button:
            self.post_message(self.ToggleZoom(self))
        elif event.button is self.overlay_title_button:
            self.post_message(self.ChooseSource(self))
