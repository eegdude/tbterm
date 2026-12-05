"""Live scalar dashboards for SSH terminals."""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, OptionList, Select, Static
from textual.widgets.option_list import Option

from .docking import DockLayout
from .gpu import GpuGroup, LiveGpuMemory, logged_groups
from .layout import Dashboard
from .logs import LogStore
from .panes import PlotPane, ScalarPlot, label
from .session import Session, SessionStore


class Controls(ModalScreen[None]):
    BINDINGS = [
        ("escape", "dismiss", "Close"),
        ("question_mark", "dismiss", "Close"),
        ("enter", "dismiss", "Close"),
    ]
    DEFAULT_CSS = """
    Controls { align: center middle; }
    Controls > Vertical {
        width: 52; max-width: 100%; height: auto; max-height: 100%;
        border: round $accent; background: $surface; padding: 0 1;
        overflow-y: auto;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical() as box:
            box.border_title = "Controls"
            box.border_subtitle = "Esc to close"
            yield Static(
                "1               Choose a run for all panes\n"
                "2               Choose the active metric or GPU source\n"
                "G               Add a GPU memory graph\n"
                "P               Select the next pane\n"
                "M               Move or stack the active pane\n"
                "[ / ]           Previous / next tab in a stack\n"
                "+ / -           Add a graph / close the active graph\n"
                "Z               Maximize or restore a pane\n"
                "Shift + arrows  Move a divider\n"
                "R               Refresh now\n"
                "Q               Quit\n\n"
                "Drag a pane’s grip to another plot. Drop near an edge to split, "
                "or in the middle to stack tabs. Drag a divider and release to resize."
            )


class MovePane(ModalScreen[tuple[int, str] | None]):
    """Choose a destination pane, then the position relative to it."""

    BINDINGS = [("escape", "dismiss", "Cancel")]
    DEFAULT_CSS = """
    MovePane { align: center middle; }
    MovePane > OptionList {
        width: 52; max-width: 100%; height: auto; max-height: 85%;
        border: round $accent; background: $surface;
    }
    """
    PLACEMENTS = [
        ("Stack as tabs", "center"), ("Place above", "top"), ("Place below", "bottom"),
        ("Place on the left", "left"), ("Place on the right", "right"),
    ]

    def __init__(self, source: int, names: list[str]) -> None:
        super().__init__()
        self.source = source
        self.names = names
        self.target: int | None = None

    def compose(self) -> ComposeResult:
        menu = OptionList(*(
            Option(label(f"{index + 1}  {name}"), id=str(index))
            for index, name in enumerate(self.names) if index != self.source
        ))
        menu.border_title = f"Move pane {self.source + 1} · Choose destination"
        menu.border_subtitle = "Esc to cancel"
        yield menu

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_id is None:
            return
        if self.target is None:
            self.target = int(event.option_id)
            menu = event.option_list
            menu.border_title = f"Place pane {self.source + 1} relative to pane {self.target + 1}"
            menu.clear_options().add_options([Option(name, id=zone) for name, zone in self.PLACEMENTS])
            menu.highlighted = 0
        else:
            self.dismiss((self.target, event.option_id))


class GpuSources(ModalScreen[str | None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]
    DEFAULT_CSS = """
    GpuSources { align: center middle; }
    GpuSources > OptionList {
        width: 68; max-width: 100%; height: auto; max-height: 85%;
        border: round $accent; background: $surface;
    }
    """

    def __init__(self, groups: Mapping[str, GpuGroup], current: str | None) -> None:
        super().__init__()
        self.choices = {
            "logged:" + key: f"Logs · {group.title}" + (f" ({group.unit})" if group.unit else "")
            for key, group in sorted(groups.items())
        }
        self.choices["live"] = "Live · NVIDIA GPU memory on this host (GiB)"
        self.current = current

    def compose(self) -> ComposeResult:
        menu = OptionList(*(Option(label(name), id=source) for source, name in self.choices.items()))
        menu.border_title = "GPU memory · Choose source"
        menu.border_subtitle = "Esc to cancel"
        yield menu

    def on_mount(self) -> None:
        if self.current in self.choices:
            self.query_one(OptionList).highlighted = list(self.choices).index(self.current)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option_id)


class RunViewer(App[None]):
    TITLE = "tbterm"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        ("1", "pick_run", "Run"),
        ("2", "pick_metric", "Metric"),
        ("g", "gpu_memory", "+ GPU"),
        ("p", "next_pane", "Pane"),
        ("m", "move_pane", "Move"),
        ("z", "zoom", "Zoom"),
        Binding("question_mark", "controls", "Keys", key_display="?"),
        ("q", "quit", "Quit"),
        Binding("r", "refresh_logs", "Refresh", show=False),
        Binding("plus,equals_sign", "add_pane", "Add pane", show=False),
        Binding("minus", "close_graph", "Close active graph", show=False),
        Binding("left_square_bracket", "tab(-1)", "Previous tab", show=False),
        Binding("right_square_bracket", "tab(1)", "Next tab", show=False),
        Binding("escape", "cancel_gesture", "Cancel drag", show=False),
        Binding("shift+left", "nudge('x',-1)", "Divider left", show=False),
        Binding("shift+right", "nudge('x',1)", "Divider right", show=False),
        Binding("shift+up", "nudge('y',-1)", "Divider up", show=False),
        Binding("shift+down", "nudge('y',1)", "Divider down", show=False),
    ]
    CSS = """
    Screen { layout: vertical; }
    #header, #run-bar { height: 1; padding: 0 1; }
    #header { background: $panel; }
    #brand { width: auto; color: #ffae57; text-style: bold; margin-right: 2; }
    #directory { width: 1fr; color: $text-muted; }
    #status { width: auto; max-width: 65%; margin-left: 1; }
    #run-label { width: auto; margin-right: 1; }
    #run { width: 1fr; }
    #position { width: auto; margin-left: 1; color: $text-muted; }
    #add-graph { width: auto; min-width: 13; height: 1; padding: 0; margin-left: 1; }
    """

    def __init__(self, logdir: Path, refresh_seconds: float, *, state_dir: Path | None = None) -> None:
        super().__init__()
        self.logdir = logdir
        self.refresh_seconds = refresh_seconds
        self.store = LogStore(logdir)
        self.sessions = SessionStore(logdir, state_dir)
        self._last_saved: Session | None = None
        self._ready_to_save = False
        self._save_warning: str | None = None
        self._run_name: str | None = None
        self.series: Mapping[str, Mapping[str, Sequence[tuple[int, float]]]] = {}
        self._run_names: tuple[str, ...] = ()
        self._scanning = False
        self._gpu_panes: dict[int, str] = {}
        self._live_monitor: LiveGpuMemory | None = None
        self._sampling_gpu: LiveGpuMemory | None = None
        self._live_curves: dict[int, Sequence[tuple[int, float]]] = {}
        self._live_message = "Waiting for NVIDIA GPU readings"
        self._pane_count = 1
        self._requested_count: int | None = None
        self._active = 0
        self._zoomed = False
        self.run_selector = Select(
            [("Waiting for logs", None)], allow_blank=False, disabled=True,
            compact=True, id="run",
        )
        self.status_line = Static("Reading…", id="status")
        self.position_label = Static(id="position")

    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):
            yield Static("tbterm", id="brand")
            yield Static(label(str(self.logdir)), id="directory")
            yield self.status_line
        with Horizontal(id="run-bar"):
            yield Static("Run", id="run-label")
            yield self.run_selector
            yield self.position_label
            yield Button("+ Add graph", id="add-graph", compact=True, tooltip="Add a graph (+)")
        yield Dashboard()
        yield Footer()

    async def on_mount(self) -> None:
        self.dashboard = self.query_one(Dashboard)
        self.panes = self.dashboard.panes
        self.query_one(Footer).compact = True
        try:
            saved = self.sessions.load()
            if saved is not None:
                count = len(saved.metrics)
                model = DockLayout.from_dict(saved.layout, count)
                await self.dashboard.ensure_pane_count(count)
                self.dashboard.model = model
                self._pane_count = count
                self._requested_count = None if saved.automatic else count
                self._active, self._zoomed = saved.active, saved.zoomed and count > 1
                self._run_name = saved.run
                self._gpu_panes = saved.overlays.copy()
                self._set_runs()
                for index, metric in enumerate(saved.metrics):
                    if index in self._gpu_panes:
                        self._sync_gpu_pane(index, {})
                    else:
                        self.panes[index].sync({}, metric, keep_missing=True)
                self._last_saved = saved
        except (OSError, ValueError) as exc:
            self.notify(f"Could not restore the dashboard: {exc}", severity="warning")
        self._layout_panes()
        self._ready_to_save = True
        self.action_refresh_logs()
        self.set_interval(self.refresh_seconds, self.action_refresh_logs)

    def _layout_panes(self) -> None:
        self.dashboard.configure(self._pane_count, self._active, self._zoomed)
        self.position_label.update(f"Pane {self._active + 1}/{self._pane_count}" if self._pane_count else "")

    def _save_view(self) -> None:
        if not self._ready_to_save:
            return
        current = Session(
            run=self._run_name,
            metrics=[pane.metric for pane in self.panes[:self._pane_count]],
            active=self._active, zoomed=self._zoomed, layout=self.dashboard.model.to_dict(),
            automatic=self._requested_count is None,
            overlays=self._gpu_panes.copy(),
        )
        if current == self._last_saved:
            return
        try:
            self.sessions.save(current)
        except (OSError, ValueError) as exc:
            warning = f"Could not save dashboard: {exc}"
            if warning != self._save_warning:
                self._save_warning = warning
                self.notify(warning, severity="warning")
        else:
            self._last_saved = current
            self._save_warning = None

    def on_unmount(self) -> None:
        self._save_view()

    def on_dashboard_layout_changed(self, event: Dashboard.LayoutChanged) -> None:
        self._save_view()

    def on_plot_pane_metric_picked(self, event: PlotPane.MetricPicked) -> None:
        self._save_view()

    def action_pick_run(self) -> None:
        selector = self.run_selector
        if not selector.disabled:
            selector.focus()
            selector.expanded = True

    def action_pick_metric(self) -> None:
        if self._pane_count:
            self.panes[self._active].pick_metric()

    def action_gpu_memory(self) -> None:
        self._choose_gpu_source(None)

    def on_plot_pane_choose_source(self, event: PlotPane.ChooseSource) -> None:
        if event.pane.index in self._gpu_panes:
            self._choose_gpu_source(event.pane.index)

    def _choose_gpu_source(self, index: int | None) -> None:
        groups = logged_groups(self.series, self._run_name)

        async def choose(source: str | None) -> None:
            if source is None:
                return
            if index is None:
                await self._add_graph(source)
            elif index in self._gpu_panes:
                self._gpu_panes[index] = source
                self._sync_panes()
                self._save_view()
            self._schedule_gpu_sample()

        current = self._gpu_panes.get(index) if index is not None else None
        self.push_screen(GpuSources(groups, current), choose)

    def action_next_pane(self) -> None:
        if self._pane_count:
            self._select_pane((self._active + 1) % self._pane_count)

    def _select_pane(self, index: int) -> None:
        self._active = index
        self._layout_panes()
        self.panes[self._active].focus()
        self._save_view()

    def action_tab(self, delta: int) -> None:
        if not self._pane_count:
            return
        tabs = self.dashboard.tab_ids(self._active)
        if len(tabs) > 1:
            self._select_pane(tabs[(tabs.index(self._active) + delta) % len(tabs)])

    def on_dashboard_pane_selected(self, event: Dashboard.PaneSelected) -> None:
        if 0 <= event.index < self._pane_count:
            self._zoomed = self.dashboard.zoomed
            self._select_pane(event.index)

    def action_move_pane(self) -> None:
        if self._pane_count < 2:
            return
        source = self._active
        names = [pane.display_name or "Waiting for metrics" for pane in self.panes[:self._pane_count]]

        def place(result: tuple[int, str] | None) -> None:
            if result is None:
                return
            target, zone = result
            if max(source, target) < self._pane_count and self.dashboard.dock(source, target, zone):
                self._zoomed = False
                self._select_pane(source)

        self.push_screen(MovePane(source, names), place)

    async def action_add_pane(self) -> None:
        await self._add_graph(None)

    async def _add_graph(self, gpu_source: str | None) -> None:
        new_index = self._pane_count
        target = self._active
        await self.dashboard.ensure_pane_count(new_index + 1)
        if gpu_source is not None:
            self._gpu_panes[new_index] = gpu_source
        self._requested_count = new_index + 1
        self._zoomed = False
        self._sync_panes()
        if new_index:
            self.dashboard.dock(new_index, target, "center")
        self._select_pane(new_index)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "add-graph":
            await self.action_add_pane()

    def on_plot_pane_close_requested(self, event: PlotPane.CloseRequested) -> None:
        self._close_pane(event.pane.index)

    def action_close_graph(self) -> None:
        self._close_pane(self._active)

    def _close_pane(self, index: int) -> None:
        if not 0 <= index < self._pane_count:
            return
        self._active = self.dashboard.remove_pane(index)
        self._gpu_panes = {
            slot - int(slot > index): source
            for slot, source in self._gpu_panes.items() if slot != index
        }
        self._release_unused_gpu_monitor()
        self._pane_count = self.dashboard.count
        self._requested_count = self._pane_count
        self._zoomed = self._zoomed and self._pane_count > 1
        self._layout_panes()
        if self._pane_count:
            self.panes[self._active].focus()
        else:
            self.query_one("#add-graph", Button).focus()
        self._save_view()

    def action_cancel_gesture(self) -> None:
        self.dashboard.cancel_gesture()

    def action_zoom(self) -> None:
        if self._pane_count > 1:
            self._zoomed = not self._zoomed
            self._layout_panes()
            self.panes[self._active].focus()
            self._save_view()

    def action_nudge(self, axis: str, delta: int) -> None:
        if self._pane_count:
            self.dashboard.nudge(axis, delta)

    def action_controls(self) -> None:
        self.push_screen(Controls())

    def on_plot_pane_activated(self, event: PlotPane.Activated) -> None:
        if event.pane.index < self._pane_count and self._active != event.pane.index:
            self._active = event.pane.index
            self._layout_panes()
            self._save_view()

    def on_plot_pane_toggle_zoom(self, event: PlotPane.ToggleZoom) -> None:
        if event.pane.index < self._pane_count:
            self._active = event.pane.index
            self.action_zoom()

    def action_refresh_logs(self) -> None:
        if not self._scanning and self.run_selector.is_attached:
            self._scanning = True
            self._read_logs()
        if self.run_selector.is_attached:
            self._schedule_gpu_sample()

    def _release_unused_gpu_monitor(self) -> None:
        if self._live_monitor is not None and "live" not in self._gpu_panes.values():
            self._live_monitor = None
            self._live_curves = {}
            self._live_message = "Waiting for NVIDIA GPU readings"

    def _schedule_gpu_sample(self) -> None:
        if "live" not in self._gpu_panes.values():
            self._release_unused_gpu_monitor()
            return
        if self._live_monitor is None:
            self._live_monitor = LiveGpuMemory()
        if self._sampling_gpu is not self._live_monitor:
            self._sampling_gpu = self._live_monitor
            self._read_gpu(self._live_monitor)

    @work
    async def _read_gpu(self, monitor: LiveGpuMemory) -> None:
        try:
            await asyncio.to_thread(monitor.sample)
            if self._live_monitor is not monitor or not self.run_selector.is_attached:
                return
            self._live_curves, self._live_message = monitor.curves, monitor.message
            for index, source in self._gpu_panes.items():
                if source == "live":
                    self._sync_gpu_pane(index, {})
        finally:
            if self._sampling_gpu is monitor:
                self._sampling_gpu = None

    def _sync_gpu_pane(self, index: int, groups: Mapping[str, GpuGroup]) -> None:
        pane = self.panes[index]
        source = self._gpu_panes[index]
        if source == "live":
            pane.sync_overlay("GPU memory · live", self._live_curves, unit="GiB",
                              x_label="elapsed s", message=self._live_message)
        else:
            key = source.removeprefix("logged:")
            group = groups.get(key)
            if group is None:
                pane.sync_overlay(key.partition("/")[2] or key, {}, unit="", x_label="step",
                                  message="Waiting for GPU memory events for this source")
            else:
                pane.sync_overlay(group.title, group.curves, unit=group.unit, x_label="step")

    @work
    async def _read_logs(self) -> None:
        status = self.status_line
        try:
            await asyncio.to_thread(self.store.refresh)
            if not self.run_selector.is_attached or not self.dashboard.is_attached:
                return
            self.series = self.store.runs
            self._set_runs()
            self._sync_panes()
            self._save_view()
            if self.store.warnings:
                status.update(label(self.store.warnings[0]))
                status.tooltip = label("\n".join(self.store.warnings))
            else:
                status.update(f"Live · {self.refresh_seconds:g}s")
                status.tooltip = None
        except OSError as error:
            status.update(label(str(error)))
        finally:
            self._scanning = False

    def _set_runs(self) -> None:
        names = set(self.series)
        if self._run_name is not None:
            names.add(self._run_name)
        ordered = tuple(sorted(names))
        if ordered == self._run_names:
            return
        self._run_names = ordered
        if self._run_name is None and ordered:
            self._run_name = ordered[0]
        with self.run_selector.prevent(Select.Changed):
            options = [(label(name), name) for name in ordered]
            self.run_selector.set_options(options or [("Waiting for logs", None)])
            self.run_selector.value = self._run_name
        self.run_selector.disabled = not ordered

    def on_select_changed(self, event: Select.Changed) -> None:
        if (event.select is self.run_selector and event.value == self.run_selector.value
                and isinstance(event.value, str) and event.value != self._run_name):
            self._run_name = event.value
            self._sync_panes(switching_run=True)
            self._save_view()

    def _sync_panes(self, *, switching_run: bool = False) -> None:
        metrics = self.series.get(self._run_name, {})
        count = self._requested_count
        if count is None:
            count = max(1 if switching_run else self._pane_count, min(4, len(metrics)))
        previous = [
            pane.metric if i < self._pane_count and (not switching_run or pane.metric in metrics) else None
            for i, pane in enumerate(self.panes[:count])
        ]
        unused = iter(sorted(set(metrics).difference(previous)))
        groups = (logged_groups(self.series, self._run_name)
                  if any(source != "live" for source in self._gpu_panes.values()) else {})
        for index, selected in enumerate(previous):
            if index in self._gpu_panes:
                self._sync_gpu_pane(index, groups)
            else:
                self.panes[index].sync(metrics, selected if selected is not None else next(unused, None),
                                       keep_missing=not switching_run)
        if count != self._pane_count:
            self._pane_count = count
            self._active = max(0, min(self._active, count - 1))
            self._zoomed = self._zoomed and count > 1
            self._layout_panes()
