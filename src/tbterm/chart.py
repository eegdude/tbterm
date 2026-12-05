"""Render metric histories using the 2-by-4 dot grid of terminal Braille cells."""

import colorsys
import math
from collections.abc import Mapping, Sequence
from itertools import groupby

from rich.text import Text

Points = Sequence[tuple[int, float]]

# Keep familiar device colors stable even as other devices appear or disappear.
_GPU_COLORS = (
    "#55d8dc", "#ffae6f", "#be9eff", "#93d583", "#ff809f", "#78afff",
    "#ead361", "#f0a2dd", "#5de2a9", "#d68165", "#8d94ed", "#b4ba66",
)


def gpu_color(gpu: int) -> str:
    if 0 <= gpu < len(_GPU_COLORS):
        return _GPU_COLORS[gpu]
    hue = ((gpu * 2654435761) % (1 << 32)) / (1 << 32)
    rgb = colorsys.hsv_to_rgb(hue, 0.55, 0.93)
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def _line(columns: list[int], x0: int, y0: int, x1: int, y1: int) -> None:
    if x0 == x1:
        # A dense bucket may have many samples in one column. Mark the whole
        # interval at once, keeping even a one-sample spike visible.
        top, bottom = sorted((y0, y1))
        columns[x0] |= ((1 << (bottom - top + 1)) - 1) << top
        return

    dx, dy = x1 - x0, y1 - y0
    distance = max(abs(dx), abs(dy))
    for offset in range(distance + 1):
        x = x0 + (dx * offset + distance // 2) // distance
        y = y0 + (dy * offset + distance // 2) // distance
        columns[x] |= 1 << y


def _cell(left: int, right: int) -> str:
    # Braille dots 1,2,3 / 4,5,6 are the top three rows. Dots 7,8
    # are the bottom row. The columns passed here start at the current row.
    dots = (left & 7) | ((right & 7) << 3) | ((left & 8) << 3) | ((right & 8) << 4)
    return chr(0x2800 + dots) if dots else " "


def _step_labels(start: int, end: int, width: int) -> str:
    first, last = str(start), str(end)
    if start == end:
        return first.center(width) if len(first) <= width else f"{first[:width - 1]}…"
    if len(first) + len(last) + 1 > width:
        last = f"+{end - start}"
    if len(first) + len(last) + 1 <= width:
        return first + last.rjust(width - len(first))
    if len(first) <= width:
        return first
    return first[:width - 1] + "…"


def _value_labels(low: float, high: float, rows: int) -> dict[int, str]:
    labels = {}
    if low == high:
        labels[rows // 2] = f"{low:.5g}"
    else:
        precision = 5
        while precision < 17 and f"{low:.{precision}g}" == f"{high:.{precision}g}":
            precision += 1
        labels[0] = f"{high:.{precision}g}"
        labels[rows - 1] = f"{low:.{precision}g}"
        if rows >= 5:
            middle = rows // 2
            fraction = (middle * 4 + 1.5) / (rows * 4 - 1)
            middle_label = f"{high * (1 - fraction) + low * fraction:.{precision}g}"
            if middle_label not in labels.values():
                labels[middle] = middle_label
    return labels


def _raster(points: Points, start: int, end: int, low: float, high: float,
            cells: int, rows: int) -> list[int]:
    columns = [0] * (cells * 2)
    xmax, ymax = len(columns) - 1, rows * 4 - 1
    span = high - low
    step_span = end - start
    previous = None
    for step, value in points:
        if not math.isfinite(value):
            previous = None
            continue
        if step_span:
            x = ((step - start) * xmax + step_span // 2) // step_span
        else:
            x = xmax // 2
        if low == high:
            y = rows * 2
        elif math.isfinite(span):
            y = round((high - value) / span * ymax)
        else:
            # Finite values at opposite float extremes can have an infinite difference.
            y = round((high / 2 - value / 2) / (high / 2 - low / 2) * ymax)
        if previous is None:
            columns[x] |= 1 << y
        else:
            _line(columns, *previous, x, y)
        previous = x, y
    return columns


def scalar_chart(points: Points, width: int, height: int) -> str:
    """Plot sorted (step, value) points inside the given terminal dimensions."""
    if width <= 0 or height <= 0:
        return ""
    low, high = math.inf, -math.inf
    for _, value in points:
        if math.isfinite(value):
            low, high = min(low, value), max(high, value)
    if low > high:
        return ("No finite values" if points else "No data")[:width]

    start, end = points[0][0], points[-1][0]
    rows = height - 3
    labels = _value_labels(low, high, rows)
    margin = max(5, *(len(label) for label in labels.values()))
    cells = width - margin - 2
    if rows < 2 or cells < 4:
        summary = f"value {low:.5g}" if low == high else f"value {low:.5g}…{high:.5g}"
        return "\n".join(line[:width] for line in (summary, f"step {start}…{end}")[:height])

    columns = _raster(points, start, end, low, high, cells, rows)
    lines = ["value".rjust(margin)]
    for row in range(rows):
        shift = row * 4
        trace = "".join(
            _cell(columns[x] >> shift, columns[x + 1] >> shift)
            for x in range(0, len(columns), 2)
        )
        lines.append(labels.get(row, "").rjust(margin) + " │" + trace)
    lines.append(" " * (margin + 1) + "└" + "─" * cells)
    lines.append("step".rjust(margin) + "  " + _step_labels(start, end, cells))
    return "\n".join(lines)


def _legend_entries(curves: Mapping[int, Points], unit: str) -> list[Text]:
    entries = []
    for gpu, points in sorted(curves.items()):
        value = points[-1][1] if points else math.nan
        latest = f"{value:.4g} {unit}".rstrip() if math.isfinite(value) else "—"
        entries.append(Text(f"GPU {gpu} {latest}", style=gpu_color(gpu)))
    return entries


def overlay_legend(curves: Mapping[int, Points], unit: str) -> Text:
    """Full device readings, also available when the pane crops its on-screen key."""
    return Text("\n").join(_legend_entries(curves, unit))


def _legend_lines(entries: list[Text], width: int, limit: int) -> list[Text]:
    lines: list[Text] = []
    for i, entry in enumerate(entries):
        if not lines or len(lines[-1]) + 2 + len(entry) > width:
            if len(lines) == limit:
                # Keep the number of hidden devices visible on the final line.
                suffix = f" +{len(entries) - i}"
                if width <= len(suffix):
                    lines[-1] = Text("…", style="dim")
                else:
                    lines[-1].truncate(width - len(suffix), overflow="ellipsis")
                    lines[-1].append(suffix, style="dim")
                break
            lines.append(Text())
        elif lines[-1]:
            lines[-1].append("  ")
        lines[-1].append_text(entry)
        lines[-1].truncate(width, overflow="ellipsis")
    return lines


def _overlay_row(rasters: list[tuple[str, list[int]]], cells: int, row: int):
    shift = row * 4
    for cell in range(cells):
        left = right = 0
        colors = []
        for color, columns in rasters:
            a = (columns[cell * 2] >> shift) & 15
            b = (columns[cell * 2 + 1] >> shift) & 15
            if a or b:
                left |= a
                right |= b
                colors.append(color)
        # A terminal cell has one foreground color. Alternate the contributors
        # along coincident lines, keeping the union of their Braille dots.
        color = colors[(cell + row) % len(colors)] if colors else None
        yield color, _cell(left, right)


def overlay_chart(curves: Mapping[int, Points], width: int, height: int, *,
                  unit: str, x_label: str, message: str = "") -> Text:
    """Plot independently sampled devices against a shared pair of axes."""
    chart = Text(no_wrap=True, overflow="crop")
    if width <= 0 or height <= 0:
        return chart
    low, high = math.inf, -math.inf
    histories = []
    for gpu, points in sorted(curves.items()):
        if points:
            histories.append((gpu, points))
        for _, value in points:
            if math.isfinite(value):
                low, high = min(low, value), max(high, value)
    if low > high:
        hint = message or ("No finite GPU memory values" if histories else "Waiting for GPU memory samples")
        # Empty panes have room to wrap a long collector status over multiple lines.
        return Text(hint, overflow="fold")

    start = min(points[0][0] for _, points in histories)
    end = max(points[-1][0] for _, points in histories)
    lines = _legend_lines(_legend_entries(curves, unit), width, max(1, height - 4))
    available = height - len(lines)
    # Short panes keep the curve and x labels, omitting the horizontal rule.
    rule = available >= 5
    rows = available - int(available >= 2) - int(rule)
    labels = _value_labels(low, high, max(rows, 1))
    margin = max(4, len(x_label), *(len(s) for s in labels.values()))
    cells = width - margin - 2
    if rows >= 1 and cells >= 2:
        rasters = [
            (gpu_color(gpu), _raster(points, start, end, low, high, cells, rows))
            for gpu, points in histories
        ]
        for row in range(rows):
            line = Text(labels.get(row, "").rjust(margin) + " │")
            for color, chars in groupby(_overlay_row(rasters, cells, row), key=lambda cell: cell[0]):
                line.append("".join(char for _, char in chars), style=color)
            lines.append(line)
        if rule:
            lines.append(Text(" " * (margin + 1) + "└" + "─" * cells))
        if available >= 2:
            lines.append(Text(x_label.rjust(margin) + "  " + _step_labels(start, end, cells)))
    elif available:
        summary = Text(f"{low:.4g}…{high:.4g} {unit}".rstrip())
        summary.truncate(width, overflow="ellipsis")
        lines.append(summary)
    chart.append_text(Text("\n").join(lines))
    return chart
