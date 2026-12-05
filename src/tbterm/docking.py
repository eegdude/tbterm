"""Split and tab geometry, in terminal cells. Pane IDs stay stable across moves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, NamedTuple, Union


@dataclass(eq=False)
class Group:
    tabs: list[int]
    selected: int


@dataclass(eq=False)
class Split:
    axis: str
    first: Node
    second: Node
    ratio: float = 0.5


Node = Union[Group, Split]


class Rect(NamedTuple):
    x: int
    y: int
    width: int
    height: int


@dataclass
class DividerFrame:
    node: Split
    axis: str
    rect: Rect
    start: int
    extent: int
    minimum: int
    maximum: int

    def clamp(self, position: int) -> int:
        """Return a board-relative cell coordinate within both children's limits."""
        return max(self.start + self.minimum, min(self.start + self.maximum, position))

    def move(self, position: int) -> None:
        self.node.ratio = (self.clamp(position) - self.start) / (self.extent - 1)


def _leaves(node: Node | None) -> Iterator[Group]:
    if isinstance(node, Group):
        yield node
    elif isinstance(node, Split):
        yield from _leaves(node.first)
        yield from _leaves(node.second)


def _replace(node: Node | None, old: Node, new: Node | None) -> Node | None:
    """Replace a subtree, collapsing the parent of a removed leaf."""
    if node is old:
        return new
    if isinstance(node, Split):
        first = _replace(node.first, old, new)
        second = _replace(node.second, old, new)
        if first is None:
            return second
        if second is None:
            return first
        node.first, node.second = first, second
    return node


class DockLayout:
    def __init__(self, count: int = 1) -> None:
        self.root: Node | None = None
        self._capacity = 0
        self._custom = False
        self.set_count(count)

    def set_count(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("invalid pane count")
        if self.root is None and count:
            self.root = Group([0], 0)
            self._capacity = 1
        # Grow an automatic dashboard into two rows as metrics arrive. This
        # also works after restoring a saved layout with only one or two panes.
        while not self._custom and self._capacity < min(count, 4):
            slot = self._capacity
            new = Group([slot], slot)
            if slot == 2:
                assert self.root is not None
                self.root = Split("y", self.root, new)
            else:
                left = self._find(slot - 1)
                self.root = _replace(self.root, left, Split("x", left, new))
            self._capacity += 1
        if count > self._capacity:
            last_group = self._find(self._capacity - 1)
            last_group.tabs.extend(range(self._capacity, count))
            self._capacity = count
        self.count = count

    def remove_pane(self, index: int) -> None:
        """Close a graph and compact the indices of its surviving neighbors."""
        if not 0 <= index < self.count:
            raise IndexError(index)

        def prune(node: Node | None) -> Node | None:
            if isinstance(node, Split):
                first, second = prune(node.first), prune(node.second)
                if first is None or second is None:
                    return first or second
                return Split(node.axis, first, second, node.ratio)
            # Drop inactive slots too. A subsequent add gets a new graph.
            group = self._visible_group(node) if node is not None else None
            if group is None:
                return None
            tabs, selected = group.tabs.copy(), group.selected
            if index in tabs:
                position = tabs.index(index)
                tabs.pop(position)
                if not tabs:
                    return None
                if selected == index:
                    selected = tabs[min(position, len(tabs) - 1)]
            return Group([tab - int(tab > index) for tab in tabs], selected - int(selected > index))

        self.root = prune(self.root)
        self.count -= 1
        self._capacity = self.count
        self._custom = True

    def to_dict(self) -> dict:
        """Save the dashboard independently of the current terminal dimensions."""
        def encode(node: Node | None) -> dict | None:
            if isinstance(node, Split):
                first, second = encode(node.first), encode(node.second)
                if first is None or second is None:
                    return first or second
                return {"axis": node.axis, "ratio": node.ratio, "first": first, "second": second}
            group = self._visible_group(node) if node is not None else None
            if group is None:
                return None
            return {"tabs": group.tabs.copy(), "selected": group.selected}

        return {"custom": self._custom, "root": encode(self.root)}

    @classmethod
    def from_dict(cls, data: object, count: int) -> DockLayout:
        """Restore a snapshot after checking topology, indices and split ratios."""
        if type(count) is not int or count < 0:
            raise ValueError("invalid pane count")
        if not isinstance(data, dict) or type(data.get("custom")) is not bool or "root" not in data:
            raise ValueError("invalid dock layout")
        seen: set[int] = set()

        def decode(item: object) -> Node:
            if not isinstance(item, dict):
                raise ValueError("invalid layout node")
            if "tabs" in item:
                tabs, selected = item["tabs"], item.get("selected")
                if (
                    "axis" in item or not isinstance(tabs, list) or not tabs
                    or type(selected) is not int or selected not in tabs
                ):
                    raise ValueError("invalid tab group")
                for tab in tabs:
                    if type(tab) is not int or not 0 <= tab < count or tab in seen:
                        raise ValueError("invalid or duplicate pane index")
                    seen.add(tab)
                return Group(tabs.copy(), selected)
            axis, ratio = item.get("axis"), item.get("ratio")
            if axis not in ("x", "y") or type(ratio) not in (int, float) or not 0 < ratio < 1:
                raise ValueError("invalid split")
            return Split(axis, decode(item.get("first")), decode(item.get("second")), ratio)

        layout = cls(0)
        try:
            layout.root = None if data["root"] is None else decode(data["root"])
        except RecursionError as exc:
            raise ValueError("dock layout is too deeply nested") from exc
        if len(seen) != count:
            raise ValueError("dock layout does not contain every pane")
        layout._capacity = layout.count = count
        layout._custom = data["custom"]
        return layout

    def _find(self, pane: int) -> Group:
        return next(group for group in _leaves(self.root) if pane in group.tabs)

    def _visible_group(self, group: Group) -> Group | None:
        tabs = [tab for tab in group.tabs if tab < self.count]
        if not tabs:
            return None
        if len(tabs) == len(group.tabs):
            return group
        return Group(tabs, group.selected if group.selected in tabs else tabs[0])

    def groups(self) -> list[Group]:
        return [visible for group in _leaves(self.root) if (visible := self._visible_group(group))]

    def group(self, pane: int) -> Group:
        if not 0 <= pane < self.count:
            raise IndexError(pane)
        group = self._visible_group(self._find(pane))
        assert group is not None
        return group

    def activate(self, pane: int) -> None:
        if 0 <= pane < self.count:
            self._find(pane).selected = pane

    def dock(self, source: int, target: int, zone: str) -> bool:
        """Move one pane into a tab group or to an edge of the target group."""
        if zone not in ("center", "left", "right", "top", "bottom"):
            return False
        if not (0 <= source < self.count and 0 <= target < self.count):
            return False
        origin, destination = self._find(source), self._find(target)
        if origin is destination and (zone == "center" or len(self.group(target).tabs) == 1):
            return False

        old_index = origin.tabs.index(source)
        origin.tabs.remove(source)
        if not origin.tabs:
            remaining = _replace(self.root, origin, None)
            assert remaining is not None
            self.root = remaining
        elif origin.selected == source:
            origin.selected = origin.tabs[min(old_index, len(origin.tabs) - 1)]

        if zone == "center":
            destination.tabs.insert(destination.tabs.index(target) + 1, source)
            destination.selected = source
        else:
            moving = Group([source], source)
            first, second = (moving, destination) if zone in ("left", "top") else (destination, moving)
            axis = "x" if zone in ("left", "right") else "y"
            updated = _replace(self.root, destination, Split(axis, first, second))
            assert updated is not None
            self.root = updated
        self._custom = True
        return True

    def frames(
        self, width: int, height: int, *, min_width: int = 23, min_height: int = 6,
    ) -> tuple[list[tuple[Group, Rect]], list[DividerFrame]]:
        """Project visible panes onto the viewport, retaining the underlying splits."""
        if not self.count or self.root is None:
            return [], []
        leaves: dict[Group, Group] = {}
        sizes: dict[Node, tuple[int, int]] = {}
        stack_pair = self.count == 2 and not self._custom and width < 2 * min_width + 1

        def measure(node: Node) -> tuple[int, int]:
            if isinstance(node, Group):
                group = self._visible_group(node)
                if group:
                    leaves[node] = group
                    sizes[node] = min_width, min_height + int(len(group.tabs) > 1)
            else:
                w1, h1 = measure(node.first)
                w2, h2 = measure(node.second)
                if w1 and w2 and (node.axis == "y" or stack_pair):
                    sizes[node] = max(w1, w2), h1 + 1 + h2
                elif w1 and w2:
                    sizes[node] = w1 + 1 + w2, max(h1, h2)
                elif w1 or w2:
                    sizes[node] = max(w1, w2), max(h1, h2)
            return sizes.get(node, (0, 0))

        panels: list[tuple[Group, Rect]] = []
        dividers: list[DividerFrame] = []

        def place(node: Node, rect: Rect) -> None:
            if isinstance(node, Group):
                panels.append((leaves[node], rect))
                return
            if node.first not in sizes or node.second not in sizes:
                place(node.first if node.first in sizes else node.second, rect)
                return

            axis = "y" if stack_pair else node.axis
            x, y, w, h = rect
            horizontal = axis == "x"
            start, extent = (x, w) if horizontal else (y, h)
            dimension = 0 if horizontal else 1
            minimum = sizes[node.first][dimension]
            maximum = extent - 1 - sizes[node.second][dimension]
            cut = max(minimum, min(maximum, round((extent - 1) * node.ratio)))
            if horizontal:
                first = Rect(x, y, cut, h)
                line = Rect(x + cut, y, 1, h)
                second = Rect(x + cut + 1, y, w - cut - 1, h)
            else:
                first = Rect(x, y, w, cut)
                line = Rect(x, y + cut, w, 1)
                second = Rect(x, y + cut + 1, w, h - cut - 1)
            dividers.append(DividerFrame(node, axis, line, start, extent, minimum, maximum))
            place(node.first, first)
            place(node.second, second)

        required_width, required_height = measure(self.root)
        if width >= required_width and height >= required_height:
            place(self.root, Rect(0, 0, width, height))
        return panels, dividers
