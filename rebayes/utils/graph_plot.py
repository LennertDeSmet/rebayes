"""Matplotlib rendering of a directed graph, sized from its own layout.

Figure size, node size, font size and orientation are derived from the graph.
The layout is computed in inches from boxes measured to fit their labels, so the
drawing never has to be squeezed into a preset figure.

Node colour encodes a group, which is the distribution family for a ``Relay``.
Every node also carries its group as text, so identity does not rest on colour.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from textwrap import wrap
from typing import TYPE_CHECKING, Any

from .graph_layout import Layout, layered_layout, spring_layout

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["draw_graph"]

# A group past the last slot falls back to grey.
_PALETTE = (
    "#2a78d6",  # blue
    "#008300",  # green
    "#e87ba4",  # magenta
    "#eda100",  # yellow
    "#1baf7a",  # aqua
    "#eb6834",  # orange
    "#4a3aa7",  # violet
    "#e34948",  # red
)
_NEUTRAL = "#8a8a85"
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_SOFT = "#52514e"
_EDGE = "#9a9a95"

# Character width as a fraction of the font size. DejaVu Sans averages just under 0.6.
_CHAR_WIDTH = 0.62
_DETAIL_WIDTH = 0.58
_LINE_HEIGHT = 1.34
_PAD_X = 0.17
_PAD_Y = 0.11

# Share of a group's hue in its fill. Boxes have no outline.
_FILL = 0.30
_FILL_MUTED = 0.12


@dataclass(frozen=True)
class _Box:
    """A node's label lines and the box that holds them, in inches."""

    lines: tuple[str, ...]
    detail: str
    width: float
    height: float


def _tint(colour: str, amount: float = _FILL) -> tuple[float, float, float]:
    """Blend *colour* towards white, for a fill that dark text sits on."""
    from matplotlib.colors import to_rgb

    red, green, blue = to_rgb(colour)
    return tuple(1.0 - amount * (1.0 - channel) for channel in (red, green, blue))


def _measure(
    nodes: Sequence[str],
    labels: Mapping[str, str],
    details: Mapping[str, str],
    font_size: float,
    wrap_at: int,
) -> dict[str, _Box]:
    """Size every node box to the text it has to hold."""
    boxes = {}
    for name in nodes:
        label = labels.get(name, name)
        lines = tuple(wrap(label, wrap_at) or [label])

        detail = details.get(name, "")

        widest = max(len(line) for line in lines) * _CHAR_WIDTH
        widest = max(widest, len(detail) * _DETAIL_WIDTH)

        width = widest * font_size / 72.0 + 2 * _PAD_X

        count = len(lines) + (1 if detail else 0)
        height = count * _LINE_HEIGHT * font_size / 72.0 + 2 * _PAD_Y

        boxes[name] = _Box(lines, detail, max(width, 0.5), height)

    return boxes


def _orient(
    layout: Layout, sideways: bool
) -> tuple[dict[str, tuple[float, float]], dict]:
    """Map ``(breadth, depth)`` coordinates onto ``(x, y)``.

    Depth grows downwards for a top-to-bottom drawing and rightwards otherwise.
    """

    def place(point: tuple[float, float]) -> tuple[float, float]:
        """Send one ``(breadth, depth)`` point to its drawing coordinates."""
        if sideways:
            return (point[1], -point[0])

        return (point[0], -point[1])

    positions = {name: place(point) for name, point in layout.positions.items()}
    routes = {
        edge: [place(point) for point in points]
        for edge, points in layout.routes.items()
    }

    return positions, routes


def _exit_point(
    centre: tuple[float, float],
    width: float,
    height: float,
    towards: tuple[float, float],
    pad: float,
) -> tuple[float, float]:
    """Return where the ray from *centre* to *towards* leaves the node box."""
    dx = towards[0] - centre[0]
    dy = towards[1] - centre[1]

    if dx == 0.0 and dy == 0.0:
        return centre

    half_x = 0.5 * width + pad
    half_y = 0.5 * height + pad

    scale_x = abs(half_x / dx) if dx else float("inf")
    scale_y = abs(half_y / dy) if dy else float("inf")

    scale = min(scale_x, scale_y)
    return (centre[0] + dx * scale, centre[1] + dy * scale)


def _stubs(
    tail: tuple[float, float],
    head: tuple[float, float],
    tail_box: _Box,
    head_box: _Box,
    sideways: bool,
    length: float,
) -> list[tuple[float, float]]:
    """Return waypoints that make an edge leave and arrive along the flow.

    Without them a steep edge leaves through the side of its box and can graze a
    neighbour. The rounded path turns the stubs into a smooth S-curve.
    """
    if sideways:
        forward = 1.0 if head[0] >= tail[0] else -1.0
        out = tail[0] + forward * (0.5 * tail_box.width + length)
        into = head[0] - forward * (0.5 * head_box.width + length)

        leave = (out, tail[1] + _spread(head[1] - tail[1], tail_box.height))
        arrive = (into, head[1] + _spread(tail[1] - head[1], head_box.height))
    else:
        forward = 1.0 if head[1] >= tail[1] else -1.0
        out = tail[1] + forward * (0.5 * tail_box.height + length)
        into = head[1] - forward * (0.5 * head_box.height + length)

        leave = (tail[0] + _spread(head[0] - tail[0], tail_box.width), out)
        arrive = (head[0] + _spread(tail[0] - head[0], head_box.width), into)

    return [leave, arrive]


def _spread(offset: float, extent: float) -> float:
    """Shift an edge's foot towards the other end, without leaving the face.

    This fans out several edges that meet one node.
    """
    limit = 0.34 * extent
    return max(-limit, min(limit, 0.25 * offset))


def _rounded_path(points: Sequence[tuple[float, float]], radius: float):
    """Build a path through *points* with the corners rounded off."""
    from matplotlib.path import Path

    vertices = [points[0]]
    codes = [Path.MOVETO]
    for before, corner, after in zip(points, points[1:], points[2:]):
        entry = _step(corner, before, radius)
        exit_ = _step(corner, after, radius)

        vertices.extend([entry, corner, exit_])
        codes.extend([Path.LINETO, Path.CURVE3, Path.CURVE3])

    vertices.append(points[-1])
    codes.append(Path.LINETO)

    return Path(vertices, codes)


def _step(
    origin: tuple[float, float], towards: tuple[float, float], distance: float
) -> tuple[float, float]:
    """Move *distance* from *origin* towards *towards*, never overshooting."""
    dx = towards[0] - origin[0]
    dy = towards[1] - origin[1]

    length = (dx * dx + dy * dy) ** 0.5

    if length == 0.0:
        return origin

    fraction = min(distance, 0.5 * length) / length
    return (origin[0] + dx * fraction, origin[1] + dy * fraction)


def _colours(groups: Mapping[str, str], group_order: Sequence[str]) -> dict[str, str]:
    """Assign a palette slot to each group.

    A group in ``group_order`` keeps the slot at its position there, so a subgraph
    keeps the colours of the whole model.
    """
    positions = {group: index for index, group in enumerate(group_order)}
    spare = len(positions)
    slots = {}
    for group in dict.fromkeys(groups.values()):
        if group in positions:
            index = positions[group]
        else:
            index = spare
            spare += 1

        slots[group] = _PALETTE[index] if index < len(_PALETTE) else _NEUTRAL

    return slots


def draw_graph(
    nodes: Sequence[str],
    parents: Mapping[str, Sequence[str]],
    *,
    labels: Mapping[str, str] | None = None,
    details: Mapping[str, str] | None = None,
    groups: Mapping[str, str] | None = None,
    group_order: Sequence[str] = (),
    muted: Sequence[str] = (),
    title: str | None = None,
    layout: str = "layered",
    direction: str = "auto",
    figsize: tuple[float, float] | None = None,
    font_size: float | None = None,
    max_size: float = 30.0,
    dpi: int = 200,
    ax: Any | None = None,
    legend: bool = True,
) -> "Figure":
    """Draw a directed graph and return the figure.

    Args:
        nodes: Node names in declaration order.
        parents: Incoming neighbours of each node.
        labels: Text of each node. Defaults to the name.
        details: Second, smaller line of text for a node, such as a type or dimension.
        groups: Group of each node, which drives its colour and the legend.
        group_order: Preferred group order, so related graphs keep their colours.
        muted: Nodes drawn in a paler fill, for placeholders owned by a larger graph.
        title: Caption above the drawing.
        layout: ``"layered"`` or ``"spring"``.
        direction: ``"auto"``, ``"vertical"`` or ``"horizontal"``.
        figsize: Figure size in inches. Derived from the layout when omitted.
        font_size: Label size in points, scaled down if ``max_size`` caps the drawing.
        max_size: Largest figure dimension in inches. Bigger drawings are scaled down.
        dpi: Resolution, reduced if needed to stay within the backend's pixel limit.
        ax: Existing axes to draw into. The caller then owns the figure size.
        legend: Draw a legend when more than one group is present.

    Returns:
        The figure holding the drawing.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If ``layout`` or ``direction`` is not an accepted value.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
    except ImportError as error:
        raise ImportError(
            "Plotting requires 'matplotlib'. Install it with 'pip install matplotlib'."
        ) from error

    if layout not in {"layered", "spring"}:
        raise ValueError(f"Unknown layout {layout!r}; expected 'layered' or 'spring'.")

    if direction not in {"auto", "vertical", "horizontal"}:
        raise ValueError(
            f"Unknown direction {direction!r}; "
            "expected 'auto', 'vertical' or 'horizontal'."
        )

    nodes = list(nodes)
    labels = dict(labels or {})
    details = dict(details or {})
    groups = dict(groups or {})
    muted = set(muted)

    base_font = 9.5 if font_size is None else float(font_size)

    boxes = _measure(nodes, labels, details, base_font, wrap_at=22)

    if not nodes:
        boxes = {}

    # Layout is cheap next to rendering, so try both orientations.
    candidates = {}
    for sideways in (False, True):
        sizes = {
            name: (box.height, box.width) if sideways else (box.width, box.height)
            for name, box in boxes.items()
        }

        if layout == "spring":
            candidates[sideways] = spring_layout(nodes, parents, sizes)
        else:
            candidates[sideways] = layered_layout(nodes, parents, sizes)

    if direction == "auto":
        sideways = _prefer_sideways(candidates)
    else:
        sideways = direction == "horizontal"

    positions, routes = _orient(candidates[sideways], sideways)

    figure, axes, scale = _prepare_axes(
        plt, boxes, positions, ax, figsize, max_size, dpi, bool(title), legend
    )
    font = base_font * scale

    slots = _colours(groups, group_order)

    straight = layout == "spring"

    for edge, points in routes.items():
        tail, head = edge

        if tail not in positions or head not in positions:
            continue

        waypoints = list(points[1:-1])

        if not straight:
            leave, arrive = _stubs(
                positions[tail],
                positions[head],
                boxes[tail],
                boxes[head],
                sideways,
                length=0.16,
            )
            waypoints = [leave, *waypoints, arrive]

        towards_tail = waypoints[0] if waypoints else positions[head]
        towards_head = waypoints[-1] if waypoints else positions[tail]

        start = _exit_point(
            positions[tail], boxes[tail].width, boxes[tail].height, towards_tail, 0.02
        )
        end = _exit_point(
            positions[head], boxes[head].width, boxes[head].height, towards_head, 0.03
        )

        route = [start, *waypoints, end]
        path = _rounded_path(route, radius=0.2) if len(route) > 2 else None

        arrow = FancyArrowPatch(
            posA=None if path else start,
            posB=None if path else end,
            path=path,
            arrowstyle="-|>",
            mutation_scale=9.0 * scale,
            linewidth=max(0.35, 1.2 * scale),
            color=_EDGE,
            shrinkA=0.0,
            shrinkB=0.0,
            joinstyle="round",
            capstyle="round",
            zorder=1,
        )
        axes.add_patch(arrow)

    for name in nodes:
        box = boxes[name]
        x, y = positions[name]

        colour = slots.get(groups.get(name, ""), _NEUTRAL)
        fill = _FILL_MUTED if name in muted else _FILL

        patch = FancyBboxPatch(
            (x - 0.5 * box.width, y - 0.5 * box.height),
            box.width,
            box.height,
            boxstyle="round,pad=0,rounding_size=0.09",
            facecolor=_tint(colour, fill),
            edgecolor="none",
            linewidth=0.0,
            zorder=2,
        )
        axes.add_patch(patch)

        _label(axes, box, x, y, font)

    if legend and len({groups[name] for name in nodes if name in groups}) > 1:
        handles = [
            Patch(facecolor=_tint(slots[group]), edgecolor="none", label=group)
            for group in slots
        ]
        axes.legend(
            handles=handles,
            loc="upper left",
            frameon=False,
            fontsize=font,
            ncols=min(len(handles), 4),
            handlelength=1.2,
            borderpad=0.0,
            columnspacing=1.2,
        )

    if title:
        axes.set_title(title, fontsize=font * 1.25, color=_INK, loc="left", pad=6.0)

    return figure


def _label(axes, box: _Box, x: float, y: float, font: float) -> None:
    """Write a node's name, and its detail line underneath."""
    step = _LINE_HEIGHT * font / 72.0
    count = len(box.lines) + (1 if box.detail else 0)

    top = y + 0.5 * step * (count - 1)

    for index, line in enumerate(box.lines):
        axes.text(
            x,
            top - index * step,
            line,
            ha="center",
            va="center",
            fontsize=font,
            color=_INK,
            zorder=3,
        )

    if box.detail:
        axes.text(
            x,
            top - len(box.lines) * step,
            box.detail,
            ha="center",
            va="center",
            fontsize=font * 0.78,
            color=_INK_SOFT,
            zorder=3,
        )


def _prefer_sideways(candidates: Mapping[bool, Layout]) -> bool:
    """Pick the orientation whose aspect ratio reads best on a page."""
    target = 1.5
    best = False
    best_score = float("inf")
    for sideways, layout in candidates.items():
        width = layout.depth if sideways else layout.breadth
        height = layout.breadth if sideways else layout.depth

        if width <= 0.0 or height <= 0.0:
            continue

        score = abs((width / height / target) ** 0.5 - 1.0)

        if score < best_score:
            best_score = score
            best = sideways

    return best


def _prepare_axes(
    plt,
    boxes: Mapping[str, _Box],
    positions: Mapping[str, tuple[float, float]],
    ax,
    figsize: tuple[float, float] | None,
    max_size: float,
    dpi: int,
    has_title: bool,
    legend: bool,
):
    """Create or adopt axes covering the drawing, and return the scale.

    The axes use equal aspect, so one data unit is one inch times the scale, which
    keeps line widths and font sizes in proportion.
    """
    margin = 0.3
    header = 0.5 if (has_title or legend) else 0.0

    corners = [
        (
            x - 0.5 * boxes[name].width,
            x + 0.5 * boxes[name].width,
            y - 0.5 * boxes[name].height,
            y + 0.5 * boxes[name].height,
        )
        for name, (x, y) in positions.items()
    ]
    left = min((corner[0] for corner in corners), default=0.0)
    right = max((corner[1] for corner in corners), default=1.0)
    bottom = min((corner[2] for corner in corners), default=0.0)
    top = max((corner[3] for corner in corners), default=1.0)

    left -= margin
    right += margin
    bottom -= margin
    top += margin + header

    width = max(right - left, 1e-3)
    height = max(top - bottom, 1e-3)

    if ax is not None:
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

        return ax.figure, ax, 1.0

    scale = 1.0

    if figsize is None:
        scale = min(1.0, max_size / max(width, height))
        figsize = (width * scale, height * scale)
    else:
        scale = min(figsize[0] / width, figsize[1] / height)

    dpi = int(min(dpi, 60000 / max(figsize)))
    figure = plt.figure(figsize=figsize, dpi=max(dpi, 30), facecolor=_SURFACE)

    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)
    axes.set_aspect("equal", adjustable="box")
    axes.set_axis_off()
    axes.set_facecolor(_SURFACE)

    return figure, axes, scale
