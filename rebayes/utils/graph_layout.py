"""Layered (Sugiyama-style) layout for directed graphs.

The layout uses two abstract axes, ``depth`` along the edges and ``breadth``
across a layer, so a caller can draw it top-to-bottom or left-to-right. Node
sizes and the result share one unit, so the bounding box is the canvas.

The pipeline breaks cycles, assigns layers, replaces long edges by chains of
dummy nodes, reduces crossings by median sweeps and transpositions, and assigns
breadth by weighted isotonic regression. The layered layout uses only the
standard library.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = ["Layout", "layered_layout", "spring_layout"]

Point = tuple[float, float]
Edge = tuple[str, str]
Size = tuple[float, float]

# Dummy keys stand in for a long edge crossing a layer. They are tuples, so
# they can never collide with a node name (always a string).
_Dummy = tuple[str, int, int]
_Key = str | _Dummy

# Per-layer key lists, the predecessor and successor maps of the graph once
# long edges have been split, and the chain of keys each edge follows.
_Expanded = tuple[
    dict[int, list[_Key]],
    dict[_Key, list[_Key]],
    dict[_Key, list[_Key]],
    dict[Edge, list[_Key]],
]


@dataclass
class Layout:
    """A computed graph layout in ``(breadth, depth)`` coordinates.

    Attributes:
        positions: Centre of every node by name.
        routes: Polyline of every edge from parent to child, one waypoint per layer.
        breadth: Extent of the drawing along the breadth axis.
        depth: Extent of the drawing along the depth axis.
    """

    positions: dict[str, Point]
    routes: dict[Edge, list[Point]]
    breadth: float
    depth: float


@dataclass(frozen=True)
class _Options:
    """Tunable spacings, all in layout units."""

    node_gap: float = 0.35
    layer_gap: float = 0.75
    component_gap: float = 0.8
    dummy_breadth: float = 0.18
    dummy_weight: float = 8.0
    sweeps: int = 4
    centring: float = 3.0
    target_aspect: float = 1.6


def layered_layout(
    nodes: Sequence[str],
    parents: Mapping[str, Sequence[str]],
    sizes: Mapping[str, Size],
    *,
    node_gap: float = 0.35,
    layer_gap: float = 0.75,
    component_gap: float = 0.8,
    sweeps: int = 4,
    centring: float = 3.0,
    target_aspect: float = 1.6,
) -> Layout:
    """Lay out a directed graph in layers.

    Args:
        nodes: Node names. Their order breaks ties, so the layout is deterministic.
        parents: Incoming neighbours of each node. Unknown names, duplicates and
            self-loops are ignored so a malformed graph can still be drawn.
        sizes: ``(breadth, depth)`` extent of each node, ``(1.0, 1.0)`` if missing.
        node_gap: Minimum space between two nodes of one layer.
        layer_gap: Space between consecutive layers.
        component_gap: Space between two weakly connected components.
        sweeps: Down and up passes for crossing reduction and coordinate assignment.
        centring: Pull towards a layer-centred placement relative to one edge's pull.
            Zero lets the drawing shear diagonally. Large values centre every layer.
        target_aspect: Breadth to depth ratio aimed for when packing components.

    Returns:
        Positions, edge routes and the bounding box of the drawing.
    """
    options = _Options(
        node_gap=node_gap,
        layer_gap=layer_gap,
        component_gap=component_gap,
        sweeps=max(1, sweeps),
        centring=max(0.0, centring),
        target_aspect=target_aspect,
    )
    nodes = list(nodes)

    if not nodes:
        return Layout(positions={}, routes={}, breadth=0.0, depth=0.0)

    sizes = {name: tuple(sizes.get(name, (1.0, 1.0))) for name in nodes}
    edges = _clean_edges(nodes, parents)
    edges, flipped = _break_cycles(nodes, edges)

    parts = []
    for component in _components(nodes, edges):
        member = set(component)
        inner = [(u, v) for u, v in edges if u in member and v in member]

        parts.append(_layout_component(component, inner, sizes, flipped, options))

    return _pack(parts, options)


def _clean_edges(
    nodes: Sequence[str], parents: Mapping[str, Sequence[str]]
) -> list[Edge]:
    """Return deduplicated ``(parent, child)`` edges between known nodes."""
    known = set(nodes)
    seen: set[Edge] = set()
    edges: list[Edge] = []
    for child in nodes:
        for parent in parents.get(child, ()) or ():
            if parent not in known or parent == child:
                continue

            if (parent, child) in seen:
                continue

            seen.add((parent, child))
            edges.append((parent, child))

    return edges


def _successors(nodes: Sequence[str], edges: Iterable[Edge]) -> dict[str, list[str]]:
    """Return the adjacency list of *edges*, with an entry for every node."""
    succ: dict[str, list[str]] = {node: [] for node in nodes}

    for parent, child in edges:
        succ[parent].append(child)

    return succ


def _break_cycles(
    nodes: Sequence[str], edges: list[Edge]
) -> tuple[list[Edge], set[Edge]]:
    """Reverse a set of back edges to make the graph acyclic.

    The depth-first back edges are reversed instead of dropped, and the caller flips
    their routes back afterwards.
    """
    succ = _successors(nodes, edges)
    colour = dict.fromkeys(nodes, 0)

    back: set[Edge] = set()
    for root in nodes:
        if colour[root]:
            continue

        colour[root] = 1
        stack = [(root, iter(succ[root]))]
        while stack:
            node, children = stack[-1]
            child = next(children, None)

            if child is None:
                colour[node] = 2
                stack.pop()
            elif colour[child] == 1:
                back.add((node, child))
            elif colour[child] == 0:
                colour[child] = 1
                stack.append((child, iter(succ[child])))

    if not back:
        return edges, back

    forward = [(v, u) if (u, v) in back else (u, v) for u, v in edges]
    return forward, back


def _components(nodes: Sequence[str], edges: Iterable[Edge]) -> list[list[str]]:
    """Split the nodes into weakly connected components, in declaration order."""
    neighbours: dict[str, list[str]] = {node: [] for node in nodes}

    for parent, child in edges:
        neighbours[parent].append(child)
        neighbours[child].append(parent)

    seen: set[str] = set()
    components: list[list[str]] = []
    for root in nodes:
        if root in seen:
            continue

        seen.add(root)
        queue = deque([root])
        found = []
        while queue:
            node = queue.popleft()
            found.append(node)

            for other in neighbours[node]:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)

        member = set(found)
        components.append([node for node in nodes if node in member])

    return components


def _topological(nodes: Sequence[str], edges: Iterable[Edge]) -> list[str]:
    """Return a topological order of an acyclic graph, ties by input order."""
    succ = _successors(nodes, edges)
    indegree = dict.fromkeys(nodes, 0)

    for children in succ.values():
        for child in children:
            indegree[child] += 1

    ready = deque(node for node in nodes if indegree[node] == 0)
    order: list[str] = []
    while ready:
        node = ready.popleft()
        order.append(node)

        for child in succ[node]:
            indegree[child] -= 1

            if indegree[child] == 0:
                ready.append(child)

    return order


def _assign_layers(nodes: Sequence[str], edges: Sequence[Edge]) -> dict[str, int]:
    """Assign each node to a layer, minimising how far edges travel.

    Nodes start at their longest distance from a root. A second pass then pulls each
    node down to just above its earliest child, so a parentless node does not sit in
    the top layer above a deep child.
    """
    order = _topological(nodes, edges)
    parents: dict[str, list[str]] = {node: [] for node in nodes}
    children: dict[str, list[str]] = {node: [] for node in nodes}

    for parent, child in edges:
        parents[child].append(parent)
        children[parent].append(child)

    layer = dict.fromkeys(nodes, 0)
    for node in order:
        if parents[node]:
            layer[node] = 1 + max(layer[parent] for parent in parents[node])

    for node in reversed(order):
        if children[node]:
            layer[node] = min(layer[child] for child in children[node]) - 1

    return layer


def _expand(
    nodes: Sequence[str],
    edges: Sequence[Edge],
    layer: Mapping[str, int],
) -> _Expanded:
    """Insert dummy nodes so that every edge spans exactly one layer.

    Returns:
        The per-layer key lists, the predecessor and successor maps, and the key
        chain of each original edge.
    """
    layers: dict[int, list[_Key]] = {}
    for node in nodes:
        layers.setdefault(layer[node], []).append(node)

    pred: dict[_Key, list[_Key]] = {node: [] for node in nodes}
    succ: dict[_Key, list[_Key]] = {node: [] for node in nodes}
    chains: dict[Edge, list[_Key]] = {}
    for index, (parent, child) in enumerate(edges):
        chain: list[_Key] = [parent]
        for step, depth in enumerate(range(layer[parent] + 1, layer[child])):
            dummy: _Dummy = ("\x00dummy", index, step)
            layers.setdefault(depth, []).append(dummy)

            pred[dummy] = []
            succ[dummy] = []

            chain.append(dummy)

        chain.append(child)

        for tail, head in zip(chain, chain[1:]):
            succ[tail].append(head)
            pred[head].append(tail)

        chains[(parent, child)] = chain

    ordered = {depth: layers[depth] for depth in sorted(layers)}
    return ordered, pred, succ, chains


def _median(values: Sequence[float], fallback: float) -> float:
    """Return the median of *values*, or *fallback* when there are none."""
    if not values:
        return fallback

    ordered = sorted(values)
    middle = len(ordered) // 2

    if len(ordered) % 2:
        return ordered[middle]

    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _count_crossings(
    upper: Sequence[_Key], lower: Sequence[_Key], succ: Mapping[_Key, list[_Key]]
) -> int:
    """Count edge crossings between two adjacent layers."""
    index = {key: position for position, key in enumerate(lower)}
    spans = []
    for position, key in enumerate(upper):
        for child in succ.get(key, ()):
            if child in index:
                spans.append((position, index[child]))

    crossings = 0
    for i, (top_a, bottom_a) in enumerate(spans):
        for top_b, bottom_b in spans[i + 1 :]:
            if (top_a - top_b) * (bottom_a - bottom_b) < 0:
                crossings += 1

    return crossings


def _total_crossings(
    orders: Mapping[int, list[_Key]], succ: Mapping[_Key, list[_Key]]
) -> int:
    """Count edge crossings over the whole drawing."""
    depths = sorted(orders)
    pairs = zip(depths, depths[1:])

    return sum(_count_crossings(orders[a], orders[b], succ) for a, b in pairs)


def _median_sweep(
    orders: dict[int, list[_Key]],
    depths: Sequence[int],
    neighbours: Mapping[_Key, list[_Key]],
    reference: int,
) -> None:
    """Reorder each layer by the median position of its fixed neighbours.

    A node without neighbours in the reference layer keeps its own index, so
    it drifts as little as possible instead of being flung to one end.
    """
    for depth in depths:
        fixed = orders.get(depth + reference)

        if not fixed:
            continue

        index = {key: position for position, key in enumerate(fixed)}
        keys = orders[depth]

        scale = len(fixed) / max(1, len(keys))
        ranked = []
        for position, key in enumerate(keys):
            neighbouring = neighbours.get(key, ())
            anchors = [index[other] for other in neighbouring if other in index]

            ranked.append((_median(anchors, position * scale), position, key))

        ranked.sort(key=lambda item: (item[0], item[1]))
        orders[depth] = [key for _, _, key in ranked]


def _transpose(
    orders: dict[int, list[_Key]],
    depths: Sequence[int],
    succ: Mapping[_Key, list[_Key]],
) -> bool:
    """Swap adjacent nodes while that removes crossings. Report any change."""
    improved = False
    for depth in depths[1:]:
        upper = orders[depth - 1]
        lower = orders[depth]

        for position in range(len(lower) - 1):
            before = _count_crossings(upper, lower, succ)
            lower[position], lower[position + 1] = lower[position + 1], lower[position]

            if _count_crossings(upper, lower, succ) < before:
                improved = True
            else:
                lower[position], lower[position + 1] = (
                    lower[position + 1],
                    lower[position],
                )

    return improved


def _order_layers(
    layers: Mapping[int, list[_Key]],
    pred: Mapping[_Key, list[_Key]],
    succ: Mapping[_Key, list[_Key]],
    sweeps: int,
) -> dict[int, list[_Key]]:
    """Order the nodes within each layer so that few edges cross."""
    orders = {depth: list(keys) for depth, keys in layers.items()}
    depths = sorted(orders)

    if len(depths) < 2:
        return orders

    best = {depth: list(keys) for depth, keys in orders.items()}
    fewest = _total_crossings(orders, succ)
    for _ in range(sweeps):
        _median_sweep(orders, depths[1:], pred, reference=-1)
        _transpose(orders, depths, succ)

        _median_sweep(orders, list(reversed(depths[:-1])), succ, reference=+1)
        _transpose(orders, depths, succ)

        crossings = _total_crossings(orders, succ)

        if crossings < fewest:
            fewest = crossings
            best = {depth: list(keys) for depth, keys in orders.items()}

        if fewest == 0:
            break

    return best


def _isotonic(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    """Return the weighted least-squares non-decreasing fit of ``values``.

    This pool-adjacent-violators fit moves heavier nodes least.
    """
    blocks: list[list[float]] = []
    for value, weight in zip(values, weights):
        blocks.append([value * weight, weight, 1.0])

        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            tail = blocks.pop()
            head = blocks.pop()

            blocks.append([head[0] + tail[0], head[1] + tail[1], head[2] + tail[2]])

    fitted: list[float] = []
    for total, weight, count in blocks:
        fitted.extend([total / weight] * int(count))

    return fitted


def _offsets(
    keys: Sequence[_Key], breadth: Mapping[_Key, float], gap: float
) -> list[float]:
    """Return the minimum coordinate of each key relative to the layer start."""
    offsets = [0.0]
    for previous, key in zip(keys, keys[1:]):
        step = 0.5 * breadth[previous] + gap + 0.5 * breadth[key]
        offsets.append(offsets[-1] + step)

    return offsets


def _relax(
    keys: Sequence[_Key],
    coordinate: dict[_Key, float],
    pred: Mapping[_Key, list[_Key]],
    succ: Mapping[_Key, list[_Key]],
    breadth: Mapping[_Key, float],
    weight: Mapping[_Key, float],
    gap: float,
    anchor: Mapping[_Key, float],
    centring: float,
) -> float:
    """Pull one layer towards its neighbours, keeping order and spacing.

    One coordinate-descent step on the total squared edge length: the weighted
    isotonic fit of the neighbour means.

    Args:
        anchor: Layer-centred placement of each key.
        centring: Weight of the pull towards ``anchor``, which stops layers shearing.

    Returns:
        The largest distance any node in the layer moved.
    """
    offsets = _offsets(keys, breadth, gap)
    targets = []
    weights = []
    for key, offset in zip(keys, offsets):
        anchors = [coordinate[other] for other in pred.get(key, ())]
        anchors += [coordinate[other] for other in succ.get(key, ())]

        pull = len(anchors) + centring
        centre = sum(anchors) + centring * anchor[key]

        targets.append(centre / pull - offset)
        weights.append(weight[key] * pull)

    fitted = _isotonic(targets, weights)

    shift = 0.0
    for key, value, offset in zip(keys, fitted, offsets):
        shift = max(shift, abs(coordinate[key] - (value + offset)))
        coordinate[key] = value + offset

    return shift


def _assign_breadths(
    orders: Mapping[int, list[_Key]],
    pred: Mapping[_Key, list[_Key]],
    succ: Mapping[_Key, list[_Key]],
    breadth: Mapping[_Key, float],
    weight: Mapping[_Key, float],
    gap: float,
    sweeps: int,
    centring: float,
    tolerance: float = 1e-3,
) -> dict[_Key, float]:
    """Place every key on the breadth axis, given the per-layer orderings.

    Sweeps down and up until no node moves more than ``tolerance`` or the iteration
    budget runs out. Each pass keeps the ordering and gaps valid.
    """
    anchor: dict[_Key, float] = {}
    for keys in orders.values():
        offsets = _offsets(keys, breadth, gap)
        middle = 0.5 * (offsets[0] + offsets[-1]) if offsets else 0.0

        for key, offset in zip(keys, offsets):
            anchor[key] = offset - middle

    coordinate = dict(anchor)
    depths = sorted(orders)
    schedule = list(depths) + list(reversed(depths))

    for _ in range(8 * sweeps):
        shift = 0.0
        for depth in schedule:
            moved = _relax(
                orders[depth],
                coordinate,
                pred,
                succ,
                breadth,
                weight,
                gap,
                anchor,
                centring,
            )
            shift = max(shift, moved)

        if shift < tolerance:
            break

    return coordinate


def _layer_depths(
    orders: Mapping[int, list[_Key]],
    sizes: Mapping[str, Size],
    gap: float,
) -> dict[int, float]:
    """Return the centre coordinate of each layer on the depth axis."""
    extents = {}
    for depth, keys in orders.items():
        heights = [sizes[key][1] for key in keys if isinstance(key, str)]
        extents[depth] = max(heights, default=0.0)

    centres: dict[int, float] = {}
    cursor = 0.0
    for depth in sorted(orders):
        centres[depth] = cursor + 0.5 * extents[depth]
        cursor += extents[depth] + gap

    return centres


def _layout_component(
    nodes: Sequence[str],
    edges: Sequence[Edge],
    sizes: Mapping[str, Size],
    flipped: set[Edge],
    options: _Options,
) -> Layout:
    """Lay out one weakly connected component, anchored at the origin."""
    layer = _assign_layers(nodes, edges)
    layers, pred, succ, chains = _expand(nodes, edges, layer)

    orders = _order_layers(layers, pred, succ, options.sweeps)

    breadth = {}
    weight = {}
    for keys in orders.values():
        for key in keys:
            is_node = isinstance(key, str)
            breadth[key] = sizes[key][0] if is_node else options.dummy_breadth
            weight[key] = 1.0 if is_node else options.dummy_weight

    coordinate = _assign_breadths(
        orders,
        pred,
        succ,
        breadth,
        weight,
        options.node_gap,
        options.sweeps,
        options.centring,
    )
    centres = _layer_depths(orders, sizes, options.layer_gap)

    key_depth = {key: depth for depth, keys in orders.items() for key in keys}

    origin = min(
        (coordinate[key] - 0.5 * breadth[key] for key in coordinate), default=0.0
    )

    def place(key: _Key) -> Point:
        """Map a key to its ``(breadth, depth)`` centre in local coordinates."""
        return (coordinate[key] - origin, centres[key_depth[key]])

    positions = {node: place(node) for node in nodes}
    routes = {}
    for edge, chain in chains.items():
        points = [place(key) for key in chain]
        tail, head = edge

        # A reversed back edge is laid out head-to-tail; restore its declared direction.
        if (head, tail) in flipped:
            routes[(head, tail)] = points[::-1]
        else:
            routes[edge] = points

    extent = max(
        (coordinate[key] - origin + 0.5 * breadth[key] for key in coordinate),
        default=0.0,
    )
    last = max(orders, default=0)

    depth = centres.get(last, 0.0) + 0.5 * max(
        (sizes[key][1] for key in orders.get(last, []) if isinstance(key, str)),
        default=0.0,
    )
    return Layout(positions=positions, routes=routes, breadth=extent, depth=depth)


def _pack(parts: Sequence[Layout], options: _Options) -> Layout:
    """Arrange disconnected components in shelves of a roughly square block."""
    if len(parts) == 1:
        return parts[0]

    area = sum(part.breadth * part.depth for part in parts)
    widest = max((part.breadth for part in parts), default=0.0)

    limit = max(widest, (area * options.target_aspect) ** 0.5)

    positions: dict[str, Point] = {}
    routes: dict[Edge, list[Point]] = {}

    cursor = 0.0
    shelf = 0.0
    shelf_depth = 0.0
    breadth = 0.0
    for part in parts:
        if cursor > 0.0 and cursor + part.breadth > limit:
            shelf += shelf_depth + options.layer_gap
            cursor = 0.0
            shelf_depth = 0.0

        for name, (b, d) in part.positions.items():
            positions[name] = (b + cursor, d + shelf)

        for edge, points in part.routes.items():
            routes[edge] = [(b + cursor, d + shelf) for b, d in points]

        cursor += part.breadth + options.component_gap
        shelf_depth = max(shelf_depth, part.depth)
        breadth = max(breadth, cursor - options.component_gap)

    return Layout(
        positions=positions, routes=routes, breadth=breadth, depth=shelf + shelf_depth
    )


def spring_layout(
    nodes: Sequence[str],
    parents: Mapping[str, Sequence[str]],
    sizes: Mapping[str, Size],
    *,
    iterations: int = 200,
    seed: int = 0,
) -> Layout:
    """Lay out a graph with a Fruchterman-Reingold force simulation.

    It suits dense graphs where layers stop being informative. Node sizes only set
    the length scale, so nodes can overlap, which is why :func:`layered_layout` is
    the default.

    Args:
        nodes: Node names.
        parents: Incoming neighbours of each node.
        sizes: ``(breadth, depth)`` extent of each node.
        iterations: Number of relaxation steps.
        seed: Seed of the initial random placement.

    Returns:
        Positions and straight-line edge routes.
    """
    import numpy as np

    nodes = list(nodes)

    if not nodes:
        return Layout(positions={}, routes={}, breadth=0.0, depth=0.0)

    sizes = {name: tuple(sizes.get(name, (1.0, 1.0))) for name in nodes}
    edges = _clean_edges(nodes, parents)

    index = {name: position for position, name in enumerate(nodes)}

    scale = max(max(size) for size in sizes.values())
    optimal = scale * 1.6

    span = optimal * max(1.0, len(nodes) ** 0.5)

    rng = np.random.default_rng(seed)
    points = rng.uniform(-span / 2, span / 2, size=(len(nodes), 2))

    links = np.array([[index[u], index[v]] for u, v in edges], dtype=int)
    temperature = span / 10.0

    for step in range(iterations):
        delta = points[:, None, :] - points[None, :, :]
        distance = np.linalg.norm(delta, axis=-1)

        np.fill_diagonal(distance, np.inf)
        force = (delta / distance[..., None]) * (optimal**2 / distance[..., None])
        displacement = force.sum(axis=1)

        if len(links):
            span_vec = points[links[:, 0]] - points[links[:, 1]]
            length = np.linalg.norm(span_vec, axis=-1, keepdims=True)
            length = np.maximum(length, 1e-9)

            pull = (span_vec / length) * (length**2 / optimal)
            np.add.at(displacement, links[:, 0], -pull)
            np.add.at(displacement, links[:, 1], +pull)

        norm = np.linalg.norm(displacement, axis=-1, keepdims=True)
        norm = np.maximum(norm, 1e-9)

        points += (displacement / norm) * np.minimum(norm, temperature)
        temperature *= 1.0 - (step + 1) / iterations

    points -= points.min(axis=0)
    positions = {
        name: (float(points[row, 0]), float(points[row, 1]))
        for name, row in index.items()
    }

    routes = {(u, v): [positions[u], positions[v]] for u, v in edges}
    breadth = float(points[:, 0].max()) if len(nodes) else 0.0
    depth = float(points[:, 1].max()) if len(nodes) else 0.0
    return Layout(positions=positions, routes=routes, breadth=breadth, depth=depth)
