"""Tests for the layered graph layout."""

from __future__ import annotations

import pytest

from rebayes.utils.graph_layout import (
    _assign_layers,
    _break_cycles,
    _clean_edges,
    _components,
    _isotonic,
    layered_layout,
    spring_layout,
)

UNIT = (1.0, 0.5)


def _sizes(nodes):
    """Give every node the same box, so gaps are easy to assert on."""
    return {name: UNIT for name in nodes}


def _chain(length):
    """Return a straight chain of *length* nodes."""
    nodes = [f"n{i}" for i in range(length)]
    parents = {f"n{i}": ([f"n{i - 1}"] if i else []) for i in range(length)}
    return nodes, parents


def _layer_of(nodes, parents):
    """Return the layer index of each node."""
    edges, _ = _break_cycles(nodes, _clean_edges(nodes, parents))
    return _assign_layers(nodes, edges)


def test_isotonic_matches_known_fit():
    """Pool adjacent violators against a hand-computed answer."""
    fitted = _isotonic([3.0, 1.0, 5.0], [1.0, 1.0, 1.0])
    assert fitted == pytest.approx([2.0, 2.0, 5.0])


def test_isotonic_respects_weights():
    """A heavy point drags the pooled value towards itself."""
    fitted = _isotonic([3.0, 1.0], [3.0, 1.0])
    assert fitted == pytest.approx([2.5, 2.5])


def test_every_edge_points_to_a_later_layer():
    """Layer assignment must respect the direction of every edge."""
    nodes = ["a", "b", "c", "d"]
    parents = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    layer = _layer_of(nodes, parents)
    for child, ancestors in parents.items():
        for parent in ancestors:
            assert layer[parent] < layer[child]


def test_parentless_node_sits_just_above_its_child():
    """A root is pulled down to its child rather than stranded at the top."""
    nodes, parents = _chain(6)
    nodes.append("late")
    parents["late"] = []
    parents["n5"].append("late")

    layer = _layer_of(nodes, parents)
    assert layer["late"] == layer["n5"] - 1


def test_nodes_in_a_layer_never_overlap():
    """Nodes sharing a layer keep at least the requested gap between them."""
    nodes = [f"s{i}" for i in range(7)] + ["sink"]
    parents = {f"s{i}": [] for i in range(7)}
    parents["sink"] = [f"s{i}" for i in range(7)]

    layout = layered_layout(nodes, parents, _sizes(nodes), node_gap=0.4)
    depths = {}
    for name, (breadth, depth) in layout.positions.items():
        depths.setdefault(round(depth, 6), []).append(breadth)
    for row in depths.values():
        row.sort()
        for left, right in zip(row, row[1:]):
            assert right - left >= UNIT[0] + 0.4 - 1e-6


def test_a_chain_is_drawn_straight():
    """A repetitive graph must not shear into a diagonal."""
    nodes, parents = _chain(12)
    layout = layered_layout(nodes, parents, _sizes(nodes))
    breadths = [layout.positions[name][0] for name in nodes]
    assert max(breadths) - min(breadths) < 1e-6


def test_a_long_edge_gets_one_waypoint_per_layer_crossed():
    """Edges spanning several layers are routed, not drawn through nodes."""
    nodes, parents = _chain(5)
    parents["n4"].append("n0")

    layout = layered_layout(nodes, parents, _sizes(nodes))
    route = layout.routes[("n0", "n4")]
    layer = _layer_of(nodes, parents)
    assert len(route) == layer["n4"] - layer["n0"] + 1


def _overlapping_pair(layout, sizes):
    """Return two nodes whose boxes overlap, or None if the drawing is clean."""
    names = list(layout.positions)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            breadth_a, depth_a = layout.positions[first]
            breadth_b, depth_b = layout.positions[second]
            breadth_gap = abs(breadth_a - breadth_b) - 0.5 * (
                sizes[first][0] + sizes[second][0]
            )
            depth_gap = abs(depth_a - depth_b) - 0.5 * (
                sizes[first][1] + sizes[second][1]
            )
            if breadth_gap < -1e-6 and depth_gap < -1e-6:
                return (first, second)
    return None


def test_components_are_packed_without_overlapping():
    """Disconnected pieces get their own space on the canvas."""
    nodes = ["a", "b", "c", "d"]
    parents = {"a": [], "b": ["a"], "c": [], "d": ["c"]}

    assert len(_components(nodes, _clean_edges(nodes, parents))) == 2
    layout = layered_layout(nodes, parents, _sizes(nodes))
    assert _overlapping_pair(layout, _sizes(nodes)) is None


def test_no_two_nodes_overlap_in_a_dense_graph():
    """The whole drawing stays free of collisions, not just single layers."""
    nodes = [f"l{layer}u{unit}" for layer in range(4) for unit in range(5)]
    parents = {}
    for layer in range(4):
        for unit in range(5):
            below = [f"l{layer - 1}u{other}" for other in range(5)] if layer else []
            parents[f"l{layer}u{unit}"] = below

    layout = layered_layout(nodes, parents, _sizes(nodes))
    assert _overlapping_pair(layout, _sizes(nodes)) is None


def test_a_cycle_is_broken_instead_of_hanging():
    """A cyclic graph still lays out, with every edge kept."""
    nodes = ["a", "b", "c"]
    parents = {"a": ["c"], "b": ["a"], "c": ["b"]}

    layout = layered_layout(nodes, parents, _sizes(nodes))
    assert set(layout.routes) == {("c", "a"), ("a", "b"), ("b", "c")}
    assert len(layout.positions) == 3


def test_a_route_runs_from_its_parent_to_its_child():
    """A reversed back edge is still drawn pointing the declared way."""
    nodes = ["a", "b"]
    parents = {"a": ["b"], "b": ["a"]}

    layout = layered_layout(nodes, parents, _sizes(nodes))
    for (tail, head), points in layout.routes.items():
        assert points[0] == layout.positions[tail]
        assert points[-1] == layout.positions[head]


def test_self_loops_and_unknown_parents_are_ignored():
    """A malformed graph is drawn rather than raising."""
    nodes = ["a", "b"]
    parents = {"a": ["a"], "b": ["a", "ghost", "a"]}

    layout = layered_layout(nodes, parents, _sizes(nodes))
    assert set(layout.routes) == {("a", "b")}


def test_empty_graph_gives_an_empty_layout():
    """Zero nodes is a valid graph."""
    layout = layered_layout([], {}, {})
    assert layout.positions == {}
    assert (layout.breadth, layout.depth) == (0.0, 0.0)


def test_spring_layout_is_deterministic():
    """The same seed gives the same drawing."""
    nodes, parents = _chain(6)
    first = spring_layout(nodes, parents, _sizes(nodes), iterations=30, seed=3)
    second = spring_layout(nodes, parents, _sizes(nodes), iterations=30, seed=3)
    assert first.positions == second.positions
