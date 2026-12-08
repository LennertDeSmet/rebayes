"""Tests for the matplotlib graph drawing."""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from rebayes.utils.graph_plot import _colours, _spread, draw_graph  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    """Keep figures from piling up across tests."""
    yield
    plt.close("all")


def _diamond():
    """Return a small diamond-shaped graph."""
    nodes = ["a", "b", "c", "d"]
    parents = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    return nodes, parents


def test_figure_grows_with_the_graph():
    """The canvas is derived from the drawing, not fixed in advance."""
    small = draw_graph(*_diamond())
    nodes = [f"n{i}" for i in range(40)]
    parents = {f"n{i}": ([f"n{i - 1}"] if i else []) for i in range(40)}
    large = draw_graph(nodes, parents)

    assert max(large.get_size_inches()) > max(small.get_size_inches())


def test_figure_is_capped_but_stays_positive():
    """A very large graph is scaled down rather than refused."""
    nodes = [f"n{i}" for i in range(300)]
    parents = {f"n{i}": ([f"n{i - 1}"] if i else []) for i in range(300)}
    figure = draw_graph(nodes, parents, max_size=12.0)

    assert max(figure.get_size_inches()) <= 12.0 + 1e-6
    assert min(figure.get_size_inches()) > 0.0


def test_long_labels_widen_their_node():
    """Boxes are measured to their text, so labels never spill out."""
    nodes, parents = _diamond()
    labels = {"a": "a", "b": "an_extremely_long_variable_name", "c": "c", "d": "d"}
    figure = draw_graph(nodes, parents, labels=labels)

    patches = figure.axes[0].patches
    widths = [patch.get_width() for patch in patches if hasattr(patch, "get_width")]
    assert max(widths) > min(widths)


def test_colours_follow_the_group_not_the_count():
    """A group keeps its colour when other groups disappear."""
    order = ("Categorical", "Gaussian", "Bernoulli", "Constraint")
    everything = _colours({"x": "Categorical", "y": "Constraint"}, order)
    subset = _colours({"y": "Constraint"}, order)
    assert everything["Constraint"] == subset["Constraint"]


def test_unknown_groups_get_their_own_slot():
    """A group outside the preferred order still gets a distinct colour."""
    slots = _colours({"x": "Categorical", "y": "Exotic"}, ("Categorical",))
    assert slots["Exotic"] != slots["Categorical"]


def test_spread_stays_inside_the_face():
    """Fanned edge feet never leave the box they are anchored to."""
    assert abs(_spread(1000.0, 2.0)) <= 0.5 * 2.0
    assert _spread(0.0, 2.0) == 0.0


def test_drawing_into_existing_axes_keeps_the_figure():
    """Passing axes hands figure control to the caller."""
    figure, axes = plt.subplots(figsize=(4, 3))
    returned = draw_graph(*_diamond(), ax=axes)

    assert returned is figure
    assert tuple(figure.get_size_inches()) == (4.0, 3.0)


def test_empty_graph_still_draws():
    """No variables is not an error."""
    figure = draw_graph([], {})
    assert figure.axes


def test_unknown_layout_is_rejected():
    """A wrong layout name fails loudly."""
    with pytest.raises(ValueError, match="Unknown layout"):
        draw_graph(*_diamond(), layout="banana")


def test_unknown_direction_is_rejected():
    """A wrong direction name fails loudly."""
    with pytest.raises(ValueError, match="Unknown direction"):
        draw_graph(*_diamond(), direction="sideways-ish")


def test_direction_controls_the_flow_axis():
    """Vertical and horizontal give transposed drawings."""
    nodes, parents = _diamond()
    vertical = draw_graph(nodes, parents, direction="vertical")
    horizontal = draw_graph(nodes, parents, direction="horizontal")

    tall = vertical.get_size_inches()
    wide = horizontal.get_size_inches()
    assert tall[1] / tall[0] > wide[1] / wide[0]
