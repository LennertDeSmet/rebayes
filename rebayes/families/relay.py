from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch import Tensor

from .base import (
    Condition,
    ConditionalFamily,
    DistributionFamily,
    _get_stack,
    _RelayPass,
)
from .delta import Delta
from .higher_order.parallel_family import Parallel
from .higher_order.recursive_family import AutoRegressive

if TYPE_CHECKING:
    from ..core.quantities.atomic import RelayQuantity
    from ..formal.relaxation import Anneal, Relaxation


__all__ = [
    "GraphNode",
    "Relay",
]


class GraphNode(ConditionalFamily):
    """Wrap a family to extract its inputs from a block-structured joint sample."""

    def __init__(
        self,
        family: DistributionFamily,
        node_name: str,
        parent_locations: list[tuple[int, slice]] | None = None,
    ):
        # Every method delegates to ``family``. The base class only needs some cpf.
        cpf = getattr(family, "cpf", nn.Identity())
        super().__init__(dim=family.dim, cpf=cpf, parents=parent_locations)

        self.family = family
        self.node_name = node_name
        self.parent_locations = parent_locations or []
        self.trainable = family.trainable

    def _get_conditioned_input(self, condition: list[Tensor] | Tensor) -> list[Tensor]:
        if not self.parent_locations:
            return []

        if isinstance(condition, list):
            parents = []
            for block_idx, s in self.parent_locations:
                if block_idx >= len(condition):
                    continue

                block_tensor = condition[block_idx]
                parents.append(block_tensor[..., s])

            return parents

        return [condition] if not isinstance(condition, list) else condition

    def sample(self, num_samples: int, **kwargs) -> Tensor:
        condition = kwargs.pop("condition", None)

        if condition is not None:
            condition = self._get_conditioned_input(condition)
            return self.family.sample(num_samples, condition, **kwargs)

        return self.family.sample(num_samples, **kwargs)

    def log_likelihood(self, x: Tensor, **kwargs) -> Tensor:
        condition = kwargs.pop("condition", None)

        if condition is not None:
            condition = self._get_conditioned_input(condition)
            return self.family.log_likelihood(x, condition, **kwargs)

        return self.family.log_likelihood(x, **kwargs)

    def dist(self, *args, **kwargs) -> torch.distributions.Distribution:
        condition = kwargs.pop("condition", None)

        if condition is not None:
            condition = self._get_conditioned_input(condition)
            return self.family.dist(condition, *args, **kwargs)

        return self.family.dist(*args, **kwargs)

    def parameters(self):
        return self.family.parameters()

    def generate(self, num_samples: int, **kwargs) -> Tensor:
        condition = kwargs.pop("condition", None)

        if condition is not None:
            condition = self._get_conditioned_input(condition)
            return self.family.generate(num_samples, condition, **kwargs)

        return self.family.generate(num_samples, **kwargs)

    def omni_compatible(self) -> bool:
        return self.family.omni_compatible()

    @property
    def enumerable_domain(self) -> Tensor | None:
        return self.family.enumerable_domain


class Relay(DistributionFamily):
    """Builder for a joint distribution over named variables, as a Bayesian network.

    Nodes are sorted topologically and independent ones form parallel blocks.
    """

    def __init__(self):
        super().__init__(dim=0)
        self._nodes = nn.ModuleDict()
        self._parents = OrderedDict()
        self._compiled_model = None
        self._relaxation = None

    def __enter__(self) -> "Relay":
        _get_stack().append(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        stack = _get_stack()

        if not stack or stack[-1] is not self:
            raise RuntimeError("Relay context exit out of order.")

        stack.pop()

    def add(
        self, name: str, family: DistributionFamily, parents: list[str] | None = None
    ):
        if name in self._nodes:
            raise ValueError(f"Node '{name}' already exists.")

        if parents is None and hasattr(family, "parents"):
            parents = family.parents

        if parents is not None:
            parents = parents.copy()

        self._nodes[name] = family
        self._parents[name] = parents or []
        self._compiled_model = None
        self._ensure_compiled()

    def factor(self, *names: str) -> "Relay":
        """Return a new Relay with the named variables.

        Unselected direct parents of selected variables become ``Condition`` slots.
        The modules are shared with ``self``, so training one updates the other.
        Accepts ``factor("x", "y")`` or ``factor(["x", "y"])``.
        """
        if len(names) == 1 and isinstance(names[0], (list, tuple, set)):
            names = tuple(names[0])

        if not names:
            raise ValueError("factor() requires at least one variable name")

        for n in names:
            if n not in self._nodes:
                raise KeyError(
                    f"Variable '{n}' not in relay; "
                    f"available: {list(self._nodes.keys())}"
                )

        self._ensure_compiled()
        selected = set(names)

        needed_conditions: set[str] = set()
        for n in names:
            for p in self._parents[n]:
                if p not in selected:
                    needed_conditions.add(p)

        sub = Relay()
        for n in self.sorted_names:
            if n in selected:
                sub.add(n, self._nodes[n], parents=list(self._parents[n]))
            elif n in needed_conditions:
                sub.add(n, Condition(dim=self._nodes[n].dim))

        sub._relaxation = self._relaxation
        return sub

    def pin(self, values: dict[str, Tensor]) -> "Relay":
        """Return a copy with the named open slots fixed to ``values`` by ``Delta``.

        Only a ``Condition`` placeholder can be pinned. Such a variable is not modelled
        here, so filling it leaves the normaliser unchanged, unlike clamping a
        modelled variable. Slots left out stay open. Modules are shared with ``self``.

        Args:
            values: One value per open slot, of that slot's width.

        Raises:
            KeyError: If a name is not a variable of this relay.
            ValueError: If ``values`` is empty, a name is modelled here instead of open,
                or a value is not the slot's width.
        """
        if not values:
            raise ValueError("pin() requires at least one value")

        for name, value in values.items():
            if name not in self._nodes:
                raise KeyError(
                    f"Variable '{name}' not in relay; "
                    f"available: {list(self._nodes.keys())}"
                )

            node = self._nodes[name]

            if not isinstance(node, Condition):
                raise ValueError(
                    f"'{name}' is modelled by this relay, not an open slot, so "
                    f"pinning it would clamp a factor rather than fill a hole. "
                    f"Take a `.factor` that leaves it open, or condition on it "
                    f"with `Conditional`, which pays for the normaliser."
                )

            if value.numel() != node.dim:
                raise ValueError(
                    f"'{name}' is {node.dim} wide but the value given has "
                    f"{value.numel()} entries."
                )

        pinned = Relay()
        for name in self.sorted_names:
            if name in values:
                value = values[name].detach().reshape(-1).float()
                pinned.add(
                    name, Delta(dim=value.numel(), pf=value.clone(), trainable=False)
                )
            else:
                pinned.add(name, self._nodes[name], parents=list(self._parents[name]))

        pinned._relaxation = self._relaxation
        return pinned

    def relax(self, relaxation: float | Relaxation) -> "Relay":
        """Return a relaxed view that shares this relay's graph, modules and parameters.

        Every PF call of the view runs under ``relaxation``, so relaxable logics work
        in log space floored at ε. Relaxing twice overwrites: ``a.relax(x).relax(y)``
        equals ``a.relax(y)``.

        Args:
            relaxation: A bare ε or a :class:`~rebayes.formal.Relaxation`.
        """
        from ..formal.relaxation import Relaxation

        if not isinstance(relaxation, Relaxation) and not 0.0 < relaxation < 1.0:
            raise ValueError(f"relaxation must lie in (0, 1), got {relaxation!r}")

        self._ensure_compiled()

        relaxed = Relay()
        for name in self.sorted_names:
            relaxed.add(name, self._nodes[name], parents=list(self._parents[name]))

        relaxed._relaxation = relaxation
        return relaxed

    def jitter(self, ratio: "float | Relaxation") -> "Relay":
        """Return a view whose relaxation is jittered around its current ε.

        Because ``relax`` overwrites, these two lines give the same view:
        ``relay.relax(Anneal(1e-2, 1e-12)).jitter(ratio=0.5)`` and
        ``relay.relax(Jitter(Anneal(1e-2, 1e-12), ratio=0.5))``.

        Args:
            ratio: Half-width of the spread, as in :class:`~rebayes.formal.Jitter`.

        Returns:
            A relaxed view drawing a fresh ε per ground literal.

        Raises:
            ValueError: If this relay is exact, since there is no ε to jitter around.
        """
        from ..formal.relaxation import Jitter

        relaxation = self.relaxation

        if relaxation is None:
            raise ValueError(
                "jitter needs a relaxation to spread around; call relax(...) "
                "first, or pass Jitter(base, ratio) to relax directly."
            )

        return self.relax(Jitter(relaxation, ratio))

    @property
    def relaxation(self) -> "float | Relaxation | None":
        """The relaxation ``relax`` set, ``None`` if exact."""
        return self._relaxation

    def schedules(self) -> list["Anneal"]:
        """Return every progress-driven schedule in this relay, deduplicated.

        A training loop can drive all of them without knowing the graph, with
        ``schedule.set_progress(epoch / total_epochs)``.
        """
        from rebayes.formal.relaxation import Anneal

        self._ensure_compiled()
        seen: set[int] = set()
        found: list[Anneal] = []
        for module in self.modules():
            if isinstance(module, Anneal) and id(module) not in seen:
                seen.add(id(module))
                found.append(module)

        return found

    def get_variables(self) -> list[str]:
        return list(self._nodes.keys())

    def get_dims(self) -> dict[str, int]:
        dims = {}
        for name, node in self._nodes.items():
            dims[name] = node.dim

        return dims

    def get_enumerable_domain(self) -> dict[str, Tensor | None]:
        domains = {}
        for name, node in self._nodes.items():
            domain = node.enumerable_domain
            domains[name] = domain.to(self.device) if domain is not None else None

        return domains

    def _compile(self):
        sorted_names = []
        visited = set()
        temp_visited = set()

        def visit(n):
            if n in temp_visited:
                raise ValueError(f"Cycle detected involving node '{n}'.")

            if n not in visited:
                temp_visited.add(n)

                for p in self._parents[n]:
                    if p not in self._nodes:
                        raise ValueError(f"Parent '{p}' for node '{n}' not found.")

                    visit(p)

                temp_visited.remove(n)
                visited.add(n)
                sorted_names.append(n)

        for name in self._nodes:
            if name not in visited:
                visit(name)

        # Roots are marginally independent, so they all go into the first block.
        roots = [name for name in sorted_names if not self._parents[name]]
        descendants = [name for name in sorted_names if self._parents[name]]

        blocks = []

        if roots:
            blocks.append(roots)

        current_block = []
        for name in descendants:
            parents = set(self._parents[name])
            can_add = True
            for member in current_block:
                if member in parents:
                    can_add = False
                    break

            if can_add:
                current_block.append(name)
            else:
                blocks.append(current_block)
                current_block = [name]

        if current_block:
            blocks.append(current_block)

        self._blocks = blocks
        self.sorted_names = [name for block in blocks for name in block]

        node_locations = {}
        self._abs_node_locations = {}
        abs_pos = 0
        for b_idx, block in enumerate(blocks):
            current_pos = 0
            for name in block:
                dim = self._nodes[name].dim
                node_locations[name] = (b_idx, slice(current_pos, current_pos + dim))
                self._abs_node_locations[name] = slice(abs_pos, abs_pos + dim)

                current_pos += dim
                abs_pos += dim

        compiled_families = []
        for block in blocks:
            block_families = []
            for name in block:
                p_locations = []
                for p_name in self._parents[name]:
                    p_locations.append(node_locations[p_name])

                node = GraphNode(self._nodes[name], name, p_locations)
                block_families.append(node)

            if len(block_families) > 1:
                compiled_families.append(Parallel(block_families))
            else:
                compiled_families.append(block_families[0])

        if len(compiled_families) > 1:
            self._compiled_model = AutoRegressive(tuple(compiled_families))
        else:
            self._compiled_model = compiled_families[0]

        self.add_module("_compiled_module", self._compiled_model)
        self.dim = sum(f.dim for f in self._nodes.values())

    def _ensure_compiled(self):
        if self._compiled_model is None:
            self._compile()

    def dict_to_tensor(self, x_dict: dict[str, Tensor]) -> Tensor:
        """Convert a dictionary of variables to a flat joint tensor."""
        tensors = []
        for name in self.sorted_names:
            if name not in x_dict:
                raise KeyError(f"Variable '{name}' missing from input dictionary.")

            tval = x_dict[name]
            expected_dim = self._nodes[name].dim

            if tval.shape[-1] != expected_dim:
                if tval.dim() == 1 and expected_dim == 1:
                    tval = tval.unsqueeze(-1)
                else:
                    raise ValueError(
                        f"Variable '{name}' has wrong dimension. "
                        f"Expected {expected_dim}, got {tval.shape[-1]}"
                    )

            tensors.append(tval)

        return torch.cat(tensors, dim=-1)

    def tensor_to_dict(self, x: Tensor) -> dict[str, Tensor]:
        """Convert a flat joint tensor to a dictionary of variables."""
        return {name: x[..., sl] for name, sl in self._abs_node_locations.items()}

    def sample(
        self, num_samples: int, as_dict: bool = False, **kwargs
    ) -> Tensor | dict[str, Tensor]:
        """Draw from every node, which requires every slot to be filled.

        Raises:
            ValueError: If any variable is still an open ``Condition``.
        """
        self._ensure_compiled()
        open_slots = [
            name for name, node in self._nodes.items() if isinstance(node, Condition)
        ]

        if open_slots:
            raise ValueError(
                f"cannot sample: {open_slots} are open Conditions, placeholders "
                f"for values supplied from outside. Fill them with "
                f"`.pin({{name: value}})`, or score this relay with "
                f"`log_likelihood` instead of sampling it."
            )

        with _RelayPass(self._nodes, self.relaxation, set(self._nodes)):
            samples = self._compiled_model.sample(num_samples, **kwargs)

        return self._report(samples, as_dict)

    def _report(self, samples: Tensor, as_dict: bool) -> Tensor | dict[str, Tensor]:
        """Return samples in nat, as a dict if asked."""
        values = self.tensor_to_dict(samples)
        converted = self._to_nat(values)

        if converted is values:
            return values if as_dict else samples

        if as_dict:
            return converted

        return self.dict_to_tensor(converted)

    def _to_nat(self, values: dict[str, Tensor]) -> dict[str, Tensor]:
        """Convert log-space values of symbol-valued deterministic nodes to nat."""
        converted = dict(values)
        for name, value in values.items():
            node = self._nodes[name]

            if (
                node.deterministic
                and node.output_system is not None
                and node.output_space == "log"
            ):
                converted[name] = value.exp()

        if all(converted[name] is values[name] for name in values):
            return values

        return converted

    def _needs_completion(self, x: dict[str, Tensor]) -> set[str]:
        """Return the absent deterministic nodes that a present node depends on.

        This is structural: no CPF runs. A leaf of the evaluated sub-graph never
        qualifies, because nothing reads it and its own factor is skipped.
        """
        children: dict[str, list[str]] = {name: [] for name in self._nodes}
        for name, parents in self._parents.items():
            for parent in parents:
                if parent in children:
                    children[parent].append(name)

        candidates = {
            name
            for name, node in self._nodes.items()
            if name not in x and getattr(node, "deterministic", False)
        }

        needed: set[str] = set()
        progress = True
        while progress:
            progress = False
            for name in candidates - needed:
                for child in children[name]:
                    if child in x or child in needed:
                        needed.add(name)
                        progress = True
                        break

        return needed

    def log_likelihood(
        self,
        x: Tensor | dict[str, Tensor],
        *,
        variables: list[str] | None = None,
        **kwargs,
    ) -> Tensor:
        """Sum the log-density of the nodes ``x`` supplies, or of ``variables``.

        Args:
            x: A value per variable. It must be ancestrally closed over the
                nodes being scored: a conditional factor needs its condition.
            variables: Nodes to score, all those present in ``x`` by default.
                Naming a subset gives the conditional, not the joint.

        Raises:
            ValueError: If a scored node is absent from ``x``, or a parent of
                one is.
        """
        if not isinstance(x, dict):
            if not any(node.deterministic for node in self._nodes.values()):
                with _RelayPass(self._nodes, self.relaxation, set()):
                    return self._compiled_model.log_likelihood(x, **kwargs)

            x = self.tensor_to_dict(x)

        unknown = [name for name in variables or () if name not in self._nodes]

        if unknown:
            raise KeyError(
                f"Variable '{unknown[0]}' not in relay; "
                f"available: {list(self._nodes.keys())}"
            )

        supplied = {name for name in x if name in self._nodes}
        scored = supplied if variables is None else set(variables)

        absent = [name for name in scored if name not in x]

        if absent:
            raise ValueError(
                f"log_likelihood was asked to score '{absent[0]}' but no value "
                f"for it was given. Supply one, or drop it from `variables`."
            )

        needed = self._needs_completion(x)
        consumers = supplied | needed
        read = {parent for name in consumers for parent in self._parents[name]}

        values = dict(x)
        computed: set[str] = set()
        log_p = torch.tensor(0.0, device=self.device)

        with _RelayPass(self._nodes, self.relaxation, computed):
            for name in self.sorted_names:
                node = self._nodes[name]
                runs = (
                    name in scored
                    or name in needed
                    or (node.deterministic and name in x and name in read)
                )

                if not runs:
                    continue

                parents = self._parents[name]
                missing = [parent for parent in parents if parent not in values]

                if missing and name in scored:
                    raise ValueError(
                        f"log_likelihood was given '{name}' but not its parent(s) "
                        f"{missing}; a conditional factor needs its condition. "
                        f"Supply them, or score '{name}' through a `.factor` that "
                        f"pins them."
                    )

                if missing:
                    continue

                condition = [values[parent] for parent in parents]
                args = (condition,) if condition else ()

                if not node.deterministic:
                    log_p = log_p + node.log_likelihood(x[name], *args, **kwargs)
                    continue

                params = node._get_params(*args, **kwargs)
                values[name] = node._sample_fn(1, params)[0]

                computed.add(name)

                if name in scored:
                    log_p = log_p + node._log_likelihood_fn(x[name], params)

        return log_p

    def dist(self, *args, **kwargs) -> list[torch.distributions.Distribution]:
        with _RelayPass(self._nodes, self.relaxation, set()):
            return self._compiled_model.dist(*args, **kwargs)

    def quantity(self, space: str = "nat") -> RelayQuantity:
        from ..core.quantities.atomic import RelayQuantity

        return RelayQuantity(self, space)

    def to_tikz(
        self,
        node_distance: float = 2.0,
        layer_distance: float = 2.0,
        node_style: str = (
            "circle, fill=black!10, minimum size=1cm, font=\\small\\sffamily"
        ),
        arrow_style: str = "-stealth, thick",
        orthogonal: bool = False,
    ) -> str:
        """Generate LaTeX/TikZ code for the graph.

        Args:
            node_distance: Horizontal distance between nodes in a block.
            layer_distance: Vertical distance between layers.
            node_style: TikZ style for nodes.
            arrow_style: TikZ style for arrows.
            orthogonal: Use orthogonal edges instead of straight lines.

        Returns:
            LaTeX code for a tikzpicture.
        """
        from ..utils.graph_layout import layered_layout

        self._ensure_compiled()
        lines = [
            "% TikZ graph generated by ReBayes Relay",
            "\\begin{tikzpicture}[",
            f"    node/.style={{{node_style}}},",
            f"    arrow/.style={{{arrow_style}}}",
            "]",
        ]

        # A unit grid, shared with `plot`, so the distances below scale slot indices.
        names = list(self._nodes.keys())
        layout = layered_layout(
            names,
            {name: list(self._parents[name]) for name in names},
            {name: (1.0, 1.0) for name in names},
            node_gap=0.0,
            layer_gap=0.0,
        )

        for name in names:
            breadth, depth = layout.positions[name]
            x = breadth * node_distance
            y = -depth * layer_distance
            lines.append(f"    \\node[node] ({name}) at ({x:.2f}, {y:.2f}) {{{name}}};")

        for name, parents in self._parents.items():
            for parent in parents:
                if orthogonal:
                    lines.append(f"    \\draw[arrow] ({parent}) |- ({name});")
                else:
                    lines.append(f"    \\draw[arrow] ({parent}) -- ({name});")

        lines.append("\\end{tikzpicture}")
        return "\n".join(lines)

    def to_html(
        self,
        filename: str,
        node_style: str = "circle, fill=black!10, minimum size=0.8cm, "
        "font=\\small\\sffamily",
        arrow_style: str = "-stealth, thick",
        orthogonal: bool = True,
        **kwargs,
    ) -> None:
        """Write a standalone HTML file that renders the graph with TikZJax.

        Args:
            filename: Path of the HTML file to create.
            node_style: TikZ style for nodes.
            arrow_style: TikZ style for arrows.
            orthogonal: Use orthogonal edges.
            **kwargs: Passed on to :meth:`to_tikz`.
        """
        tikz_code = self.to_tikz(
            node_style=node_style,
            arrow_style=arrow_style,
            orthogonal=orthogonal,
            **kwargs,
        )

        html_content = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" type="text/css" href="https://tikzjax.com/v1/tikzjax.css">
  <script src="https://tikzjax.com/v1/tikzjax.js"></script>
  <style>
    body {{ 
        background-color: white; 
        margin: 50px; 
        display: flex; 
        justify-content: center; 
        align-items: center; 
        min-height: 90vh; 
    }}
  </style>
</head>
<body>
  <script type="text/tikz">
{tikz_code}
  </script>
</body>
</html>
"""

        with open(filename, "w") as f:
            f.write(html_content)

        print(f"HTML visualization saved to {filename}")

    def to_mermaid(self) -> str:
        """Return a Mermaid.js diagram definition of the graph."""
        self._ensure_compiled()
        lines = ["graph TD"]
        for name, parents in self._parents.items():
            if not parents:
                lines.append(f"    {name}")

            for parent in parents:
                lines.append(f"    {parent} --> {name}")

        return "\n".join(lines)

    def to_dot(self) -> str:
        """Return a Graphviz DOT definition of the graph."""
        self._ensure_compiled()
        lines = ["digraph Relay {", '    node [shape=circle, fontname="Arial"];']
        for name, parents in self._parents.items():
            lines.append(f'    "{name}";')

            for parent in parents:
                lines.append(f'    "{parent}" -> "{name}";')

        lines.append("}")
        return "\n".join(lines)

    def node_kind(self, name: str) -> str:
        """Return the family name of variable ``name`` as shown in a plot.

        Raises:
            KeyError: If ``name`` is not a variable of this relay.
        """
        from .constraint import _ConstraintPF

        if name not in self._nodes:
            raise KeyError(
                f"Variable '{name}' not in relay; available: {list(self._nodes)}"
            )

        node = self._nodes[name]

        if isinstance(getattr(node, "cpf", None), _ConstraintPF):
            return "Constraint"

        if isinstance(node, Condition):
            return "Condition"

        kind = type(node).__name__.lstrip("_")
        for prefix in ("Conditional", "Data"):
            kind = kind.removeprefix(prefix)

        return kind or type(node).__name__

    # A fixed colour order keeps a factor's colours equal to those of the whole relay.
    _KIND_ORDER = (
        "Categorical",
        "Gaussian",
        "Bernoulli",
        "Constraint",
        "Beta",
        "Delta",
        "Uniform",
        "Condition",
    )

    def plot(
        self,
        filename: str | None = None,
        *,
        layout: str = "layered",
        direction: str = "auto",
        figsize: tuple[float, float] | None = None,
        font_size: float | None = None,
        show_kinds: bool = True,
        title: str | None = None,
        ax: Any | None = None,
        dpi: int = 200,
        show: bool | None = None,
        **kwargs,
    ):
        """Draw the graph of this relay and return the figure.

        The figure sizes itself to the layout. Colour encodes the distribution family,
        and each node also names its family.

        Args:
            filename: Save the figure here if given.
            layout: ``"layered"`` or ``"spring"``.
            direction: ``"auto"``, ``"vertical"`` or ``"horizontal"``.
            figsize: Figure size in inches. Derived from the layout when omitted.
            font_size: Label size in points. Derived when omitted.
            show_kinds: Write each variable's family and dimension under its name.
            title: Caption for the figure.
            ax: Draw into existing axes instead of a new figure.
            dpi: Resolution of the figure.
            show: Call ``plt.show()``. On by default without ``filename`` and ``ax``.
            **kwargs: Passed on to :func:`rebayes.utils.graph_plot.draw_graph`.

        Raises:
            ImportError: If matplotlib is not installed.
        """
        from ..utils.graph_plot import draw_graph

        self._ensure_compiled()

        names = list(self._nodes.keys())
        kinds = {name: self.node_kind(name) for name in names}

        details = {}
        if show_kinds:
            for name in names:
                dim = self._nodes[name].dim
                details[name] = f"{kinds[name]} · {dim}" if dim != 1 else kinds[name]

        figure = draw_graph(
            names,
            {name: list(self._parents[name]) for name in names},
            details=details,
            groups=kinds,
            group_order=self._KIND_ORDER,
            muted=[name for name in names if kinds[name] == "Condition"],
            title=title,
            layout=layout,
            direction=direction,
            figsize=figsize,
            font_size=font_size,
            dpi=dpi,
            ax=ax,
            **kwargs,
        )

        if filename:
            figure.savefig(
                filename, bbox_inches="tight", facecolor=figure.get_facecolor()
            )

        if show if show is not None else (filename is None and ax is None):
            import matplotlib.pyplot as plt

            plt.show()

        return figure

    def propagate(
        self,
        given_variables: dict[str, Tensor],
        data=None,
    ) -> dict[str, Tensor]:
        """Forward-sample every variable absent from ``given_variables``, topologically.

        Nodes whose parents are unresolved are skipped.

        Args:
            given_variables: Fixed upstream assignments, such as ``{"x": x}``.
            data: Passed to conditional families that need an observation.

        Returns:
            A shallow copy of ``given_variables`` plus the propagated variables.
        """
        result = {k: v for k, v in given_variables.items()}
        computed: set[str] = set()

        with _RelayPass(self._nodes, self.relaxation, computed):
            for name in self.sorted_names:
                if name in result:
                    continue

                parents = self._parents[name]

                if not parents or not all(p in result for p in parents):
                    continue

                node = self._nodes[name]
                parent_values = [result[p] for p in parents]

                kwargs = {"data": data} if data is not None else {}
                s = node.sample(1, condition=parent_values, **kwargs)
                result[name] = s.squeeze(0)
                computed.add(name)

        converted = self._to_nat({name: result[name] for name in computed})
        return result | converted

    def generate(
        self, num_samples: int, as_dict: bool = False, **kwargs
    ) -> Tensor | dict[str, Tensor]:
        conditional = [n for n in self.sorted_names if self._parents[n]]

        if conditional:
            raise NotImplementedError(
                f"Relay.generate is not implemented for conditional nodes "
                f"(first: {conditional[0]!r}); use Relay.sample instead."
            )

        with _RelayPass(self._nodes, self.relaxation, set(self._nodes)):
            samples = self._compiled_model.generate(num_samples, **kwargs)

        return self._report(samples, as_dict)

    def omni_compatible(self) -> bool:
        return all(f.omni_compatible() for f in self._nodes.values())
