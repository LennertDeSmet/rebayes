from __future__ import annotations

import inspect
import threading
from abc import abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any, Callable

import torch
from torch import Tensor
from torch.nn import Module


def _unwrap_symbol(x, space: str = "nat"):
    """Return a symbol's tensor in ``space`` with its named axes flattened to one.

    Anything else is returned unchanged.
    """
    from rebayes.formal.symbol import SymbolTensor

    if not isinstance(x, SymbolTensor):
        return x

    value = x.value(space)

    if x.names is None:
        return value

    if not x.names:
        return value.unsqueeze(-1)

    return value.flatten(-len(x.names))


_ACTIVE_PASS: ContextVar[_RelayPass | None] = ContextVar(
    "rebayes_relay_pass", default=None
)


class _RelayPass:
    """Context in which a Relay runs its PFs under its relaxation.

    Args:
        nodes: The Relay's nodes by name.
        relaxation: The Relay's relaxation, ambient for every PF call.
        computed: Names of nodes whose values this pass computed. Callers extend it.
    """

    def __init__(
        self,
        nodes: Mapping[str, DistributionFamily],
        relaxation: Any,
        computed: set[str],
    ):
        self.nodes = nodes
        self.relaxation = relaxation
        self.computed = computed

    def __enter__(self) -> _RelayPass:
        from rebayes.formal.system import relaxation_scope

        self._scope = relaxation_scope(self.relaxation)
        self._scope.__enter__()

        self._token = _ACTIVE_PASS.set(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        _ACTIVE_PASS.reset(self._token)
        self._scope.__exit__(exc_type, exc_val, exc_tb)


def _wrap_symbol_parents(inputs: dict[str, Any]) -> dict[str, Any]:
    """Wrap parent values of symbol-valued deterministic nodes as symbols."""
    active = _ACTIVE_PASS.get()

    if active is None:
        return inputs

    wrapped = dict(inputs)
    for key, value in inputs.items():
        if key == "data" or key not in active.nodes or not isinstance(value, Tensor):
            continue

        node = active.nodes[key]
        system = node.output_system

        if system is None:
            continue

        value = node._symbol_value(value)
        names = node.output_names

        if names == ():
            value = value.squeeze(-1)
        elif names:
            value = value.unflatten(-1, node.output_sizes)

        if key in active.computed:
            relaxation = active.relaxation if system.relaxable else None
            wrapped[key] = system.symbol_cls(
                value, system.algebra, node.output_space, relaxation, names
            )
        else:
            name = None if names is None else " ".join(names)
            wrapped[key] = system.symbol(value, "nat", name=name)

    return wrapped


_active_stack = threading.local()


def _get_stack() -> list:
    if not hasattr(_active_stack, "stack"):
        _active_stack.stack = []

    return _active_stack.stack


def _normalise_parents(
    parents: list | None,
    factory_name: str,
    node_name: str | None,
) -> list[str | int] | None:
    """Normalise a parents list, resolving DistributionFamily references to names."""
    if parents is None:
        return None

    out: list[str | int] = []
    for p in parents:
        if isinstance(p, str) or isinstance(p, int):
            out.append(p)
        elif isinstance(p, DistributionFamily):
            if p.name is None:
                label = f"'{node_name}'" if node_name else "(unnamed)"
                raise ValueError(
                    f"Cannot use unnamed {type(p).__name__} as a parent of "
                    f"{factory_name}{label}. Give the parent a name at "
                    f"construction: `{type(p).__name__}('parent_name', ...)`."
                )

            out.append(p.name)
        else:
            raise TypeError(
                f"parents entries must be str, int, or a named DistributionFamily; "
                f"got {type(p).__name__} (value={p!r})."
            )

    return out


def _apply_cm_registration(
    instance: "DistributionFamily",
    name: str,
    parents: list[str | int] | None,
    factory_name: str,
) -> None:
    """Register ``instance`` with the active Relay, raising if there is none."""
    stack = _get_stack()

    if not stack:
        raise RuntimeError(
            f"{factory_name}('{name}', ...) requires an active `with Relay():` "
            f"context. Either wrap this call in `with Relay() as model: ...`, "
            f"or drop the name and register imperatively: "
            f"`model.add('{name}', {factory_name}(...))`."
        )

    instance.name = name
    stack[-1].add(name, instance, parents=parents)


class PF(Module):
    """Parameterising function that maps parent values to a family's parameters.

    Override ``forward(inputs)`` to return the natural parameters. ``inputs`` holds
    one entry per parent, keyed by node name (``"parent_0"``, ``"parent_1"``, ... for
    integer parents), and a ``"data"`` entry when data is passed at runtime.
    Look values up by name. The key order is not defined.
    """

    def forward(self, inputs: dict[str, Any]) -> Tensor:
        raise NotImplementedError


class FunctionPF(PF):
    """Wrap a plain function as a ``PF``, binding ``inputs`` by parameter name.

    Each parameter name of ``fn`` must match a parent node name or ``data``.
    A function with a single parameter that matches no key instead receives the
    concatenated parent values. Any other mismatch raises immediately.
    Callables passed as ``pf=`` to a family factory are wrapped in this class.
    Use a ``PF`` subclass for stateful or learnable parameterisations.
    """

    def __init__(self, fn: Callable[..., Tensor]):
        super().__init__()
        self.fn = fn
        self.parameter_names = list(inspect.signature(fn).parameters)

    def forward(self, inputs: dict[str, Any]) -> Tensor:
        missing = [p for p in self.parameter_names if p not in inputs]

        if not missing:
            bound = {p: inputs[p] for p in self.parameter_names}
            return self.fn(**bound)

        if len(self.parameter_names) == 1:
            from rebayes.families._helpers import recursive_concat

            condition = [v for k, v in inputs.items() if k != "data"]
            return self.fn(recursive_concat(condition))

        fn_name = getattr(self.fn, "__name__", repr(self.fn))
        raise ValueError(
            f"FunctionPF({fn_name}) expects inputs named "
            f"{self.parameter_names}, but {missing} are not among the "
            f"available inputs {list(inputs)}."
        )


def _as_pf(pf: Module | Callable[..., Tensor]) -> Module:
    """Wrap a plain callable in a ``FunctionPF`` and pass modules through."""
    if isinstance(pf, Module):
        return pf

    if callable(pf):
        return FunctionPF(pf)

    return pf


class PDF(Module):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        pass

    @abstractmethod
    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        pass

    @abstractmethod
    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        pass

    def _standardize_input(self, x: Tensor, params: Tensor) -> tuple[Tensor, Tensor]:
        if x.dim() == 0:
            x = x.unsqueeze(-1)

        px = list(x.shape[:-1])
        pp = list(params.shape[:-2])

        diff = len(px) - len(pp)

        if diff > 0:
            pp = [1] * diff + pp
            params = params.view(*pp, params.shape[-2], params.shape[-1])
        elif diff < 0:
            px = [1] * abs(diff) + px
            x = x.view(*px, x.shape[-1])

        return x, params


class DistributionFamily(Module):
    def __init__(self, dim: int, trainable: bool = True):
        super().__init__()
        self.dim = dim
        self.trainable = trainable
        self.name: str | None = None
        self.deterministic: bool = False
        self.output_system = None
        self.output_space: str = "nat"
        self.output_names: tuple[str, ...] | None = None
        self.output_sizes: tuple[int, ...] = ()

    @property
    def device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            try:
                return next(self.buffers()).device
            except StopIteration:
                return torch.device("cpu")

    @abstractmethod
    def _get_params(self, *args, **kwargs) -> Tensor:
        pass

    def sample(
        self,
        num_samples: int,
        *args,
        **kwargs,
    ) -> list[Tensor | tuple[Tensor, list[Tensor]]]:
        """Return samples from the distribution with the current parameters."""
        params = self._get_params(*args, **kwargs)
        return self._sample_fn(num_samples, params)

    def log_likelihood(
        self,
        x: (
            Tensor
            | tuple[Tensor, list[Tensor]]
            | list[Tensor | tuple[Tensor, list[Tensor]]]
        ),
        *args,
        **kwargs,
    ) -> Tensor:
        """Return the log likelihood of ``x`` under the distribution."""
        params = self._get_params(*args, **kwargs)
        return self._log_likelihood_fn(x, params)

    def dist(self, *args, **kwargs) -> torch.distributions.Distribution:
        """Return the underlying ``torch.distributions.Distribution``."""
        params = self._get_params(*args, **kwargs)
        return self._get_dist(params)

    @abstractmethod
    def forward(self, *args, **kwargs) -> Tensor:
        """Return the likelihood of the data in the requested space."""
        space = kwargs.get("space", "log")

        out = self.log_likelihood(*args, **kwargs)
        out = out.exp() if space == "nat" else out

        return out

    @abstractmethod
    def generate(self, num_samples: int) -> Tensor:
        """Return samples from the distribution at test time."""
        pass

    @property
    def enumerable_domain(self) -> Tensor | None:
        """Return the finite domain of the distribution, or None if it has none."""
        return None

    @abstractmethod
    def omni_compatible(self) -> bool:
        pass


class DataFamily(DistributionFamily):
    def __init__(self, dim: int, pf: Module, trainable: bool = True):
        super().__init__(dim, trainable)
        self.pf = _as_pf(pf)

    @abstractmethod
    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        pass


class ConditionalFamily(DistributionFamily):
    def __init__(
        self,
        dim: int,
        cpf: Tensor | Module,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
    ):
        super().__init__(dim, trainable)
        self._set_cpf(cpf)
        self._set_parents(parents)

    def _set_cpf(self, cpf: Tensor | Module):
        if isinstance(cpf, Tensor):
            self.register_buffer("cpf", cpf)
            self.is_cpt = True
        else:
            self.cpf = _as_pf(cpf)
            self.is_cpt = False

    def _set_parents(self, parents: list[int] | list[str] | None):
        self.parents = parents

        if parents is not None and all(isinstance(p, int) for p in parents):
            self.parent_indices = parents
            self._parent_names = None
        elif parents is not None and all(isinstance(p, str) for p in parents):
            self.parent_indices = None
            self._parent_names = list(parents)
        else:
            self.parent_indices = None
            self._parent_names = None

    def _build_inputs_dict(
        self, condition: list[Tensor], data: Any | None = None
    ) -> dict[str, Any]:
        """Build the inputs dict for a PF call, keyed by parent name or ``parent_i``."""
        names = getattr(self, "_parent_names", None)

        if names is None or len(names) != len(condition):
            names = [f"parent_{i}" for i in range(len(condition))]

        inputs: dict[str, Any] = dict(zip(names, condition))

        if data is not None:
            inputs["data"] = data

        return _wrap_symbol_parents(inputs)

    def _call_cpf(self, inputs: dict) -> Tensor:
        """Call the PF and unwrap its output, recording its space if deterministic."""
        out = self.cpf(inputs)

        if self.deterministic:
            self._record_output(out)

        return _unwrap_symbol(out, self.output_space)

    def _symbol_value(self, value: Tensor) -> Tensor:
        """Map a stored value to the value its symbol holds."""
        return value

    def _record_output(self, out: Any) -> None:
        from rebayes.formal.symbol import SymbolTensor

        if not isinstance(out, SymbolTensor):
            self.output_space = "nat"
            self.output_names = None
            self.output_sizes = ()

            return

        self.output_space = out.space
        self.output_names = out.names

        if out.names:
            self.output_sizes = tuple(out.tensor.shape[-len(out.names) :])
        else:
            self.output_sizes = ()

    @abstractmethod
    def generate(
        self, num_samples: int, condition: list[Tensor] | None, *, data=None
    ) -> Tensor:
        pass


class Condition(DistributionFamily):
    """Placeholder for a variable whose value is supplied at evaluation time.

    It adds zero to the joint log-likelihood and cannot be sampled. ``Relay.pin``
    fills it with a ``Delta`` when a draw is wanted. A leading name, as in
    ``Condition("action_1", dim=1)``, registers it with the active ``Relay``.
    """

    def __init__(self, *args, dim: int | None = None):
        name: str | None = None

        if args and isinstance(args[0], str):
            name, *args = args

        if dim is None and args:
            dim, *args = args

        if args:
            raise TypeError(
                f"Condition() got unexpected positional argument(s): {list(args)!r}."
            )

        if dim is None:
            raise TypeError("Condition() missing required argument: 'dim'")

        super().__init__(dim=dim, trainable=False)

        if name is not None:
            _apply_cm_registration(self, name, None, "Condition")

    def _get_params(self, *args, **kwargs) -> Tensor:
        return torch.empty(0)

    def sample(self, num_samples: int, *args, **kwargs) -> Tensor:
        raise ValueError(
            "A Condition is a placeholder for a value supplied from outside, so "
            "it carries no distribution to draw from. Fill it with "
            "`Relay.pin({name: value})` to make the relay samplable, or supply "
            "it through `given_variables` instead of sampling."
        )

    def log_likelihood(self, x: Tensor, *args, **kwargs) -> Tensor:
        return torch.zeros(x.shape[:-1], device=x.device)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True
