# rebayes

rebayes is a PyTorch library for probabilistic inference over formal systems.
A model is a `Relay`: a directed graph of random variables whose distributions
can be parameterised by neural networks and whose deterministic nodes can be
logical or arithmetic constraints. Queries are `Quantity` objects (marginals,
conditionals, expectations, KL divergences, ELBOs) that are evaluated with a
choice of semiring and inference strategy, exact or approximate, and that can be
trained end to end with PyTorch Lightning.

## Installation

rebayes requires Python 3.12 or later. We recommend
[uv](https://docs.astral.sh/uv/getting-started/installation/).

To use rebayes in your own project:

```bash
uv add rebayes
```

or, with pip:

```bash
pip install rebayes
```

To work on rebayes or run the examples in the exact environment we tested with:

```bash
git clone https://github.com/LennertDeSmet/rebayes
cd rebayes
uv sync --all-extras
uv run pytest
```

## Example: N-queens

Place four queens on a 4×4 board so that no two attack each other. The board is
a single Bernoulli variable with one dimension per cell, every row, column and
diagonal rule is a `Constraint`, and `solved` is their conjunction. Conditioning
on `solved` and asking for the two most probable boards returns both solutions,
each with posterior probability one half.

```python
import einops as E
import torch

from rebayes.core.quantities import Conditional, RelayQuantity, TopK
from rebayes.core.strategies import Analytic
from rebayes.families import PF, Bernoulli, Constraint, Relay
from rebayes.formal import Booleans, FOLTensor

N = 4


class Count(PF):
    """Count the queens in each group of cells and check the bound."""

    def __init__(self, masks, exactly):
        super().__init__()
        self.register_buffer("masks", masks)
        self.exactly = exactly

    def forward(self, inputs):
        counts = E.einsum(inputs["queens"], self.masks, "... i, g i -> ... g")
        holds = counts == 1 if self.exactly else counts <= 1
        return Booleans.symbol(holds, name="group")


class Solved(PF):
    """Hold when every group constraint holds."""

    def forward(self, inputs):
        groups = []
        for key in inputs:
            group = Booleans.symbol(inputs[key])
            group = group.forall("group")
            groups.append(group)
        return FOLTensor.conjunction(groups)


cells = torch.arange(N * N)
rows = (cells // N == torch.arange(N)[:, None]).float()
columns = (cells % N == torch.arange(N)[:, None]).float()
diagonals = torch.arange(2 * N - 1)[:, None]
main = (cells // N - cells % N + N - 1 == diagonals).float()
anti = (cells // N + cells % N == diagonals).float()

with Relay() as model:
    Bernoulli("queens", dim=N * N, trainable=False)
    Constraint("rows", Count(rows, True), dim=N, parents=["queens"])
    Constraint("columns", Count(columns, True), dim=N, parents=["queens"])
    Constraint("main", Count(main, False), dim=2 * N - 1, parents=["queens"])
    Constraint("anti", Count(anti, False), dim=2 * N - 1, parents=["queens"])
    Constraint("solved", Solved(), dim=1, parents=["rows", "columns", "main", "anti"])

posterior = RelayQuantity(model)
posterior = Conditional(posterior, {"solved": 1.0}, Analytic())

solutions = TopK(posterior, ..., Analytic(), k=2)
solutions = solutions()

for board in solutions.witness["queens"]:
    print(board.view(N, N))
print(solutions.weight.exp())
```

## More examples

The [examples](https://github.com/LennertDeSmet/rebayes/tree/v0.2.5.post1/examples/) folder covers the rest of the library:

| Example | Shows |
|---|---|
| [n_queens.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/n_queens.py) | The full N-queens model: exact and Monte Carlo marginals, conditionals, top-k |
| [vi_n_queens.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/vi_n_queens.py) | Variational inference with a relaxed model, trained through a `Conduit` |
| [burglary.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/burglary.py) | Pearl's burglary network, written with Boolean constraints and as a plain Bayesian network |
| [asia.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/asia.py) | The Asia network with a deterministic logical node |
| [sudoku.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/sudoku.py) | Sudoku as a constrained model over cell–value variables |
| [mmap.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/mmap.py), [mmap_cm.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/mmap_cm.py) | Marginal MAP with the max-product semiring |
| [vi.py](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/vi.py) | A minimal variational inference loop |
| [visudo/](https://github.com/LennertDeSmet/rebayes/tree/v0.2.5.post1/examples/visudo/) | Visual sudoku: neural perception with logical constraints |
| [cancer.ipynb](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/cancer.ipynb) | Inference in a mixed discrete–continuous model |
| [iris.ipynb](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/iris.ipynb), [titanic.ipynb](https://github.com/LennertDeSmet/rebayes/blob/v0.2.5.post1/examples/titanic.ipynb) | Learning model parameters from data |

Run any script with `uv run python examples/<name>.py`. The notebooks need the
`examples` extra, which `uv sync --all-extras` installs.

## Citation

If you use rebayes in your work, please cite:

> Lennert De Smet. [Approximate Bayesian inference with exchangeable
> distributions for neurosymbolic AI](https://lennertdesmet.github.io/assets/papers/neurips2026.pdf).
> In *Advances in Neural Information Processing Systems*, 2026.

```bibtex
@inproceedings{de2026approximate,
  title={Approximate Bayesian inference with exchangeable distributions for neurosymbolic AI},
  author={De Smet, Lennert},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License

rebayes is released under the [Apache License 2.0](https://github.com/LennertDeSmet/rebayes/blob/main/LICENSE).
