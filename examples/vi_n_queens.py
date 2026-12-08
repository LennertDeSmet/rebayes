"""Variational inference on N-Queens.

Trains a variational proposal q(queens) towards the posterior
P(queens | solved=1) by minimising the negative evidence lower bound

    NELBO(q) = KL(q ‖ p(queens)) − E_q[log p(solved=1 | queens)].

Three things this example showcases:

1. **Both faces of the ELBO.** The direct ``NELBO(...)`` quantity and its
   explicit decomposition ``KL - Expectation`` are built side by side and
   asserted to be the *same number* — the primitive is packaging, not new
   math.
2. **Relaxation as an endofunctor.** ``model.relax(eps)`` is a view of the
   same model — same graph, same parameters — whose Boolean constraint
   logic is floored at ε. Soft truth degrees propagate through the
   constraint graph, so observing just ``solved=1`` charges a sample
   log ε per violated row/column/diagonal automatically: graded credit a
   score-function estimator can climb, where the exact model's
   all-or-nothing reward leaves RLOO's advantage flat. One model
   definition, ε written once; evaluation uses the exact model.
3. **Training through Conduit.** The loss is a Quantity, so training is
   ``Conduit(loss, metric=...)`` + a Lightning ``Trainer`` — the same
   pattern as any rebayes model (see ``examples/visudo/run.py``); no
   hand-rolled optimisation loop. The model is data-free, so the loader
   yields dummy batches, one per optimisation step.

Run:
    uv run python examples/vi_n_queens.py
"""

from __future__ import annotations

import torch
from lightning.pytorch import Trainer, seed_everything
from n_queens import N, build_model
from torch.utils.data import DataLoader, Dataset

from rebayes.core import Conduit
from rebayes.core.quantities import (
    KL,
    NELBO,
    Evaluation,
    Expectation,
    Quantity,
    RelayQuantity,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Relay

NUM_SAMPLES = 256
NUM_STEPS = 1000
LEARNING_RATE = 0.02
RELAXATION = 1e-2

CONSTRAINTS = ["rows", "columns", "main", "anti", "solved"]
OBSERVED = {"solved": 1.0}


class NullDataset(Dataset):
    """The model is data-free: one dummy batch per optimisation step.

    (Lightning silently skips ``None`` batches, so the batch must be a
    real tensor; every quantity in the loss simply ignores it.)
    """

    def __len__(self) -> int:
        return NUM_STEPS

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.zeros(1)


def satisfaction_quantity(
    proposal: Relay, model_exact: Relay, num_samples: int
) -> Quantity:
    """P_q(solved=1) under the exact model — the canonical quality metric."""
    likelihood = model_exact.factor(CONSTRAINTS)
    query = RelayQuantity(likelihood)
    query = Evaluation(query, {"solved": 1.0})
    strategy = MC(
        num_samples=num_samples, proposal=proposal, gradient_estimator="pathwise"
    )
    return Expectation(proposal, query, strategy)


def main() -> None:
    seed_everything(42)

    model_exact = build_model()
    model_train = model_exact.relax(RELAXATION)

    with Relay() as proposal:
        Bernoulli("queens", dim=N * N)

    mc = MC(num_samples=NUM_SAMPLES, proposal=proposal, gradient_estimator="rloo")
    analytic = Analytic()

    # --- The direct form: NELBO as a loss mirroring MLE. -----------------
    loss = NELBO(proposal, model_train, OBSERVED, mc, kl_strategy=analytic)

    torch.manual_seed(0)
    direct = loss()

    # --- The decomposed form: the same objective, written out. ------------
    prior = model_train.factor("queens")
    likelihood = model_train.factor(CONSTRAINTS)

    expected_ll = likelihood.quantity("log")
    expected_ll = Evaluation(expected_ll, OBSERVED)
    expected_ll = Expectation(proposal, expected_ll, mc)

    kl = KL(proposal, prior, analytic)

    torch.manual_seed(0)
    decomposed = kl(space="nat") - expected_ll(space="nat")

    print(f"NELBO direct     = {direct.item():.4f}")
    print(f"NELBO decomposed = {decomposed.item():.4f}   (KL - E_q[log L])")
    assert torch.isclose(direct, decomposed), "the two forms are one objective"

    # --- Training: Conduit wraps the loss, Lightning runs it. -------------
    satisfaction = satisfaction_quantity(proposal, model_exact, num_samples=4096)
    before = satisfaction(space="nat").item()
    print(f"\nP_q(solved=1) before training = {before:.2e}")

    conduit = Conduit(
        loss,
        lr=LEARNING_RATE,
        optimizer_cls=torch.optim.Adam,
        metric={"satisfaction": satisfaction},
    )
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
    )
    loader = DataLoader(NullDataset(), batch_size=1)
    trainer.fit(conduit, train_dataloaders=loader)

    after = satisfaction(space="nat").item()
    print(f"\nP_q(solved=1) after training  = {after:.4f}")
    assert after > 0.5, "variational posterior should concentrate on solutions"

    # Show the proposal's favourite board.
    board = proposal.sample(1, as_dict=True)["queens"].squeeze()
    print("\nA sample from the trained q:")
    for row in board.view(N, N).tolist():
        print(" ".join("Q" if c > 0.5 else "." for c in row))


if __name__ == "__main__":
    main()
