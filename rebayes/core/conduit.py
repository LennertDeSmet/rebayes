import time
import traceback
from typing import Any, Optional, Type

import lightning as L
import torch
from torch import Tensor

from rebayes.core.quantities.base import Quantity
from rebayes.core.utils import adaptive_gradient_clipping


class Conduit(L.LightningModule):
    """Lightning module that trains a model through a loss Quantity.

    The loss quantity holds the model and the computation strategy. Logged keys are
    namespaced by split, such as ``val/loss``, and monitors must use the full name.

    Args:
        loss: The loss quantity defining the model.
        lr: Learning rate of the optimizer.
        space: Space of the loss computation, ``"nat"`` or ``"log"``.
        optimizer_cls: Optimizer class to instantiate.
        metric: Metric or metrics to log at each epoch.
        debug: Log the loss on every step.
        scheduler_cls: LR scheduler class to instantiate, such as ``CosineAnnealingLR``.
        scheduler_kwargs: Arguments for ``scheduler_cls``, excluding ``optimizer``.
        scheduler_interval: When to step the scheduler, ``"epoch"`` or ``"step"``.
        **optimizer_kwargs: Extra keyword arguments for ``optimizer_cls``.
    """

    def __init__(
        self,
        loss: Quantity,
        lr: float = 1e-3,
        space: str = "nat",
        optimizer_cls: Type[torch.optim.Optimizer] = torch.optim.AdamW,
        metric: Optional[Quantity | dict[str, Quantity]] = None,
        debug: bool = False,
        scheduler_cls: Optional[Type[torch.optim.lr_scheduler.LRScheduler]] = None,
        scheduler_kwargs: Optional[dict[str, Any]] = None,
        scheduler_interval: str = "epoch",
        **optimizer_kwargs: Any,
    ):
        super().__init__()
        self.loss = loss
        self.lr = lr

        if isinstance(metric, dict):
            self.metric = torch.nn.ModuleDict(metric)
        else:
            self.metric = metric

        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs
        self.scheduler_cls = scheduler_cls
        self.scheduler_kwargs = scheduler_kwargs or {}
        self.scheduler_interval = scheduler_interval
        self.save_hyperparameters(ignore=["loss", "metric"])
        self.start_time = None
        self.space = space
        self.debug = debug

    def forward(
        self, batch: Tensor, batch_idx: int | None = None, **kwargs: Any
    ) -> Tensor:
        return self.loss(batch, batch_idx, space=self.space, **kwargs)

    def evaluate_metrics(self, batch: Any, batch_idx: int) -> dict[str, Tensor]:
        """Evaluate every configured metric on one batch, without logging.

        Metrics are computed in nat space so that values such as accuracy stay readable.

        Args:
            batch: The batch to evaluate on, already on this module's device.
            batch_idx: Index of the batch within its dataloader.

        Returns:
            Unreduced metric values by metric name, with a single unnamed metric keyed
            ``"metric"``. Metrics returning ``None`` are omitted.
        """
        if self.metric is None:
            return {}

        metrics = self.metric

        if not isinstance(metrics, (dict, torch.nn.ModuleDict)):
            metrics = {"metric": metrics}

        self.metric = self.metric.to(self.device)

        values: dict[str, Tensor] = {}

        with torch.no_grad():
            for name, m in metrics.items():
                val = m(batch, batch_idx, space="nat")

                if val is not None:
                    values[name] = val

        return values

    def _log_metrics(self, batch: Any, batch_idx: int, prefix: str):
        try:
            values = self.evaluate_metrics(batch, batch_idx)
        except Exception as e:
            traceback.print_exc()
            print(f"Failed to log metric: {e}")

            return

        for name, val in values.items():
            val = val.float().mean() if val.dim() > 0 else val
            self.log(
                f"{prefix}/{name}",
                val.item(),
                prog_bar=True,
                on_step=False,
                on_epoch=True,
            )

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss = self.loss(batch, batch_idx, space=self.space)
        self.log("train/loss", loss, prog_bar=True, on_step=self.debug, on_epoch=True)
        self._log_metrics(batch, batch_idx, "train")

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss = self.loss(batch, batch_idx, space=self.space)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_metrics(batch, batch_idx, "val")

        return loss

    def test_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss = self.loss(batch, batch_idx, space=self.space)
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_metrics(batch, batch_idx, "test")

        return loss

    def on_train_epoch_start(self) -> None:
        self.epoch_train_time = 0.0
        self.batch_start_time = None

    def on_train_batch_start(self, batch, batch_idx) -> None:
        self.batch_start_time = time.time()

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        # Lightning skips on_train_batch_start for None batches.
        if self.batch_start_time is None:
            return

        self.epoch_train_time += time.time() - self.batch_start_time

    def on_train_epoch_end(self) -> None:
        self.log("train/epoch_time", self.epoch_train_time, prog_bar=True)

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: Optional[float],
        gradient_clip_algorithm: Optional[str],
    ) -> None:
        if gradient_clip_algorithm == "norm":
            adaptive_gradient_clipping(
                self.parameters(), clipping=gradient_clip_val or 0.3
            )
        else:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )

    def configure_optimizers(self) -> Any:
        optimizer = self.optimizer_cls(
            self.parameters(),
            lr=self.lr,
            **self.optimizer_kwargs,
        )

        if self.scheduler_cls is None:
            return optimizer

        scheduler = self.scheduler_cls(optimizer, **self.scheduler_kwargs)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.scheduler_interval,
                "frequency": 1,
            },
        }
