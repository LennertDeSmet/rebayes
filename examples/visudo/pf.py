import einops as E
import numpy as np
import torch
from torch.nn import Module

from examples.visudo.net import LeNet5
from rebayes.families import PF


class IndependentCellsNet(Module):
    def __init__(self, grid_size: int) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.output_size = grid_size
        self.model = LeNet5(grid_size)

    def forward(self, x):
        x = x[0]
        x = E.rearrange(x, "b r c w h -> (b r c) 1 w h")
        x = self.model(x)
        x = E.rearrange(
            x,
            "(b r c) p -> b (r c p)",
            r=self.grid_size,
            c=self.grid_size,
            p=self.grid_size,
        )
        return x


class Constraints(PF):
    def __init__(self, grid_size: int):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, inputs):
        cells = inputs["cells"].long()
        cells = torch.nn.functional.one_hot(cells, num_classes=self.grid_size)

        rows = E.reduce(
            cells,
            "... (row col) value -> ... (row value)",
            "sum",
            row=self.grid_size,
            col=self.grid_size,
            value=self.grid_size,
        )
        rows = (rows == 1).float()

        cols = E.reduce(
            cells,
            "... (row col) value -> ... (col value)",
            "sum",
            row=self.grid_size,
            col=self.grid_size,
            value=self.grid_size,
        )
        cols = (cols == 1).float()

        box_size = int(np.sqrt(self.grid_size))

        boxes = E.reduce(
            cells,
            "... (box_row box_col local_row local_col) value"
            " -> ... (box_row box_col value)",
            "sum",
            box_row=box_size,
            box_col=box_size,
            local_row=box_size,
            local_col=box_size,
            value=self.grid_size,
        )
        boxes = (boxes == 1).float()

        exclusive = E.reduce(
            cells,
            "... (row col) value -> ... (row col)",
            "sum",
            row=self.grid_size,
            col=self.grid_size,
            value=self.grid_size,
        )
        exclusive = (exclusive == 1).float()

        constraints = torch.cat([rows, cols, boxes, exclusive], dim=-1)
        return constraints


class Solved(PF):
    def __init__(self, grid_size: int):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, inputs):
        constraints = inputs["constraints"]

        solved = torch.tensor(1e-12, device=constraints.device, dtype=constraints.dtype)
        solved = torch.where(constraints == 1, 0.0, torch.log(solved))
        solved = solved.sum(dim=-1)
        return solved
