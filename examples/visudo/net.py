import torch
from torch import Tensor
from torch.nn import Module


class LeNetEmbedding(Module):
    def __init__(self, grid_size: int) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.model = torch.nn.Sequential()
        self.model.add_module("conv1", torch.nn.Conv2d(1, 6, 5))
        self.model.add_module("relu1", torch.nn.ReLU())
        self.model.add_module("pool1", torch.nn.MaxPool2d(2, 2))
        self.model.add_module("conv2", torch.nn.Conv2d(6, 16, 5))
        self.model.add_module("relu2", torch.nn.ReLU())
        self.model.add_module("pool2", torch.nn.MaxPool2d(2, 2))
        self.model.add_module("flatten", torch.nn.Flatten())

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class LeNetHead(Module):
    def __init__(
        self,
        grid_size: int,
        linear_in: int,
        output_size: int = None,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.output_size = output_size if output_size is not None else grid_size

        self.head = torch.nn.Sequential()
        self.head.add_module("linear", torch.nn.Linear(linear_in, 120))
        self.head.add_module("relu3", torch.nn.ReLU())
        self.head.add_module("linear2", torch.nn.Linear(120, 84))
        self.head.add_module("relu4", torch.nn.ReLU())
        self.head.add_module("linear3", torch.nn.Linear(84, self.output_size))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(x)


class LeNet5(Module):
    def __init__(self, grid_size: int, output_size: int = None) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.output_size = output_size if output_size is not None else grid_size
        linear_in = 256
        self.model = LeNetEmbedding(grid_size)
        self.head = LeNetHead(grid_size, linear_in, output_size)

    def forward(self, x: Tensor) -> Tensor:
        out = self.model(x)
        out = self.head(out)
        return torch.nn.functional.log_softmax(out, dim=-1)
