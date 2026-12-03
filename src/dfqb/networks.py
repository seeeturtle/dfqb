from pathlib import Path

import onnx
from onnx import numpy_helper
import torch
from torch import Tensor, nn

class AcasXuNet(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("input_avg", torch.zeros(1, 1, 1, 5))
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(5, 50)
        self.fc2 = nn.Linear(50, 50)
        self.fc3 = nn.Linear(50, 50)
        self.fc4 = nn.Linear(50, 50)
        self.fc5 = nn.Linear(50, 50)
        self.fc6 = nn.Linear(50, 50)
        self.fc7 = nn.Linear(50, 5)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 4:
            x = x - self.input_avg
            x = self.flatten(x)
        else:
            x = x - self.input_avg.reshape(1, 5)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.relu(self.fc4(x))
        x = self.relu(self.fc5(x))
        x = self.relu(self.fc6(x))
        return self.fc7(x)

    @classmethod
    def from_onnx(cls, path: str | Path) -> AcasXuNet:
        model = onnx.load(str(path))
        inits = {
            init.name: torch.from_numpy(numpy_helper.to_array(init).copy())
            for init in model.graph.initializer
        }

        net = cls()
        with torch.no_grad():
            net.input_avg.copy_(inits["input_AvgImg"])
            layers = [
                (net.fc1, "Operation_1_MatMul_W", "Operation_1_Add_B"),
                (net.fc2, "Operation_2_MatMul_W", "Operation_2_Add_B"),
                (net.fc3, "Operation_3_MatMul_W", "Operation_3_Add_B"),
                (net.fc4, "Operation_4_MatMul_W", "Operation_4_Add_B"),
                (net.fc5, "Operation_5_MatMul_W", "Operation_5_Add_B"),
                (net.fc6, "Operation_6_MatMul_W", "Operation_6_Add_B"),
                (net.fc7, "linear_7_MatMul_W", "linear_7_Add_B"),
            ]
            for layer, w_name, b_name in layers:
                layer.weight.copy_(inits[w_name].T)
                layer.bias.copy_(inits[b_name])
        return net