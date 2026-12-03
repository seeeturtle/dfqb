import math
from pathlib import Path

import onnx
from onnx import numpy_helper
from tensordict import TensorClass
import torch
from torch import Tensor, nn

from dfqb.dynamics import ADVISORY_TURN_UNITS
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch

ACASXU_MAX_RHO = 60760.0
INPUT_MEANS = (19791.091, 0.0, 0.0, 650.0, 600.0)
INPUT_RANGES = (60261.0, 6.28318530718, 6.28318530718, 1100.0, 1200.0)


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
    def from_onnx(cls, path: str | Path) -> "AcasXuNet":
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


class QuantizedNetworkInputTable(TensorClass):

    batch_idx: Tensor     # (M,) int64 index into the originating StateBatch
    inputs: Tensor        # (M, 5) normalized ACAS Xu inputs (rho, theta, psi, v_own, v_int)
    in_range: Tensor      # (M,) bool mask: rho <= 60760 (False -> COC directly)
    quantized_dx: Tensor  # (M,) int32 cell x index
    quantized_dy: Tensor  # (M,) int32 cell y index


def _wrap_to_pi(angle: Tensor) -> Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quantized_to_network_input(
    quantized_dx: Tensor,
    quantized_dy: Tensor,
    quantized_theta: Tensor,
    quantized_v_own: Tensor,
    quantized_v_int: Tensor,
    pos_quantum: float,
    vel_quantum: float,
    theta_quantum_deg: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Convert quantized cell indices (N,) to normalized ACAS Xu inputs (N, 5) and in_range mask (N,)."""
    theta_quantum_rad = 2.0 * math.pi / round(360.0 / theta_quantum_deg)

    dx = (quantized_dx.to(dtype) + 0.5) * pos_quantum
    dy = (quantized_dy.to(dtype) + 0.5) * pos_quantum
    theta_own = (quantized_theta.to(dtype) + 0.5) * theta_quantum_rad

    if vel_quantum > 0:
        v_own = (quantized_v_own.to(dtype) + 0.5) * vel_quantum
        v_int = (quantized_v_int.to(dtype) + 0.5) * vel_quantum
    else:
        v_own = quantized_v_own.to(dtype)
        v_int = quantized_v_int.to(dtype)

    rho = torch.hypot(dx, dy)
    theta = _wrap_to_pi(torch.atan2(dy, dx) - theta_own)
    psi = _wrap_to_pi(-theta_own)

    raw = torch.stack([rho, theta, psi, v_own, v_int], dim=-1)
    means = torch.tensor(INPUT_MEANS, dtype=dtype, device=device)
    ranges = torch.tensor(INPUT_RANGES, dtype=dtype, device=device)
    inputs = (raw - means) / ranges
    in_range = rho <= ACASXU_MAX_RHO
    return inputs, in_range


def quantized_box_to_network_input(
    partitions: UnsafePartition,
    states: StateBatch,
    quantized_box: Tensor,
    pos_quantum: float,
    vel_quantum: float,
    theta_quantum_deg: float,
    batch_size: int,
    depth: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> QuantizedNetworkInputTable:
    """Enumerate all quantized cells in quantized_box (B, 4) and build normalized ACAS Xu inputs.

    Heading is stepped backwards along states.advisory_seq[:, :depth + 1] (corresponding
    to the predecessor state produced by backstep_quantized_box at the given depth).
    """
    nx = (quantized_box[:, 1] - quantized_box[:, 0]).long()
    ny = (quantized_box[:, 3] - quantized_box[:, 2]).long()
    counts = nx * ny
    total = int(counts.sum().item())

    batch_idx = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int64, device=device), counts
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    local_idx = torch.arange(total, dtype=torch.int64, device=device) - offsets[batch_idx]

    ny_rep = ny[batch_idx]
    quantized_dx = (quantized_box[batch_idx, 0].long() + local_idx // ny_rep).to(torch.int32)
    quantized_dy = (quantized_box[batch_idx, 2].long() + local_idx % ny_rep).to(torch.int32)

    # Predecessor heading quantum after stepping back along advisory_seq[:, :depth + 1]
    idx = states.unsafe_partition.long()
    n_theta = round(360.0 / theta_quantum_deg)
    turn_units = torch.tensor(ADVISORY_TURN_UNITS, dtype=torch.int32, device=device)
    quanta_per_unit = round(1.5 / theta_quantum_deg)
    delta_theta = (
        turn_units[states.advisory_seq[:, : depth + 1].long()].sum(dim=1) * quanta_per_unit
    )
    quantized_theta_b = (partitions.quantized_theta[idx] - delta_theta) % n_theta

    inputs, in_range = quantized_to_network_input(
        quantized_dx=quantized_dx,
        quantized_dy=quantized_dy,
        quantized_theta=quantized_theta_b[batch_idx],
        quantized_v_own=partitions.quantized_v_own[idx][batch_idx],
        quantized_v_int=partitions.quantized_v_int[idx][batch_idx],
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        dtype=dtype,
        device=device,
    )

    return QuantizedNetworkInputTable(
        inputs=inputs,
        in_range=in_range,
        batch_idx=batch_idx,
        quantized_dx=quantized_dx,
        quantized_dy=quantized_dy,
        batch_size=[total],
    )
