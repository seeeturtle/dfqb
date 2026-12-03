import math

import pytest
import torch

from dfqb.dynamics import (
    backstep_quantized_box,
    cumulative_matrices,
    quantized_box_rho_min,
)
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch


@pytest.mark.parametrize("depth", [0, 3])
def test_backstep_quantized_box_soundness(depth: int) -> None:
    torch.manual_seed(0)
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    theta_quantum_rad = math.radians(theta_quantum_deg)

    parts = UnsafePartition.from_quanta(
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        v_own_range=(200.0, 400.0),
        v_int_range=(100.0, 300.0),
        dtype=torch.float64,
    )

    B = 32
    part_idx = torch.randint(0, len(parts), (B,))
    advisory_seq = torch.randint(0, 5, (B, depth + 1))

    u_dx = torch.rand(B, dtype=torch.float64) * 2 - 1
    u_dy = torch.rand(B, dtype=torch.float64) * 2 - 1
    u_vown = torch.rand(B, dtype=torch.float64)
    u_th = torch.rand(B, dtype=torch.float64)
    u_vint = torch.rand(B, dtype=torch.float64) * 2 - 1

    v_own = (parts.quantized_v_own[part_idx].double() + u_vown) * vel_quantum
    theta = (parts.quantized_theta[part_idx].double() + u_th) * theta_quantum_rad
    s0 = torch.stack(
        [
            parts.x0[part_idx, 0] + u_dx * parts.eps[part_idx, 0],
            parts.x0[part_idx, 1] + u_dy * parts.eps[part_idx, 1],
            v_own * torch.cos(theta),
            v_own * torch.sin(theta),
            parts.x0[part_idx, 4] + u_vint * parts.eps[part_idx, 4],
        ],
        dim=-1,
    )

    M_all = cumulative_matrices(
        advisory_seq, batch_size=B, length=depth + 1, dt=-1.0, dtype=torch.float64
    )
    if depth > 0:
        s_traj = torch.einsum("btij,bj->bti", M_all[:, :depth], s0)
        quantized_dx = torch.floor(s_traj[..., 0] / pos_quantum).to(torch.int32)
        quantized_dy = torch.floor(s_traj[..., 1] / pos_quantum).to(torch.int32)
        quantized_box = torch.stack(
            [quantized_dx, quantized_dx + 1, quantized_dy, quantized_dy + 1], dim=-1
        )
    else:
        quantized_box = torch.empty((B, 0, 4), dtype=torch.int32)

    states = StateBatch(
        unsafe_partition=part_idx,
        advisory_seq=advisory_seq,
        quantized_box=quantized_box,
        batch_size=[B],
    )

    next_quantized_box = backstep_quantized_box(
        parts,
        states,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        depth=depth,
        dtype=torch.float64,
    )
    assert next_quantized_box.shape == (B, 4)

    s_next = torch.einsum("bij,bj->bi", M_all[:, -1], s0)
    assert torch.all(s_next[:, 0] >= next_quantized_box[:, 0] * pos_quantum - 1e-9)
    assert torch.all(s_next[:, 0] <= next_quantized_box[:, 1] * pos_quantum + 1e-9)
    assert torch.all(s_next[:, 1] >= next_quantized_box[:, 2] * pos_quantum - 1e-9)
    assert torch.all(s_next[:, 1] <= next_quantized_box[:, 3] * pos_quantum + 1e-9)


def test_quantized_box_rho_min() -> None:
    pos_quantum = 500.0
    boxes = torch.tensor(
        [
            [3, 5, 4, 6],      # 1st quadrant -> (3, 4) -> 5 * 500
            [-5, -3, -6, -4],  # 3rd quadrant -> (-3, -4) -> 5 * 500
            [-2, 3, 4, 5],     # straddles x=0 -> (0, 4) -> 4 * 500
            [-2, 3, -1, 2],    # contains origin -> 0
        ],
        dtype=torch.int32,
    )
    rho_min = quantized_box_rho_min(boxes, pos_quantum=pos_quantum, dtype=torch.float64)
    expected = torch.tensor([2500.0, 2500.0, 2000.0, 0.0], dtype=torch.float64)
    assert torch.allclose(rho_min, expected)
