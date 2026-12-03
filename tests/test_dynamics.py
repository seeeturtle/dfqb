import math

import pytest
import torch

from dfqb.dynamics import backstep_qbox, cumulative_matrices
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch


@pytest.mark.parametrize("depth", [0, 3])
def test_backstep_qbox_soundness(depth: int) -> None:
    torch.manual_seed(0)
    q_pos, q_vel, q_theta_deg = 500.0, 100.0, 1.5
    q_theta_rad = math.radians(q_theta_deg)

    parts = UnsafePartition.from_quanta(
        q_pos=q_pos,
        q_vel=q_vel,
        q_theta_deg=q_theta_deg,
        v_own_range=(200.0, 400.0),
        v_int_range=(100.0, 300.0),
        dtype=torch.float64,
    )

    B = 32
    part_idx = torch.randint(0, len(parts), (B,))
    advisory_seq = torch.randint(0, 5, (B, depth + 1))

    # Sample a valid point s0 inside each partition
    u_dx = torch.rand(B, dtype=torch.float64) * 2 - 1
    u_dy = torch.rand(B, dtype=torch.float64) * 2 - 1
    u_vown = torch.rand(B, dtype=torch.float64)
    u_th = torch.rand(B, dtype=torch.float64)
    u_vint = torch.rand(B, dtype=torch.float64) * 2 - 1

    v_own = (parts.q_vown[part_idx].double() + u_vown) * q_vel
    theta = (parts.q_theta[part_idx].double() + u_th) * q_theta_rad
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
        qdx = torch.floor(s_traj[..., 0] / q_pos).to(torch.int32)
        qdy = torch.floor(s_traj[..., 1] / q_pos).to(torch.int32)
        qbox = torch.stack([qdx, qdx + 1, qdy, qdy + 1], dim=-1)
    else:
        qbox = torch.empty((B, 0, 4), dtype=torch.int32)

    states = StateBatch(
        unsafe_partition=part_idx,
        advisory_seq=advisory_seq,
        qbox=qbox,
        batch_size=[B],
    )

    qbox_next = backstep_qbox(
        parts,
        states,
        q_pos=q_pos,
        q_vel=q_vel,
        q_theta_deg=q_theta_deg,
        depth=depth,
        dtype=torch.float64,
    )
    assert qbox_next.shape == (B, 4)

    # True state after depth + 1 backsteps must lie inside qbox_next * q_pos
    s_next = torch.einsum("bij,bj->bi", M_all[:, -1], s0)
    assert torch.all(s_next[:, 0] >= qbox_next[:, 0] * q_pos - 1e-9)
    assert torch.all(s_next[:, 0] <= qbox_next[:, 1] * q_pos + 1e-9)
    assert torch.all(s_next[:, 1] >= qbox_next[:, 2] * q_pos - 1e-9)
    assert torch.all(s_next[:, 1] <= qbox_next[:, 3] * q_pos + 1e-9)
