import math

import torch

from dfqb.dual import DualObjective
from dfqb.dynamics import ADVISORY_TURN_RATES_DEG, cumulative_matrices, step_matrices
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch


def test_5d_dynamics_matches_6d_dubins() -> None:
    W5 = step_matrices(dt=-1.0, dtype=torch.float64)

    for cmd, rate_deg in enumerate(ADVISORY_TURN_RATES_DEG):
        c = math.radians(rate_deg)
        A6 = torch.tensor(
            [
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, -c, 0, 0],
                [0, 0, c, 0, 0, 0],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.float64,
        )
        W6 = torch.linalg.matrix_exp(-A6)

        # Random 6D state [x_own, y_own, vx_own, vy_own, x_int, vx_int]
        s6 = torch.tensor([120.0, -45.0, 210.0, -85.0, 30.0, 400.0], dtype=torch.float64)
        s6_prev = W6 @ s6
        expected_s5 = torch.tensor(
            [
                s6_prev[4] - s6_prev[0],
                -s6_prev[1],
                s6_prev[2],
                s6_prev[3],
                s6_prev[5],
            ],
            dtype=torch.float64,
        )

        s5 = torch.tensor(
            [s6[4] - s6[0], -s6[1], s6[2], s6[3], s6[5]], dtype=torch.float64
        )
        actual_s5 = W5[cmd] @ s5
        assert torch.allclose(actual_s5, expected_s5, atol=1e-10)


def test_dual_objective_weak_duality() -> None:
    torch.manual_seed(0)
    q_pos = 500.0
    parts = UnsafePartition.from_quanta(
        q_pos=q_pos,
        q_vel=100.0,
        q_theta_deg=15.0,
        v_own_range=(200.0, 400.0),
        v_int_range=(100.0, 300.0),
        dtype=torch.float64,
    )

    B, T = 16, 3
    part_idx = torch.randint(0, len(parts), (B,))
    advisory_seq = torch.randint(0, 5, (B, T + 1))

    # Construct a strictly feasible point s0 inside each chosen partition
    # by sampling polar (v_own, theta) + interior (dx, dy, v_int)
    q_theta_rad = math.radians(15.0)
    v_own = (parts.q_vown[part_idx].double() + 0.5) * 100.0
    theta = (parts.q_theta[part_idx].double() + 0.5) * q_theta_rad
    s0 = torch.stack(
        [
            parts.x0[part_idx, 0],
            parts.x0[part_idx, 1],
            v_own * torch.cos(theta),
            v_own * torch.sin(theta),
            parts.x0[part_idx, 4],
        ],
        dim=-1,
    )

    # Build qbox that contains M_t @ s0 for t = 1..T
    M_all = cumulative_matrices(
        advisory_seq, batch_size=B, length=T + 1, dt=-1.0, dtype=torch.float64
    )
    s_traj = torch.einsum("btij,bj->bti", M_all[:, :T], s0)  # (B, T, 5)
    qdx = torch.floor(s_traj[..., 0] / q_pos).to(torch.int64)
    qdy = torch.floor(s_traj[..., 1] / q_pos).to(torch.int64)
    qbox = torch.stack([qdx, qdx + 1, qdy, qdy + 1], dim=-1)

    states = StateBatch(
        unsafe_partition=part_idx,
        advisory_seq=advisory_seq,
        qbox=qbox,
        batch_size=[B],
    )
    dual = DualObjective.from_batch(
        parts, states, q_pos=q_pos, batch_size=B, depth=T, dtype=torch.float64
    )

    # Random non-negative dual variables: for feasible states, g(beta) <= 0
    with torch.no_grad():
        dual.beta0.uniform_(0.0, 1.0)
        dual.beta_pos.uniform_(0.0, 1.0)
        dual.beta_neg.uniform_(0.0, 1.0)

    dual_val = dual()
    assert torch.all(dual_val <= 1e-9)


def test_dual_objective_infeasibility_pruning() -> None:
    q_pos = 500.0
    parts = UnsafePartition.from_quanta(
        q_pos=q_pos,
        q_vel=100.0,
        q_theta_deg=15.0,
        v_own_range=(200.0, 300.0),
        v_int_range=(200.0, 300.0),
        dtype=torch.float64,
    )

    # Impossible qbox far away from origin at t = 1
    states = StateBatch(
        unsafe_partition=torch.tensor([0, 1]),
        advisory_seq=torch.tensor([[0, 0], [1, 2]]),
        qbox=torch.tensor([[[100, 101, 100, 101]], [[100, 101, 100, 101]]]),
        batch_size=[2],
    )
    dual = DualObjective.from_batch(
        parts, states, q_pos=q_pos, batch_size=2, depth=1, dtype=torch.float64
    )

    opt = torch.optim.Adam(dual.parameters(), lr=0.1)
    for _ in range(20):
        opt.zero_grad()
        g = dual()
        (-g.sum()).backward()
        opt.step()
        dual.clamp_betas_()

    assert torch.all(dual() > 0.0)
