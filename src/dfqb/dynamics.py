import math

import torch
from torch import Tensor

from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch

# Advisory turn rates (deg/s): COC, WL, WR, SL, SR
ADVISORY_TURN_RATES_DEG = (0.0, 1.5, -1.5, 3.0, -3.0)


def step_matrices(
    dt: float = -1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Compute 5x5 discrete-time transition matrices exp(A_c * dt) for all 5 advisories.

    State vector: [dx, dy, vx_own, vy_own, vx_int]
    Default dt = -1.0 gives the 1-second backward transition matrices W_a = exp(-A_c).
    Returns a tensor of shape (5, 5, 5).
    """
    A = torch.zeros((5, 5, 5), dtype=torch.float64, device=device)
    A[:, 0, 2] = -1.0  # dx' = -vx_own + vx_int
    A[:, 0, 4] = 1.0
    A[:, 1, 3] = -1.0  # dy' = -vy_own

    for i, rate_deg in enumerate(ADVISORY_TURN_RATES_DEG):
        c = math.radians(rate_deg)
        A[i, 2, 3] = -c  # vx_own' = -c * vy_own
        A[i, 3, 2] = c   # vy_own' =  c * vx_own

    return torch.linalg.matrix_exp(A * dt).to(dtype)


def cumulative_matrices(
    advisory_seq: Tensor,
    batch_size: int,
    length: int,
    dt: float = -1.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Compute cumulative transition matrices M_t = W_{a_t} ... W_{a_1} for a batch.

    Args:
        advisory_seq: (B, L) int tensor of advisory indices in 0..4.
        batch_size: Batch size B.
        length: Sequence length L.
        dt: Time step per transition (default -1.0 for backreachability).
        dtype: Floating-point dtype for output matrices.
        device: Target torch device.

    Returns:
        M: (B, L, 5, 5) tensor where M[:, t] = W_{a_{t+1}} @ ... @ W_{a_1}.
    """
    if length == 0:
        return torch.empty((batch_size, 0, 5, 5), dtype=dtype, device=device)

    W_table = step_matrices(dt=dt, dtype=dtype, device=device)  # (5, 5, 5)
    W_seq = W_table[advisory_seq.long()]  # (B, L, 5, 5)

    M_list = []
    cur = torch.eye(5, dtype=dtype, device=device).expand(batch_size, 5, 5)
    for t in range(length):
        cur = W_seq[:, t] @ cur
        M_list.append(cur)
    return torch.stack(M_list, dim=1)


def cmd_theta_quanta(
    q_theta_deg: float,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return heading quantum shift per forward step for each advisory [COC, WL, WR, SL, SR]."""
    tol = 1e-6
    assert q_theta_deg > 0 and abs(1.5 / q_theta_deg - round(1.5 / q_theta_deg)) < tol
    shifts = [round(rate / q_theta_deg) for rate in ADVISORY_TURN_RATES_DEG]
    return torch.tensor(shifts, dtype=torch.int32, device=device)


def backstep_qbox(
    partitions: UnsafePartition,
    states: StateBatch,
    q_pos: float,
    q_vel: float,
    q_theta_deg: float,
    depth: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Compute sound quantized bounding box (qdx_lo, qdx_hi, qdy_lo, qdy_hi) -> (B, 4)
    after one backstep along states.advisory_seq[:, -1] using zonotope interval hull.

    At current depth T:
      - (dx, dy) box comes from states.qbox[:, -1] (or partitions if depth == 0)
      - (vx_own, vy_own) box comes from rotated heading quantum q_theta_T and q_vown
      - vx_int box comes from partitions (constant across all steps)
    """
    idx = states.unsafe_partition.long()
    n_theta = round(360.0 / q_theta_deg)
    q_theta_rad = 2.0 * math.pi / n_theta

    # 1. Current (dx, dy) box and heading quantum at depth T
    if depth == 0:
        c_pos = partitions.x0[idx, 0:2]
        r_pos = partitions.eps[idx, 0:2]
        q_theta_t = partitions.q_theta[idx]
    else:
        qbox_last = states.qbox[:, -1].to(dtype)
        l_pos = torch.stack([qbox_last[:, 0], qbox_last[:, 2]], dim=-1) * q_pos
        u_pos = torch.stack([qbox_last[:, 1], qbox_last[:, 3]], dim=-1) * q_pos
        c_pos = 0.5 * (l_pos + u_pos)
        r_pos = 0.5 * (u_pos - l_pos)

        cmd_q = cmd_theta_quanta(q_theta_deg, device=device)
        delta_q = cmd_q[states.advisory_seq[:, :depth].long()].sum(dim=1)
        q_theta_t = (partitions.q_theta[idx] - delta_q) % n_theta

    # 2. Current (vx_own, vy_own) box from (q_theta_t, q_vown)
    q_vown = partitions.q_vown[idx].to(dtype)
    if q_vel > 0:
        v_own_lb = q_vown * q_vel
        v_own_ub = v_own_lb + q_vel
    else:
        v_own_lb = q_vown
        v_own_ub = q_vown

    th0 = q_theta_t.to(dtype) * q_theta_rad
    th1 = th0 + q_theta_rad
    c0, s0, c1, s1 = torch.cos(th0), torch.sin(th0), torch.cos(th1), torch.sin(th1)

    vx_c = torch.stack([v_own_lb * c0, v_own_lb * c1, v_own_ub * c0, v_own_ub * c1], dim=-1)
    vy_c = torch.stack([v_own_lb * s0, v_own_lb * s1, v_own_ub * s0, v_own_ub * s1], dim=-1)
    vx_lb, vx_ub = vx_c.min(dim=-1).values, vx_c.max(dim=-1).values
    vy_lb, vy_ub = vy_c.min(dim=-1).values, vy_c.max(dim=-1).values

    c_vel = 0.5 * torch.stack([vx_lb + vx_ub, vy_lb + vy_ub], dim=-1)
    r_vel = 0.5 * torch.stack([vx_ub - vx_lb, vy_ub - vy_lb], dim=-1)

    # 3. Assemble 5D zonotope box (c_t, r_t) and propagate 1 backstep
    c_t = torch.cat([c_pos, c_vel, partitions.x0[idx, 4:5]], dim=-1)   # (B, 5)
    r_t = torch.cat([r_pos, r_vel, partitions.eps[idx, 4:5]], dim=-1)  # (B, 5)

    alpha_prev = states.advisory_seq[:, -1].long()
    W_pos = step_matrices(dt=-1.0, dtype=dtype, device=device)[alpha_prev, :2, :]  # (B, 2, 5)

    c_next = torch.einsum("bij,bj->bi", W_pos, c_t)        # (B, 2)
    r_next = torch.einsum("bij,bj->bi", W_pos.abs(), r_t)  # (B, 2)

    lb = c_next - r_next
    ub = c_next + r_next

    qdx_lo = torch.floor(lb[:, 0] / q_pos).to(torch.int32)
    qdx_hi = torch.ceil(ub[:, 0] / q_pos).to(torch.int32)
    qdy_lo = torch.floor(lb[:, 1] / q_pos).to(torch.int32)
    qdy_hi = torch.ceil(ub[:, 1] / q_pos).to(torch.int32)

    return torch.stack([qdx_lo, qdx_hi, qdy_lo, qdy_hi], dim=-1)
