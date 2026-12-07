import math

import torch
from torch import Tensor

from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch

# Advisory turn rates (deg/s): COC, WL, WR, SL, SR
ADVISORY_TURN_RATES_DEG = (0.0, 1.5, -1.5, 3.0, -3.0)
# Turn rate in units of 1.5 deg/s for [COC, WL, WR, SL, SR]
ADVISORY_TURN_UNITS = (0, 1, -1, 2, -2)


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


def     backstep_quantized_box(
    partitions: UnsafePartition,
    states: StateBatch,
    pos_quantum: float,
    vel_quantum: float,
    theta_quantum_deg: float,
    depth: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Compute sound quantized bounding box (dx_lo, dx_hi, dy_lo, dy_hi) -> (B, 4)
    after one backstep along states.advisory_seq[:, -1] using zonotope interval hull.

    At current depth T:
      - (dx, dy) box comes from states.quantized_box[:, -1] (or partitions if depth == 0)
      - (vx_own, vy_own) box comes from rotated quantized_theta and quantized_v_own
      - vx_int box comes from partitions (constant across all steps)
    """
    idx = states.unsafe_partition.long()
    n_theta = round(360.0 / theta_quantum_deg)
    theta_quantum_rad = 2.0 * math.pi / n_theta

    # 1. Current (dx, dy) box and quantized heading at depth T
    if depth == 0:
        c_pos = partitions.x0[idx, 0:2]
        r_pos = partitions.eps[idx, 0:2]
        quantized_theta_t = partitions.quantized_theta[idx]
    else:
        last_box = states.quantized_box[:, -1].to(dtype)
        l_pos = torch.stack([last_box[:, 0], last_box[:, 2]], dim=-1) * pos_quantum
        u_pos = torch.stack([last_box[:, 1], last_box[:, 3]], dim=-1) * pos_quantum
        c_pos = 0.5 * (l_pos + u_pos)
        r_pos = 0.5 * (u_pos - l_pos)

        turn_units = torch.tensor(ADVISORY_TURN_UNITS, dtype=torch.int32, device=device)
        quanta_per_unit = round(1.5 / theta_quantum_deg)
        delta_quantized_theta = turn_units[states.advisory_seq[:, :depth].long()].sum(dim=1) * quanta_per_unit
        quantized_theta_t = (partitions.quantized_theta[idx] - delta_quantized_theta) % n_theta

    # 2. Current (vx_own, vy_own) box from (quantized_theta_t, quantized_v_own)
    quantized_v_own = partitions.quantized_v_own[idx].to(dtype)
    if vel_quantum > 0:
        v_own_lb = quantized_v_own * vel_quantum
        v_own_ub = v_own_lb + vel_quantum
    else:
        v_own_lb = quantized_v_own
        v_own_ub = quantized_v_own

    th0 = quantized_theta_t.to(dtype) * theta_quantum_rad
    th1 = th0 + theta_quantum_rad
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

    quantized_dx_lo = torch.floor(lb[:, 0] / pos_quantum).to(torch.int32)
    quantized_dx_hi = torch.ceil(ub[:, 0] / pos_quantum).to(torch.int32)
    quantized_dy_lo = torch.floor(lb[:, 1] / pos_quantum).to(torch.int32)
    quantized_dy_hi = torch.ceil(ub[:, 1] / pos_quantum).to(torch.int32)

    return torch.stack(
        [quantized_dx_lo, quantized_dx_hi, quantized_dy_lo, quantized_dy_hi], dim=-1
    )


def quantized_box_rho_min(
    quantized_box: Tensor,
    pos_quantum: float,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute exact minimum Euclidean distance rho_min from the origin to each quantized box.

    Args:
        quantized_box: (..., 4) tensor of (quantized_dx_lo, quantized_dx_hi,
            quantized_dy_lo, quantized_dy_hi).
        pos_quantum: Position quantization step (ft).
        dtype: Floating-point dtype for output distances.

    Returns:
        rho_min: (...) tensor of minimum distances (ft).
    """
    box = quantized_box.to(dtype)
    dx = torch.relu(box[..., 0]) + torch.relu(-box[..., 1])
    dy = torch.relu(box[..., 2]) + torch.relu(-box[..., 3])
    return torch.hypot(dx, dy) * pos_quantum
