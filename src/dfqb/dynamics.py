import math

import torch
from torch import Tensor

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
