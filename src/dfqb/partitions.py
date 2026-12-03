import math

import torch
from tensordict import TensorClass
from torch import Tensor


class UnsafePartition(TensorClass):
    x0: Tensor
    eps: Tensor
    A0: Tensor
    b0: Tensor
    quantized_theta: Tensor
    quantized_v_own: Tensor
    quantized_v_int: Tensor

    @classmethod
    def from_quanta(
        cls,
        pos_quantum: float,
        vel_quantum: float,
        theta_quantum_deg: float,
        v_own_range: tuple[float, float] = (100.0, 1200.0),
        v_int_range: tuple[float, float] = (0.0, 1200.0),
        collision_radius: float = 500.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "UnsafePartition":
        tol = 1e-6
        assert pos_quantum > 0 and abs(collision_radius / pos_quantum - round(collision_radius / pos_quantum)) < tol
        assert theta_quantum_deg > 0 and abs(90.0 / theta_quantum_deg - round(90.0 / theta_quantum_deg)) < tol

        # 1. Position cells (dx, dy) intersecting the collision circle
        n_pos = round(collision_radius / pos_quantum)
        pos_1d = torch.arange(-n_pos, n_pos, dtype=torch.int64, device=device)
        gdx, gdy = torch.meshgrid(pos_1d, pos_1d, indexing="ij")
        cand_dx, cand_dy = gdx.reshape(-1), gdy.reshape(-1)

        x0_c, x1_c = cand_dx.to(dtype) * pos_quantum, (cand_dx + 1).to(dtype) * pos_quantum
        y0_c, y1_c = cand_dy.to(dtype) * pos_quantum, (cand_dy + 1).to(dtype) * pos_quantum
        min_r2 = torch.minimum(x0_c * x0_c, x1_c * x1_c) + torch.minimum(y0_c * y0_c, y1_c * y1_c)
        valid = min_r2 < (collision_radius**2 - tol)
        valid_dx, valid_dy = cand_dx[valid], cand_dy[valid]

        # 2. Velocity and heading quantized indices
        if vel_quantum > 0:
            quantized_v_own_1d = torch.arange(
                round(v_own_range[0] / vel_quantum), round(v_own_range[1] / vel_quantum), device=device
            )
            quantized_v_int_1d = torch.arange(
                round(v_int_range[0] / vel_quantum), round(v_int_range[1] / vel_quantum), device=device
            )
        else:
            assert v_own_range[0] == v_own_range[1] and v_int_range[0] == v_int_range[1]
            quantized_v_own_1d = torch.tensor([round(v_own_range[0])], device=device)
            quantized_v_int_1d = torch.tensor([round(v_int_range[0])], device=device)

        n_theta = round(360.0 / theta_quantum_deg)
        theta_quantum_rad = 2.0 * math.pi / n_theta
        quantized_theta_1d = torch.arange(n_theta, device=device)
        pos_idx_1d = torch.arange(valid_dx.shape[0], device=device)

        combos = torch.cartesian_prod(
            pos_idx_1d, quantized_v_own_1d, quantized_v_int_1d, quantized_theta_1d
        )
        quantized_dx = valid_dx[combos[:, 0]]
        quantized_dy = valid_dy[combos[:, 0]]
        quantized_v_own, quantized_v_int, quantized_theta = combos[:, 1], combos[:, 2], combos[:, 3]

        # 3. Continuous bounds for 5D state [dx, dy, vx_own, vy_own, vx_int]
        dx_lb = quantized_dx.to(dtype) * pos_quantum
        dx_ub = dx_lb + pos_quantum
        dy_lb = quantized_dy.to(dtype) * pos_quantum
        dy_ub = dy_lb + pos_quantum

        if vel_quantum > 0:
            v_own_lb = quantized_v_own.to(dtype) * vel_quantum
            v_own_ub = v_own_lb + vel_quantum
            v_int_lb = quantized_v_int.to(dtype) * vel_quantum
            v_int_ub = v_int_lb + vel_quantum
        else:
            v_own_lb = torch.full_like(dx_lb, v_own_range[0])
            v_own_ub = v_own_lb
            v_int_lb = torch.full_like(dx_lb, v_int_range[0])
            v_int_ub = v_int_lb

        th0 = quantized_theta.to(dtype) * theta_quantum_rad
        th1 = th0 + theta_quantum_rad
        c0, s0, c1, s1 = torch.cos(th0), torch.sin(th0), torch.cos(th1), torch.sin(th1)

        vx_c = torch.stack([v_own_lb * c0, v_own_lb * c1, v_own_ub * c0, v_own_ub * c1], dim=-1)
        vy_c = torch.stack([v_own_lb * s0, v_own_lb * s1, v_own_ub * s0, v_own_ub * s1], dim=-1)
        vx_lb, vx_ub = vx_c.min(dim=-1).values, vx_c.max(dim=-1).values
        vy_lb, vy_ub = vy_c.min(dim=-1).values, vy_c.max(dim=-1).values

        # 4. Ownship velocity 5-sided linear bounds: A0 @ [vx_own, vy_own] <= b0
        p1x, p1y = v_own_lb * c1, v_own_lb * s1
        p2x, p2y = v_own_lb * c0, v_own_lb * s0
        ddx, ddy = p1x - p2x, p1y - p2y

        A0 = torch.stack(
            [
                torch.stack([-s1, c1], dim=-1),
                torch.stack([s0, -c0], dim=-1),
                torch.stack([-ddy, ddx], dim=-1),
                torch.stack([c1, s1], dim=-1),
                torch.stack([c0, s0], dim=-1),
            ],
            dim=-2,
        )
        zeros = torch.zeros_like(v_own_lb)
        b0 = torch.stack([zeros, zeros, -ddy * p1x + ddx * p1y, v_own_ub, v_own_ub], dim=-1)

        l0 = torch.stack([dx_lb, dy_lb, vx_lb, vy_lb, v_int_lb], dim=-1)
        u0 = torch.stack([dx_ub, dy_ub, vx_ub, vy_ub, v_int_ub], dim=-1)
        x0 = 0.5 * (l0 + u0)
        eps = 0.5 * (u0 - l0)

        return cls(
            x0=x0,
            eps=eps,
            A0=A0,
            b0=b0,
            quantized_theta=quantized_theta.to(torch.int32),
            quantized_v_own=quantized_v_own.to(torch.int32),
            quantized_v_int=quantized_v_int.to(torch.int32),
            batch_size=[x0.shape[0]],
        )
