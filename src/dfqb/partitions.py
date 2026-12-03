import math

import torch
from tensordict import TensorClass
from torch import Tensor


class UnsafePartition(TensorClass):
    x0: Tensor
    eps: Tensor
    A0: Tensor
    b0: Tensor
    q_theta: Tensor
    q_vown: Tensor
    q_vint: Tensor

    @classmethod
    def from_quanta(
        cls,
        q_pos: float,
        q_vel: float,
        q_theta_deg: float,
        v_own_range: tuple[float, float] = (100.0, 1200.0),
        v_int_range: tuple[float, float] = (0.0, 1200.0),
        collision_radius: float = 500.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "UnsafePartition":
        tol = 1e-6
        assert q_pos > 0 and abs(collision_radius / q_pos - round(collision_radius / q_pos)) < tol
        assert q_theta_deg > 0 and abs(90.0 / q_theta_deg - round(90.0 / q_theta_deg)) < tol

        # 1. Position cells (dx, dy) intersecting the collision circle
        n_pos = round(collision_radius / q_pos)
        pos_1d = torch.arange(-n_pos, n_pos, dtype=torch.int64, device=device)
        gdx, gdy = torch.meshgrid(pos_1d, pos_1d, indexing="ij")
        cand_dx, cand_dy = gdx.reshape(-1), gdy.reshape(-1)

        x0_c, x1_c = cand_dx.to(dtype) * q_pos, (cand_dx + 1).to(dtype) * q_pos
        y0_c, y1_c = cand_dy.to(dtype) * q_pos, (cand_dy + 1).to(dtype) * q_pos
        min_r2 = torch.minimum(x0_c * x0_c, x1_c * x1_c) + torch.minimum(y0_c * y0_c, y1_c * y1_c)
        valid = min_r2 < (collision_radius**2 - tol)
        valid_dx, valid_dy = cand_dx[valid], cand_dy[valid]

        # 2. Velocity and heading quanta
        if q_vel > 0:
            q_vown_1d = torch.arange(
                round(v_own_range[0] / q_vel), round(v_own_range[1] / q_vel), device=device
            )
            q_vint_1d = torch.arange(
                round(v_int_range[0] / q_vel), round(v_int_range[1] / q_vel), device=device
            )
        else:
            assert v_own_range[0] == v_own_range[1] and v_int_range[0] == v_int_range[1]
            q_vown_1d = torch.tensor([round(v_own_range[0])], device=device)
            q_vint_1d = torch.tensor([round(v_int_range[0])], device=device)

        n_theta = round(360.0 / q_theta_deg)
        q_theta_rad = 2.0 * math.pi / n_theta
        q_theta_1d = torch.arange(n_theta, device=device)
        pos_idx_1d = torch.arange(valid_dx.shape[0], device=device)

        combos = torch.cartesian_prod(pos_idx_1d, q_vown_1d, q_vint_1d, q_theta_1d)
        q_dx = valid_dx[combos[:, 0]]
        q_dy = valid_dy[combos[:, 0]]
        q_vown, q_vint, q_theta = combos[:, 1], combos[:, 2], combos[:, 3]

        # 3. Continuous bounds for 5D state [dx, dy, vx_own, vy_own, vx_int]
        dx_lb = q_dx.to(dtype) * q_pos
        dx_ub = dx_lb + q_pos
        dy_lb = q_dy.to(dtype) * q_pos
        dy_ub = dy_lb + q_pos

        if q_vel > 0:
            v_own_lb = q_vown.to(dtype) * q_vel
            v_own_ub = v_own_lb + q_vel
            v_int_lb = q_vint.to(dtype) * q_vel
            v_int_ub = v_int_lb + q_vel
        else:
            v_own_lb = torch.full_like(dx_lb, v_own_range[0])
            v_own_ub = v_own_lb
            v_int_lb = torch.full_like(dx_lb, v_int_range[0])
            v_int_ub = v_int_lb

        th0 = q_theta.to(dtype) * q_theta_rad
        th1 = th0 + q_theta_rad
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
            q_theta=q_theta.to(torch.int32),
            q_vown=q_vown.to(torch.int32),
            q_vint=q_vint.to(torch.int32),
            batch_size=[x0.shape[0]],
        )
