import torch
from torch import Tensor, nn

from dfqb.dynamics import cumulative_matrices
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch


class DualObjective(nn.Module):
    """Closed-form Lagrangian dual objective (w = 0, Farkas' Lemma feasibility check).

    Learnable parameters (constrained >= 0):
        beta0:    (B, 5)    multipliers for A0 s[2:4] <= b0
        beta_pos: (B, T, 2) multipliers for P_t s <= u_t
        beta_neg: (B, T, 2) multipliers for l_t <= P_t s

    Forward evaluates:
        k(beta) = pad(A0^T beta0) + sum_t P_t^T (beta_pos_t - beta_neg_t)
        g(beta) = k^T x0 - |k|^T eps - beta0^T b0 - sum_t (beta_pos_t^T u_t - beta_neg_t^T l_t)
    """

    x0: Tensor
    eps: Tensor
    A0: Tensor
    b0: Tensor
    P: Tensor
    l: Tensor
    u: Tensor

    def __init__(
        self,
        batch_size: int,
        depth: int,
        x0: Tensor,
        eps: Tensor,
        A0: Tensor,
        b0: Tensor,
        P: Tensor,
        l: Tensor,
        u: Tensor,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.depth = depth
        self.dtype = dtype
        self.device = device

        self.register_buffer("x0", x0)
        self.register_buffer("eps", eps)
        self.register_buffer("A0", A0)
        self.register_buffer("b0", b0)
        self.register_buffer("P", P)
        self.register_buffer("l", l)
        self.register_buffer("u", u)

        self.beta0 = nn.Parameter(torch.zeros((batch_size, 5), dtype=dtype, device=device))
        self.beta_pos = nn.Parameter(torch.zeros((batch_size, depth, 2), dtype=dtype, device=device))
        self.beta_neg = nn.Parameter(torch.zeros((batch_size, depth, 2), dtype=dtype, device=device))

    @classmethod
    def from_batch(
        cls,
        partitions: UnsafePartition,
        states: StateBatch,
        pos_quantum: float,
        batch_size: int,
        depth: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "DualObjective":
        idx = states.unsafe_partition.long()
        x0 = partitions.x0[idx]
        eps = partitions.eps[idx]
        A0 = partitions.A0[idx]
        b0 = partitions.b0[idx]

        M_all = cumulative_matrices(
            states.advisory_seq[:, :depth],
            batch_size=batch_size,
            length=depth,
            dt=-1.0,
            dtype=dtype,
            device=device,
        )
        P = M_all[:, :, :2, :]

        quantized_box = states.quantized_box.to(dtype)
        l = torch.stack([quantized_box[..., 0], quantized_box[..., 2]], dim=-1) * pos_quantum
        u = torch.stack([quantized_box[..., 1], quantized_box[..., 3]], dim=-1) * pos_quantum

        return cls(
            batch_size=batch_size,
            depth=depth,
            x0=x0,
            eps=eps,
            A0=A0,
            b0=b0,
            P=P,
            l=l,
            u=u,
            dtype=dtype,
            device=device,
        )

    @classmethod
    def from_candidates(
        cls,
        partitions: UnsafePartition,
        states: StateBatch,
        parent_idx: Tensor,
        quantized_dx: Tensor,
        quantized_dy: Tensor,
        pos_quantum: float,
        parent_batch_size: int,
        num_candidates: int,
        depth: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "DualObjective":
        """Build DualObjective for K candidate (dx, dy) cells at step depth + 1
        without concatenating StateBatch. Computes cumulative_matrices on the B parents only.
        """
        p_idx = parent_idx.long()
        part_idx = states.unsafe_partition[p_idx].long()
        x0 = partitions.x0[part_idx]
        eps = partitions.eps[part_idx]
        A0 = partitions.A0[part_idx]
        b0 = partitions.b0[part_idx]

        # Compute cumulative matrices once for B parents, then gather for K candidates
        M_parent = cumulative_matrices(
            states.advisory_seq[:, : depth + 1],
            batch_size=parent_batch_size,
            length=depth + 1,
            dt=-1.0,
            dtype=dtype,
            device=device,
        )
        P = M_parent[p_idx, :, :2, :]  # (K, depth + 1, 2, 5)

        new_l = torch.stack([quantized_dx, quantized_dy], dim=-1).to(dtype) * pos_quantum
        new_u = new_l + pos_quantum

        if depth > 0:
            parent_qbox = states.quantized_box[p_idx].to(dtype)
            prev_l = torch.stack([parent_qbox[..., 0], parent_qbox[..., 2]], dim=-1) * pos_quantum
            prev_u = torch.stack([parent_qbox[..., 1], parent_qbox[..., 3]], dim=-1) * pos_quantum
            l = torch.cat([prev_l, new_l.unsqueeze(1)], dim=1)
            u = torch.cat([prev_u, new_u.unsqueeze(1)], dim=1)
        else:
            l = new_l.unsqueeze(1)
            u = new_u.unsqueeze(1)

        return cls(
            batch_size=num_candidates,
            depth=depth + 1,
            x0=x0,
            eps=eps,
            A0=A0,
            b0=b0,
            P=P,
            l=l,
            u=u,
            dtype=dtype,
            device=device,
        )

    @torch.no_grad()
    def clamp_betas_(self) -> None:
        """Project dual variables onto the non-negative orthant (beta >= 0)."""
        self.beta0.clamp_(min=0.0)
        self.beta_pos.clamp_(min=0.0)
        self.beta_neg.clamp_(min=0.0)

    def forward(self) -> Tensor:
        """Evaluate dual objective g(beta) -> (B,). g > 0 proves infeasibility."""
        k = torch.zeros((self.batch_size, 5), dtype=self.dtype, device=self.device)
        k[:, 2:4] = torch.einsum("bmi,bm->bi", self.A0, self.beta0)

        if self.depth > 0:
            k = k + torch.einsum("btij,bti->bj", self.P, self.beta_pos - self.beta_neg)

        g = (k * self.x0 - k.abs() * self.eps).sum(dim=-1)
        g = g - (self.beta0 * self.b0).sum(dim=-1)
        if self.depth > 0:
            g = g - (self.beta_pos * self.u - self.beta_neg * self.l).sum(dim=(-2, -1))
        return g
