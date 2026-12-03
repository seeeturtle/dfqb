from collections.abc import Sequence
from dataclasses import dataclass

from tensordict import TensorClass
import torch
from torch import Tensor


@dataclass
class State:
    """Single unverified backreach state managed on CPU."""

    unsafe_partition: int
    advisory_seq: list[int]  # [alpha_1, ..., alpha_T, alpha_prev]
    quantized_box: list[tuple[int, int, int, int]]  # (dx_lo, dx_hi, dy_lo, dy_hi) for t = 1..T

    @property
    def depth(self) -> int:
        return len(self.quantized_box)


class StateBatch(TensorClass):
    """Batch of unverified states at a uniform backreach depth T."""

    unsafe_partition: Tensor  # reference to the unsafe-box table
    advisory_seq: Tensor  # alpha 1, alpha 2, ..., alpha T, alpha prev
    quantized_box: Tensor  # (quantized_dx_lo, quantized_dx_hi, quantized_dy_lo, quantized_dy_hi) for t = 1, ..., T

    @classmethod
    def from_states(
        cls,
        states: Sequence[State],
        device: torch.device | str | None = None,
    ) -> "StateBatch":
        """Collate a non-empty sequence of uniform-depth CPU States into a StateBatch."""
        B = len(states)
        assert B > 0
        depth = states[0].depth

        unsafe_partition = torch.tensor(
            [s.unsafe_partition for s in states], dtype=torch.int32, device=device
        )
        advisory_seq = torch.tensor(
            [s.advisory_seq for s in states], dtype=torch.uint8, device=device
        )
        if depth == 0:
            quantized_box = torch.empty((B, 0, 4), dtype=torch.int32, device=device)
        else:
            quantized_box = torch.tensor(
                [s.quantized_box for s in states], dtype=torch.int32, device=device
            )

        return cls(
            unsafe_partition=unsafe_partition,
            advisory_seq=advisory_seq,
            quantized_box=quantized_box,
            batch_size=[B],
        )
