from tensordict import TensorClass
from torch import Tensor


class StateBatch(TensorClass):
    """Batch of unverified states at a uniform backreach depth T."""

    unsafe_partition: Tensor  # reference to the unsafe-box table
    advisory_seq: Tensor  # alpha 1, alpha 2, ..., alpha T, alpha prev
    qbox: Tensor  # (qdx_lo, qdx_hi, qdy_lo, qdy_hi) for t = 1, ..., T
