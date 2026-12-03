from tensordict import TensorClass
from torch import Tensor


class StateBatch(TensorClass):
    """Batch of unverified states at a uniform backreach depth T."""

    unsafe_partition: Tensor  # reference to the unsafe-box table
    advisory_seq: Tensor  # alpha 1, alpha 2, ..., alpha T, alpha prev
    quantized_box: Tensor  # (quantized_dx_lo, quantized_dx_hi, quantized_dy_lo, quantized_dy_hi) for t = 1, ..., T
