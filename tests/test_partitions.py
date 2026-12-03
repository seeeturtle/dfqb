import torch

from dfqb.partitions import UnsafePartition


def test_unsafe_partition_from_quanta() -> None:
    # 4 (pos) * 11 (v_own) * 12 (v_int) * 240 (theta) = 126,720
    parts = UnsafePartition.from_quanta(pos_quantum=500, vel_quantum=100, theta_quantum_deg=1.5)
    assert len(parts) == 126_720
    assert parts.x0.shape == (126_720, 5)
    assert parts.eps.shape == (126_720, 5)
    assert parts.A0.shape == (126_720, 5, 2)
    assert parts.b0.shape == (126_720, 5)
    assert parts.quantized_theta.shape == (126_720,)
    assert parts.quantized_v_own.shape == (126_720,)
    assert parts.quantized_v_int.shape == (126_720,)
    assert parts.quantized_theta.min() == 0 and parts.quantized_theta.max() == 239
    assert parts.quantized_v_own.min() == 1 and parts.quantized_v_own.max() == 11
    assert parts.quantized_v_int.min() == 0 and parts.quantized_v_int.max() == 11


def test_unsafe_partition_fixed_velocity() -> None:
    # 16 (pos for pos_quantum=250) * 1 * 1 * 240 (theta) = 3,840
    parts = UnsafePartition.from_quanta(
        pos_quantum=250,
        vel_quantum=0,
        theta_quantum_deg=1.5,
        v_own_range=(200.0, 200.0),
        v_int_range=(185.0, 185.0),
    )
    assert len(parts) == 3_840
    assert torch.all(parts.x0[:, 4] == 185.0)
    assert torch.all(parts.eps[:, 4] == 0.0)
    assert torch.all(parts.quantized_v_own == 200)
    assert torch.all(parts.quantized_v_int == 185)
