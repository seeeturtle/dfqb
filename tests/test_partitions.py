import torch

from dfqb.partitions import UnsafePartition


def test_unsafe_partition_from_quanta() -> None:
    # 4 (pos) * 11 (v_own) * 12 (v_int) * 240 (theta) = 126,720
    parts = UnsafePartition.from_quanta(q_pos=500, q_vel=100, q_theta_deg=1.5)
    assert len(parts) == 126_720
    assert parts.x0.shape == (126_720, 5)
    assert parts.eps.shape == (126_720, 5)
    assert parts.A0.shape == (126_720, 5, 2)
    assert parts.b0.shape == (126_720, 5)
    assert parts.q_theta.shape == (126_720,)
    assert parts.q_vown.shape == (126_720,)
    assert parts.q_vint.shape == (126_720,)
    assert parts.q_theta.min() == 0 and parts.q_theta.max() == 239
    assert parts.q_vown.min() == 1 and parts.q_vown.max() == 11
    assert parts.q_vint.min() == 0 and parts.q_vint.max() == 11


def test_unsafe_partition_fixed_velocity() -> None:
    # 16 (pos for q_pos=250) * 1 * 1 * 240 (theta) = 3,840
    parts = UnsafePartition.from_quanta(
        q_pos=250,
        q_vel=0,
        q_theta_deg=1.5,
        v_own_range=(200.0, 200.0),
        v_int_range=(185.0, 185.0),
    )
    assert len(parts) == 3_840
    assert torch.all(parts.x0[:, 4] == 185.0)
    assert torch.all(parts.eps[:, 4] == 0.0)
    assert torch.all(parts.q_vown == 200)
    assert torch.all(parts.q_vint == 185)
