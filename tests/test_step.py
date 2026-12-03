from pathlib import Path

import torch

from dfqb.networks import AcasXuNet
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch
from dfqb.step import backreach_step

RESOURCES_DIR = (
    Path(__file__).resolve().parents[1] / "quantized_nn_backreach" / "resources"
)


def _load_in_plane_nets() -> list[AcasXuNet]:
    nets = []
    for a_prev in range(1, 6):
        net = AcasXuNet.from_onnx(
            RESOURCES_DIR / f"ACASXU_run2a_{a_prev}_1_batch_2000.onnx"
        )
        net.eval()
        nets.append(net)
    return nets


def test_backreach_step_depth_0_and_1() -> None:
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    nets = _load_in_plane_nets()

    parts = UnsafePartition.from_quanta(
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        v_own_range=(200.0, 300.0),
        v_int_range=(200.0, 300.0),
    )

    # Depth 0: 5 initial states (one per alpha_prev) from partition 0
    B0 = 5
    states0 = StateBatch(
        unsafe_partition=torch.zeros(B0, dtype=torch.int32),
        advisory_seq=torch.arange(5, dtype=torch.uint8).unsqueeze(1),  # (5, 1)
        quantized_box=torch.empty((B0, 0, 4), dtype=torch.int32),
        batch_size=[B0],
    )

    res0 = backreach_step(
        partitions=parts,
        states=states0,
        nets=nets,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        batch_size=B0,
        depth=0,
        dual_steps=20,
    )
    assert len(res0) > 0
    assert res0.parent_idx.dtype == torch.int32
    assert res0.next_advisory.dtype == torch.uint8
    assert res0.is_initial.dtype == torch.bool
    assert not res0.is_initial.any()  # 1 step from collision cannot exceed 60760 ft

    # Depth 1: materialize depth-1 StateBatch from res0 and run another step
    p_idx = res0.parent_idx.long()
    B1 = len(res0)
    new_box = torch.stack(
        [res0.quantized_dx, res0.quantized_dx + 1, res0.quantized_dy, res0.quantized_dy + 1],
        dim=-1,
    ).unsqueeze(1)
    states1 = StateBatch(
        unsafe_partition=states0.unsafe_partition[p_idx],
        advisory_seq=torch.cat(
            [states0.advisory_seq[p_idx], res0.next_advisory.unsqueeze(1)], dim=1
        ),
        quantized_box=new_box,
        batch_size=[B1],
    )

    res1 = backreach_step(
        partitions=parts,
        states=states1,
        nets=nets,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        batch_size=B1,
        depth=1,
        dual_steps=20,
    )
    assert len(res1) > 0
    assert res1.parent_idx.max() < B1
    assert not res1.is_initial.any()
