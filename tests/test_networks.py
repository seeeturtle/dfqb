import math
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import pytest
import torch

from dfqb.networks import (
    INPUT_MEANS,
    INPUT_RANGES,
    AcasXuNet,
    quantized_box_to_network_input,
    quantized_to_network_input,
)
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch

RESOURCES_DIR = (
    Path(__file__).resolve().parents[1] / "quantized_nn_backreach" / "resources"
)
ONNX_FILES = sorted(RESOURCES_DIR.glob("ACASXU_*.onnx"))


@pytest.mark.parametrize("onnx_path", ONNX_FILES, ids=lambda p: p.stem)
def test_acasxu_net_matches_onnx(onnx_path: Path) -> None:
    net = AcasXuNet.from_onnx(onnx_path)
    evaluator = ReferenceEvaluator(onnx.load(str(onnx_path)))

    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 1, 1, 5)).astype(np.float32)

    expected = evaluator.run(None, {"input": x})[0]
    with torch.no_grad():
        actual = net(torch.from_numpy(x)).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_quantized_to_network_input_matches_reference_formula() -> None:
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    theta_quantum_rad = 2.0 * math.pi / 240

    # Cell 0: inside range; Cell 1: outside range (rho > 60760)
    qdx = torch.tensor([10, 200], dtype=torch.int32)
    qdy = torch.tensor([-5, 0], dtype=torch.int32)
    qth = torch.tensor([160, 0], dtype=torch.int32)  # 160 * 1.5 = 240 deg -> wraps psi
    qvo = torch.tensor([3, 3], dtype=torch.int32)
    qvi = torch.tensor([2, 2], dtype=torch.int32)

    inputs, in_range = quantized_to_network_input(
        qdx, qdy, qth, qvo, qvi, pos_quantum, vel_quantum, theta_quantum_deg, dtype=torch.float64
    )
    assert in_range.tolist() == [True, False]

    # Reference calculation for cell 0 (from quantized_nn_backreach/networks.py)
    dx = 500.0 * 10.5
    dy = 500.0 * (-4.5)
    th_own = theta_quantum_rad * 160.5
    rho = math.hypot(dx, dy)
    theta = math.atan2(dy, dx) - th_own
    while theta < -math.pi:
        theta += 2 * math.pi
    while theta > math.pi:
        theta -= 2 * math.pi
    psi = -th_own
    while psi < -math.pi:
        psi += 2 * math.pi
    while psi > math.pi:
        psi -= 2 * math.pi
    raw = [rho, theta, psi, 350.0, 250.0]
    expected0 = torch.tensor(
        [(r - m) / s for r, m, s in zip(raw, INPUT_MEANS, INPUT_RANGES, strict=True)],
        dtype=torch.float64,
    )
    assert torch.allclose(inputs[0], expected0, atol=1e-12)


def test_quantized_box_to_network_input_enumeration() -> None:
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    parts = UnsafePartition.from_quanta(
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        v_own_range=(200.0, 300.0),
        v_int_range=(200.0, 300.0),
    )

    # Batch of 2 with different box sizes: 2x3=6 cells and 3x1=3 cells -> total 9 cells
    states = StateBatch(
        unsafe_partition=torch.tensor([0, 1]),
        advisory_seq=torch.tensor([[1], [3]]),  # depth=0, 1 backstep
        quantized_box=torch.empty((2, 0, 4), dtype=torch.int32),
        batch_size=[2],
    )
    next_box = torch.tensor([[-1, 1, 0, 3], [2, 5, -2, -1]], dtype=torch.int32)

    net_in = quantized_box_to_network_input(
        parts,
        states,
        next_box,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        batch_size=2,
        depth=0,
    )
    assert len(net_in) == 9
    assert net_in.inputs.shape == (9, 5)
    assert net_in.batch_idx.tolist() == [0] * 6 + [1] * 3
    assert set(zip(net_in.quantized_dx[:6].tolist(), net_in.quantized_dy[:6].tolist())) == {
        (x, y) for x in (-1, 0) for y in (0, 1, 2)
    }
    assert set(zip(net_in.quantized_dx[6:].tolist(), net_in.quantized_dy[6:].tolist())) == {
        (x, -2) for x in (2, 3, 4)
    }

    net = AcasXuNet.from_onnx(ONNX_FILES[0])
    with torch.no_grad():
        out = net(net_in.inputs)
    assert out.shape == (9, 5)
