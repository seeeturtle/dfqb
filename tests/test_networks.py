from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import pytest
import torch

from dfqb.networks import AcasXuNet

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
