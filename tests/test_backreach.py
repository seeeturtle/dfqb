from pathlib import Path

from dfqb.backreach import backreach, get_tau_index, load_nets_for_tau, merge_cells
from dfqb.partitions import UnsafePartition
from dfqb.states import State

RESOURCES_DIR = (
    Path(__file__).resolve().parents[1] / "quantized_nn_backreach" / "resources"
)


def test_get_tau_index() -> None:
    assert get_tau_index(0) == 0
    assert get_tau_index(1) == 1
    assert get_tau_index(3) == 1  # tie between 1 and 5 -> rounds down to 1
    assert get_tau_index(4) == 2  # closer to 5
    assert get_tau_index(100) == 8
    assert get_tau_index(150) == 8


def test_merge_cells() -> None:
    # Full 3x2 rectangle merges into 1 box
    rect = {(x, y) for x in range(1, 4) for y in range(-1, 1)}
    assert merge_cells(rect) == [(1, 4, -1, 1)]

    # L-shape covers exact same cells with 2 disjoint boxes
    l_shape = {(0, 0), (1, 0), (0, 1)}
    boxes = merge_cells(l_shape)
    assert len(boxes) == 2
    reconstructed = {
        (x, y)
        for dx_lo, dx_hi, dy_lo, dy_hi in boxes
        for x in range(dx_lo, dx_hi)
        for y in range(dy_lo, dy_hi)
    }
    assert reconstructed == l_shape


def test_backreach_end_to_end() -> None:
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    parts = UnsafePartition.from_quanta(
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        v_own_range=(1000.0, 1100.0),
        v_int_range=(200.0, 300.0),
    )

    init_states = [
        State(unsafe_partition=0, advisory_seq=[a], quantized_box=[]) for a in range(5)
    ]

    result = backreach(
        partitions=parts,
        get_nets=lambda tau_idx: load_nets_for_tau(RESOURCES_DIR, tau_idx),
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        tau_dot=0,
        initial_states=init_states,
        max_batch_size=64,
        dual_steps=20,
        max_depth=3,
    )

    assert result.safe is True
    assert result.counterexamples == []
    assert result.steps >= 1
    assert result.states_processed >= 5
