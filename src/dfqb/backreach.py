from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from dfqb.networks import AcasXuNet
from dfqb.partitions import UnsafePartition
from dfqb.states import State, StateBatch
from dfqb.step import backreach_step

TAU_VALUES = (0, 1, 5, 10, 20, 50, 60, 80, 100)


def get_tau_index(tau: int) -> int:
    """Map integer tau (seconds) to closest ACAS Xu network tau index (ties round down)."""
    if tau <= TAU_VALUES[0]:
        return 0
    if tau >= TAU_VALUES[-1]:
        return len(TAU_VALUES) - 1
    for i in range(len(TAU_VALUES) - 1):
        lo, hi = TAU_VALUES[i], TAU_VALUES[i + 1]
        if lo <= tau <= hi:
            return i if (tau - lo) <= (hi - tau) else i + 1
    raise AssertionError(f"Unreachable tau={tau}")


def load_nets_for_tau(
    resources_dir: str | Path,
    tau_index: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> list[AcasXuNet]:
    """Load the 5 ACAS Xu networks N_{1..5, tau_index + 1} for a given tau_index."""
    base = Path(resources_dir)
    nets: list[AcasXuNet] = []
    for a_prev in range(1, 6):
        net = AcasXuNet.from_onnx(
            base / f"ACASXU_run2a_{a_prev}_{tau_index + 1}_batch_2000.onnx"
        )
        net.to(device=device, dtype=dtype).eval()
        nets.append(net)
    return nets


def merge_cells(cells: set[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """Greedily merge adjacent (dx, dy) cells into axis-aligned rectangles (dx_lo, dx_hi, dy_lo, dy_hi)."""
    remaining = set(cells)
    boxes: list[tuple[int, int, int, int]] = []
    while remaining:
        dx_lo, dy_lo = min(remaining)
        remaining.remove((dx_lo, dy_lo))

        dx_hi = dx_lo + 1
        while (dx_hi, dy_lo) in remaining:
            remaining.remove((dx_hi, dy_lo))
            dx_hi += 1

        dy_hi = dy_lo + 1
        while all((x, dy_hi) in remaining for x in range(dx_lo, dx_hi)):
            for x in range(dx_lo, dx_hi):
                remaining.remove((x, dy_hi))
            dy_hi += 1

        boxes.append((dx_lo, dx_hi, dy_lo, dy_hi))
    return boxes


@dataclass
class BackreachResult:
    safe: bool
    counterexamples: list[State]
    steps: int
    states_processed: int


def backreach(
    partitions: UnsafePartition,
    get_nets: Callable[[int], Sequence[AcasXuNet]],
    pos_quantum: float,
    vel_quantum: float,
    theta_quantum_deg: float,
    tau_dot: int = 0,
    initial_states: Sequence[State] | None = None,
    max_batch_size: int = 4096,
    dual_steps: int = 20,
    dual_lr: float = 0.1,
    max_counterexamples: int | None = 1,
    max_depth: int | None = None,
    dfs: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> BackreachResult:
    """Run full quantized backreachability loop.

    CPU manages individual State objects bucketed by depth; each iteration pops up to
    max_batch_size states of a single depth, runs one GPU backreach_step, transfers
    surviving deltas back to CPU, merges adjacent cells per (parent_idx, next_advisory),
    and pushes child States to depth + 1.
    """
    assert tau_dot in (0, -1)

    frontier: dict[int, list[State]] = defaultdict(list)
    if initial_states is None:
        for p_idx in range(len(partitions)):
            for a_prev in range(5):
                frontier[0].append(
                    State(unsafe_partition=p_idx, advisory_seq=[a_prev], quantized_box=[])
                )
    else:
        for s in initial_states:
            frontier[s.depth].append(s)

    net_cache: dict[int, Sequence[AcasXuNet]] = {}
    counterexamples: list[State] = []
    steps = 0
    states_processed = 0

    while frontier:
        depth = max(frontier) if dfs else min(frontier)
        if max_depth is not None and depth >= max_depth:
            del frontier[depth]
            continue

        bucket = frontier[depth]
        batch_states = bucket[-max_batch_size:]
        del bucket[-max_batch_size:]
        if not bucket:
            del frontier[depth]

        B = len(batch_states)
        states_processed += B
        steps += 1

        tau_prev = -(depth + 1) * tau_dot
        tau_idx = get_tau_index(tau_prev)
        if tau_idx not in net_cache:
            net_cache[tau_idx] = get_nets(tau_idx)

        state_batch = StateBatch.from_states(batch_states, device=device)
        res = backreach_step(
            partitions=partitions,
            states=state_batch,
            nets=net_cache[tau_idx],
            pos_quantum=pos_quantum,
            vel_quantum=vel_quantum,
            theta_quantum_deg=theta_quantum_deg,
            batch_size=B,
            depth=depth,
            dual_steps=dual_steps,
            dual_lr=dual_lr,
            dtype=dtype,
            device=device,
        )
        if len(res) == 0:
            continue

        # Flush compact surviving deltas to CPU
        res_cpu = res.cpu()
        parent_list = res_cpu.parent_idx.tolist()
        adv_list = res_cpu.next_advisory.tolist()
        dx_list = res_cpu.quantized_dx.tolist()
        dy_list = res_cpu.quantized_dy.tolist()
        init_list = res_cpu.is_initial.tolist()

        grouped_cells: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        for p_i, adv, dx, dy, is_init in zip(
            parent_list, adv_list, dx_list, dy_list, init_list, strict=True
        ):
            if is_init:
                parent = batch_states[p_i]
                counterexamples.append(
                    State(
                        unsafe_partition=parent.unsafe_partition,
                        advisory_seq=[*parent.advisory_seq, adv],
                        quantized_box=[*parent.quantized_box, (dx, dx + 1, dy, dy + 1)],
                    )
                )
            else:
                grouped_cells[(p_i, adv)].add((dx, dy))

        if max_counterexamples is not None and len(counterexamples) >= max_counterexamples:
            return BackreachResult(
                safe=False,
                counterexamples=counterexamples,
                steps=steps,
                states_processed=states_processed,
            )

        # Merge adjacent cells per (parent_idx, next_advisory) and push to depth + 1
        next_bucket = frontier[depth + 1]
        for (p_i, adv), cells in grouped_cells.items():
            parent = batch_states[p_i]
            new_adv_seq = [*parent.advisory_seq, adv]
            for box in merge_cells(cells):
                next_bucket.append(
                    State(
                        unsafe_partition=parent.unsafe_partition,
                        advisory_seq=new_adv_seq,
                        quantized_box=[*parent.quantized_box, box],
                    )
                )

    return BackreachResult(
        safe=len(counterexamples) == 0,
        counterexamples=counterexamples,
        steps=steps,
        states_processed=states_processed,
    )
