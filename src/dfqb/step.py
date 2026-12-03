from collections.abc import Sequence

from tensordict import TensorClass
import torch
from torch import Tensor

from dfqb.dual import DualObjective
from dfqb.dynamics import backstep_quantized_box, quantized_box_rho_min
from dfqb.networks import ACASXU_MAX_RHO, AcasXuNet, quantized_box_to_network_input
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch


class StepResult(TensorClass):
    """Feasible 1-step backreach delta transitions (stays on GPU until caller flushes to CPU)."""

    parent_idx: Tensor     # (S,) int32 index into input StateBatch
    next_advisory: Tensor  # (S,) uint8 candidate alpha_prevprev in 0..4
    quantized_dx: Tensor   # (S,) int32 cell x index at depth + 1
    quantized_dy: Tensor   # (S,) int32 cell y index at depth + 1
    is_initial: Tensor     # (S,) bool: rho_min > 60760 (feasible counterexample)


def _empty_step_result(device: torch.device | str | None) -> StepResult:
    return StepResult(
        parent_idx=torch.empty(0, dtype=torch.int32, device=device),
        next_advisory=torch.empty(0, dtype=torch.uint8, device=device),
        quantized_dx=torch.empty(0, dtype=torch.int32, device=device),
        quantized_dy=torch.empty(0, dtype=torch.int32, device=device),
        is_initial=torch.empty(0, dtype=torch.bool, device=device),
        batch_size=[0],
    )


def backreach_step(
    partitions: UnsafePartition,
    states: StateBatch,
    nets: Sequence[AcasXuNet],
    pos_quantum: float,
    vel_quantum: float,
    theta_quantum_deg: float,
    batch_size: int,
    depth: int,
    dual_steps: int = 20,
    dual_lr: float = 0.1,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> StepResult:
    """Execute one GPU backreachability step from depth to depth + 1.

    Pipeline:
      1. Zonotope 1-step bounding box (backstep_quantized_box)
      2. Enumerate quantized cells & build normalized ACAS Xu inputs
      3. Run 5 networks (alpha_prevprev = 0..4) and filter cmd == expected_cmd
      4. Prune infeasible candidates with DualObjective
    """
    assert len(nets) == 5

    # 1. Zonotope bounding box at depth + 1
    next_box = backstep_quantized_box(
        partitions=partitions,
        states=states,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        depth=depth,
        dtype=dtype,
        device=device,
    )

    # 2. Enumerate cells and prepare network inputs
    cand = quantized_box_to_network_input(
        partitions=partitions,
        states=states,
        quantized_box=next_box,
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        batch_size=batch_size,
        depth=depth,
        dtype=dtype,
        device=device,
    )
    if len(cand) == 0:
        return _empty_step_result(device)

    # 3. Network evaluation & 1st filter: cmd_out == expected_cmd (advisory_seq[:, -1])
    expected_cmd = states.advisory_seq[cand.batch_idx, -1]
    matches = []
    with torch.no_grad():
        for alpha_prevprev in range(5):
            logits = nets[alpha_prevprev](cand.inputs)
            cmd_out = torch.argmin(logits, dim=-1)
            # Outside ACAS Xu operating range (rho > 60760) -> COC (0)
            cmd_out = torch.where(cand.in_range, cmd_out, torch.zeros_like(cmd_out))
            matches.append(cmd_out == expected_cmd)

    match_mask = torch.stack(matches, dim=-1)  # (M, 5)
    cell_idx, next_advisory = match_mask.nonzero(as_tuple=True)
    num_candidates = cell_idx.shape[0]
    if num_candidates == 0:
        return _empty_step_result(device)

    parent_idx = cand.batch_idx[cell_idx]
    quantized_dx = cand.quantized_dx[cell_idx]
    quantized_dy = cand.quantized_dy[cell_idx]

    # 4. 2nd filter: Dual infeasibility pruning
    dual = DualObjective.from_candidates(
        partitions=partitions,
        states=states,
        parent_idx=parent_idx,
        quantized_dx=quantized_dx,
        quantized_dy=quantized_dy,
        pos_quantum=pos_quantum,
        parent_batch_size=batch_size,
        num_candidates=num_candidates,
        depth=depth,
        dtype=dtype,
        device=device,
    )

    infeasible = torch.zeros(num_candidates, dtype=torch.bool, device=device)
    opt = torch.optim.Adam(dual.parameters(), lr=dual_lr)
    for _ in range(dual_steps):
        opt.zero_grad()
        g = dual()
        infeasible |= g.detach() > 0.0
        (-g.masked_fill(infeasible, 0.0).sum()).backward()
        opt.step()
        dual.clamp_betas_()

    surv_idx = (~infeasible).nonzero(as_tuple=True)[0]
    if surv_idx.shape[0] == 0:
        return _empty_step_result(device)

    surv_parent = parent_idx[surv_idx].to(torch.int32)
    surv_adv = next_advisory[surv_idx].to(torch.uint8)
    surv_dx = quantized_dx[surv_idx].to(torch.int32)
    surv_dy = quantized_dy[surv_idx].to(torch.int32)

    cell_boxes = torch.stack([surv_dx, surv_dx + 1, surv_dy, surv_dy + 1], dim=-1)
    rho_min = quantized_box_rho_min(cell_boxes, pos_quantum=pos_quantum, dtype=dtype)
    out_of_range = rho_min > ACASXU_MAX_RHO
    is_initial = out_of_range & (surv_adv == 0)

    # Drop non-COC states outside operating range (cannot be valid initial states)
    keep = (~out_of_range) | is_initial
    keep_idx = keep.nonzero(as_tuple=True)[0]
    if keep_idx.shape[0] == 0:
        return _empty_step_result(device)

    return StepResult(
        parent_idx=surv_parent[keep_idx],
        next_advisory=surv_adv[keep_idx],
        quantized_dx=surv_dx[keep_idx],
        quantized_dy=surv_dy[keep_idx],
        is_initial=is_initial[keep_idx],
        batch_size=[keep_idx.shape[0]],
    )
