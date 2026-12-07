"""Reproduce deep-horizon dual convergence degradation (T=10 vs T=50) and save figure.

Usage:
    uv run plot-deep-horizon
"""

import math
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import torch

from dfqb.dual import DualObjective
from dfqb.dynamics import cumulative_matrices
from dfqb.partitions import UnsafePartition
from dfqb.states import StateBatch

ROOT_DIR = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT_DIR / "figures"


def run_infeasible_dual_trace(
    depth: int,
    steps: int = 80,
    lr: float = 0.1,
) -> list[float]:
    """Perturb a feasible trajectory of length `depth` by shifting two cells by +/-1
    (at t = depth - 10 and t = depth) and record g(beta) across Adam iterations.
    """
    pos_quantum, vel_quantum, theta_quantum_deg = 500.0, 100.0, 1.5
    parts = UnsafePartition.from_quanta(
        pos_quantum=pos_quantum,
        vel_quantum=vel_quantum,
        theta_quantum_deg=theta_quantum_deg,
        v_own_range=(100.0, 200.0),
        v_int_range=(1100.0, 1200.0),
        dtype=torch.float64,
    )

    pid = 0
    base_seq = [4] * 15 + [2] * 25 + [0] * 20
    adv = torch.tensor([base_seq[:depth]], dtype=torch.long)

    th_rad = math.radians(theta_quantum_deg)
    v_own = (parts.quantized_v_own[pid].double() + 0.5) * vel_quantum
    th = (parts.quantized_theta[pid].double() + 0.5) * th_rad
    s0 = torch.tensor(
        [
            parts.x0[pid, 0],
            parts.x0[pid, 1],
            v_own * math.cos(th),
            v_own * math.sin(th),
            parts.x0[pid, 4],
        ],
        dtype=torch.float64,
    )

    M_all = cumulative_matrices(adv, batch_size=1, length=depth, dt=-1.0, dtype=torch.float64)
    traj = torch.einsum("btij,j->bti", M_all, s0)
    qdx = torch.floor(traj[..., 0] / pos_quantum).to(torch.int32)
    qdy = torch.floor(traj[..., 1] / pos_quantum).to(torch.int32)

    # Shift two cells 10 steps apart in opposite directions by +/-1 cell -> infeasible
    qdx[0, max(0, depth - 11)] += 1
    qdx[0, depth - 1] -= 1
    qbox = torch.stack([qdx, qdx + 1, qdy, qdy + 1], dim=-1)

    states = StateBatch(
        unsafe_partition=torch.tensor([pid], dtype=torch.int32),
        advisory_seq=adv,
        quantized_box=qbox,
        batch_size=[1],
    )
    dual = DualObjective.from_batch(
        parts, states, pos_quantum=pos_quantum, batch_size=1, depth=depth, dtype=torch.float64
    )

    opt = torch.optim.Adam(dual.parameters(), lr=lr)
    hist: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        g = dual()
        hist.append(float(g[0].item()))
        (-g.sum()).backward()
        opt.step()
        dual.clamp_betas_()
    return hist


def main() -> None:
    steps = 80
    g_short = run_infeasible_dual_trace(depth=10, steps=steps)
    g_deep = run_infeasible_dual_trace(depth=50, steps=steps)

    first_short = next((i for i, v in enumerate(g_short) if v > 1e-9), None)
    first_deep = next((i for i, v in enumerate(g_deep) if v > 1e-9), None)
    print(f"T=10: first g>0 at step {first_short}")
    print(f"T=50: first g>0 at step {first_deep}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    xs = range(steps)
    (line_short,) = ax.plot(xs, g_short, linewidth=1.3, label=f"$T=10$ (step {first_short})")
    (line_deep,) = ax.plot(xs, g_deep, linewidth=1.3, label=f"$T=50$ (step {first_deep})")
    ax.axhline(0.0, color="C3", linestyle="--", linewidth=1.0, label="$g = 0$")
    ax.axvline(20, color="gray", linestyle=":", linewidth=1.0, label="20-step budget")

    if first_short is not None:
        ax.scatter(
            [first_short], [g_short[first_short]],
            color=line_short.get_color(), edgecolor="white", linewidth=0.8, s=28, zorder=5,
        )
    if first_deep is not None:
        ax.scatter(
            [first_deep], [g_deep[first_deep]],
            color=line_deep.get_color(), edgecolor="white", linewidth=0.8, s=28, zorder=5,
        )

    ax.set_xlim(0, steps - 1)
    ax.set_ylim(-1000, 220)
    ax.set_xlabel("Adam Iteration (lr = 0.1)")
    ax.set_ylabel(r"Dual Objective $g(\beta)$")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.0,
        handlelength=1.6,
    )
    fig.tight_layout(pad=0.25)

    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / "dual_limitation.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "dual_limitation.png", dpi=300, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'dual_limitation.pdf'}")


if __name__ == "__main__":
    main()
