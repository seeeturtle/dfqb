"""Reproduce Stanley Bak 2022 Sec 4.3 (38,400 cases).

Usage:
    uv run bench-sec43
"""

import argparse
import gc
from pathlib import Path
import time

import torch

from dfqb.backreach import backreach, load_nets_for_tau
from dfqb.partitions import UnsafePartition
from dfqb.states import State

ROOT_DIR = Path(__file__).resolve().parents[3]
RESOURCES_DIR = ROOT_DIR / "quantized_nn_backreach" / "resources"


def run_one(
    parts: UnsafePartition,
    nets_cache: dict,
    tau_dot: int,
    max_batch_size: int,
    dual_steps: int,
    device: str,
) -> dict:
    init_states = [
        State(unsafe_partition=p_idx, advisory_seq=[a_prev], quantized_box=[])
        for p_idx in range(len(parts))
        for a_prev in range(5)
    ]

    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    res = backreach(
        partitions=parts,
        get_nets=lambda tau_idx: nets_cache[tau_idx],
        pos_quantum=250.0,
        vel_quantum=0.0,
        theta_quantum_deg=1.5,
        tau_dot=tau_dot,
        initial_states=init_states,
        max_batch_size=max_batch_size,
        dual_steps=dual_steps,
        max_counterexamples=None,
        device=device,
    )
    if device == "cuda":
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    else:
        peak_gb = 0.0
    elapsed = time.perf_counter() - t0

    return {
        "tau_dot": tau_dot,
        "max_batch_size": max_batch_size,
        "time_s": elapsed,
        "steps": res.steps,
        "states": res.states_processed,
        "states_per_sec": res.states_processed / elapsed,
        "counterexamples": len(res.counterexamples),
        "peak_vram_gb": peak_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual-steps", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Device: {gpu_name} | PyTorch {torch.__version__}")

    parts = UnsafePartition.from_quanta(
        pos_quantum=250.0,
        vel_quantum=0.0,
        theta_quantum_deg=1.5,
        v_own_range=(200.0, 200.0),
        v_int_range=(185.0, 185.0),
        device=device,
    )
    nets_cache = {
        tau_idx: load_nets_for_tau(RESOURCES_DIR, tau_idx, device=device)
        for tau_idx in range(9)
    }

    # Warmup
    _ = run_one(parts, nets_cache, tau_dot=0, max_batch_size=8192, dual_steps=args.dual_steps, device=device)

    print("\n=== Full Sec 4.3 Proof (38,400 cases: tau_dot=0 + tau_dot=-1) ===")
    for bs in (32768, 65536, 131072, 262144):
        r0 = run_one(parts, nets_cache, tau_dot=0, max_batch_size=bs, dual_steps=args.dual_steps, device=device)
        r1 = run_one(parts, nets_cache, tau_dot=-1, max_batch_size=bs, dual_steps=args.dual_steps, device=device)
        tot = r0["time_s"] + r1["time_s"]
        vram = max(r0["peak_vram_gb"], r1["peak_vram_gb"])
        print(
            f"B_max={bs:6d} | tau_dot=0: {r0['time_s']:6.2f}s | tau_dot=-1: {r1['time_s']:6.2f}s "
            f"| TOTAL: {tot:6.2f}s | VRAM: {vram:.2f}GB | vs 128-vCPU(60.6s): {60.6/tot:.2f}x"
        )


if __name__ == "__main__":
    main()
