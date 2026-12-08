# Dual Filtered Quantized State Backreachability

## Setup

Requires Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/seeeturtle/dfqb.git
cd dfqb
uv sync
```

The 45 ACAS Xu ONNX models are loaded from `quantized_nn_backreach/resources/`.

## Reproduce Experiments
- **Full Sec. 4.3 Proof (38,400 cases, $\dot{\tau} \in \{0, -1\}$):**
  ```bash
  uv run bench-sec43
  ```
- **Deep-Horizon Dual Convergence Plot ($T=10$ vs. $T=50$):**
  ```bash
  uv run plot-deep-horizon
  ```
  Saves `figures/dual_limitation.pdf` and `figures/dual_limitation.png`.