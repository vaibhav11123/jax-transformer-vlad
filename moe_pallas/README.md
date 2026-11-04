# Exercise 3 — Fused MoE with Pallas

## 1. Overview

### Exercise Objective

Vlad’s Exercise 3: write a Pallas kernel that beats `jax.lax.ragged_dot` for $F > D$ by fusing the expert up- and down-projections, measure a forward-pass speedup, and explain why. In this implementation $E$ is the expert count and $E \equiv F$ (regime $E > D$).

### Implementation Summary

Top-1 MoE MLP: up $D \to H$, ReLU, down $H \to D$. The unfused baseline runs two `ragged_dot` projections with a full intermediate activation of shape $T \times H$. The fused Pallas Mosaic kernel performs up $\to$ ReLU $\to$ down in one program so that intermediate is not materialised as a full HBM tensor. Headline control: `mosaic_uniform_control` (`BT=32`, `reuse=1`).

---

## 2. Benchmark Results

### Headline Configuration

| Item | Value |
|------|--------|
| run_id | `20261104T180210Z` |
| Workload | `T=8192, E=256, D=128, H=512`, bf16 |
| Device | Colab TPU v5e (`TPU v5 lite`) |
| JAX | `0.11.2` |
| Control | `mosaic_uniform_control`, `BT=32`, `reuse=1` |

### Performance Comparison

| Metric | `ragged_dot` | Fused Pallas | Speedup |
|--------|--------------|--------------|---------|
| Projection (`proj`) | 0.400 ms | 0.331 ms | **1.21×** |
| Full forward (`full`) | 0.432 ms | 0.396 ms | **1.09×** |

`proj` is the kernel diagnostic (tokens already sorted); `full` includes sort/restore and is the forward-pass claim. Across historical runs the speedup band is ~1.1–1.25× — a **range**, not one universal guarantee. Summary: [`results/final_ab_summary.json`](results/final_ab_summary.json).

### Benchmark Figure

![Headline latency comparison](figures/latency_closeout.png)

Frozen figure: [`figures/latency_closeout.png`](figures/latency_closeout.png). (`figures/latency.png` is the working output of `--figure` and may change on a new run.)

---

## 3. Implementation

### MoE Computation

Per expert:

```math
Y = \bigl(\mathrm{ReLU}(X W_{\mathrm{up}})\, W_{\mathrm{down}}\bigr) \odot g.
```

Tokens are sorted by expert; `group_sizes` holds tokens per expert.

### Ragged Dot Baseline

[`ragged_baseline.py`](ragged_baseline.py): two `jax.lax.ragged_dot` calls + ReLU + gate. The intermediate $T\times H$ is written and read in HBM. StableHLO inspection shows specialised **`chlo.ragged_dot`** — this is a strong oracle, not a naive padded GEMM.

```mermaid
flowchart TB
  subgraph unfused["Unfused: two ragged_dot"]
    direction LR
    Ux[X] --> Uup["ragged_dot up"]
    Uup --> Uz["Z[T,H] in HBM"]
    Uz --> Urelu[ReLU]
    Urelu --> Udown["ragged_dot down"]
    Udown --> Uy[Y]
  end
  subgraph fused["Fused: mosaic_uniform_control"]
    direction LR
    Fx[X] --> Fprog(["Pallas up-ReLU-down"])
    Fprog --> Fy[Y]
  end
```

Unfused materialises $Z \in \mathbb{R}^{T \times H}$ in HBM between projections; fused keeps up → ReLU → down inside one Pallas program (ReLU is not eliminated).

### Fused Pallas Kernel

[`pallas_kernel.py`](pallas_kernel.py): `_fused_moe_mosaic_uniform` (control). BlockSpecs map each program to that expert’s up/down weight blocks; with `reuse=1`, one program processes one token tile. Up → ReLU → down stay inside the fused computation.

```mermaid
flowchart LR
  Xin["X tile"] --> Prog(["program e,k"])
  Wup["W_up e"] --> Prog
  Wdn["W_down e"] --> Prog
  Gate["gate_sorted"] --> Prog
  Prog --> Up["up dot"]
  Up --> Relu[ReLU]
  Relu --> Down["down dot"]
  Down --> Mul["times g"]
  Mul --> Yout["Y tile"]
```

$\mathrm{program}(e, k)$ under the frozen control ($\mathrm{BT}=\mathrm{tpe}$, $\mathrm{reuse}=1$, $n_{\mathrm{blocks}}=1$, $\mathrm{grid}=(E,1)$), including `gate_sorted`.

### Routing and Execution

[`routing.py`](routing.py): assign / sort / `group_sizes` / restore. On TPU, Mosaic is preferred; failure falls back to a fused JAX path. CSV column `fused_path` records the path actually used (`mosaic_uniform_control` vs `jax_fallback` vs worklist labels). Early skewed measurements were sometimes mislabeled as Mosaic when they used the JAX fallback — corrected labels are required when citing results.

---

## 4. Reproduction

### Requirements

- Correctness: CPU or any JAX backend; local `requirements.txt` pins jax 0.10.2 for the wider repo.
- Headline performance: Colab TPU v5e with jax/jaxlib **0.11.2**.

### Correctness Tests

From the repository root (does **not** reproduce TPU timings):

```bash
python -m pytest tests/test_moe.py -q
```

### TPU Benchmark

```bash
python -m moe_pallas.benchmark \
    --kernel both \
    --bt 32 \
    --reuse 1 \
    --figure
```

A new run appends new measurements; it does **not** recreate `run_id=20261104T180210Z` or guarantee identical timings. The recorded headline run remains the reference.

### Benchmark Methodology

Same-session A/B: one process, identical tensors/routing, compile excluded, median of repeats. Details: [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §5.

---

## 5. Performance Explanation

### Why Fusion Helps

Fusion avoids materialising and rereading the intermediate $T\times H$ activation in HBM. The baseline’s specialised `ragged_dot` is still beaten on the balanced headline by keeping that intermediate inside the fused Pallas program.

### Memory-Traffic Analysis

A simplified traffic model estimates approximately **1.24×** lower HBM traffic if the intermediate write/read is removed. That is an **analytical estimate**, not a measured HBM counter. Measured full-forward speedup is **1.09×**; projection diagnostic is **1.21×**. Absolute util sits well above idealized roofline floors; the credible story is relative fusion/traffic, not an MXU leap. Equations and AI numbers: [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §1.

### Performance Limitations

- Shape sweep: relative speedup stayed flat as tokens/expert grew — small-$M$ MXU packing is **not** supported as the dominant Pallas-specific limit ([`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §6).
- Skewed routing: worklist Mosaic is ~1.02–1.04× in **kernel-only** measurements; end-to-end pack/scatter remains slower — **not** a full forward-pass win.
- BT×reuse, multi-block, layout, and prefetch variants did not unlock 2×/3× ([`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §7). Mosaic dumps were unavailable on this Colab runtime.
- **We do not claim 2× or 3×.**

---

## 6. Repository Structure

```text
moe_pallas/
  pallas_kernel.py      # fused Mosaic control + fallbacks
  ragged_baseline.py    # two ragged_dot + ReLU (timing oracle)
  routing.py            # assign / sort / group_sizes / restore
  reference.py          # dense oracle (tiny correctness)
  benchmark.py          # same-session A/B → CSV + figure
  KERNEL_DESIGN.md      # design + investigation record
  README.md             # this file
  results/              # comparison.csv, final_ab_summary.json, …
  figures/              # latency_closeout.png (Mermaid diagrams live in this README / KERNEL_DESIGN.md)
```

Supporting probes (`shape_sweep.py`, `diagnose_routing.py`, `compiler_inspect.py`, …) live alongside; see the design doc for how they were used.

---

## 7. Further Technical Details

| Resource | Contents |
|----------|----------|
| [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) | Initial vs final design, methodology, shape/skew/compiler, rejected opts, GMM deferral, conclusions |
| [`results/final_ab_summary.json`](results/final_ab_summary.json) | Frozen headline numbers |
| [`results/comparison.csv`](results/comparison.csv) | Append-only A/B log |
| [`results/shape_sweep.csv`](results/shape_sweep.csv) | Shape-efficiency sweep |
| [`results/gmm_comparison.md`](results/gmm_comparison.md) | Megablox/GMM research note (not implemented) |
| [`results/compiler_inspect/notes.md`](results/compiler_inspect/notes.md) | StableHLO / dump notes |
| [JAX Pallas quickstart](https://docs.jax.dev/en/latest/pallas/quickstart.html) | Pallas programming model |
