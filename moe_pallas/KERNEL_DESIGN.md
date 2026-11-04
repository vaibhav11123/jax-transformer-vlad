# Fused MoE Pallas — Kernel Design and Investigation

Engineering record for Exercise 3: how the kernel works, what was tried, what failed, and why the final design was selected. For the short entry point (headline results + reproduce), see [`README.md`](README.md).

---

## 1. Problem Formulation

### Tensor Shapes

| Name | Shape | Dtype (headline) | Role |
|------|-------|------------------|------|
| `x_sorted` | `[T, D]` | bf16 | Tokens sorted by expert |
| `w_up` | `[E, D, H]` | bf16 | Per-expert up projection |
| `w_down` | `[E, H, D]` | bf16 | Per-expert down projection |
| `gate_sorted` | `[T]` | bf16 | Token gates (sorted) |
| `group_sizes` | `[E]` | int32 | Tokens per expert |
| `y_sorted` | `[T, D]` | bf16 | Output (sorted) |

Headline: $T=8192$, $E=256$, $D=128$, $H=512$ ($E > D$). The exercise statement uses $F > D$; here $E \equiv F$.

Correctness / unit tests: `T=32, E=4, D=8, H=16`, float32.

### MoE Computation

Top-1 MoE MLP: up $D \to H$, ReLU, down $H \to D$. Balanced load: $T_e \approx T/E$.

**FLOPs** (2 per MAC): $4TDH = 2.147\times 10^9$ at the headline shape.

Unfused intermediate (write+read of $T \times H$): $\Delta B = 2bTH$ under usual assumptions — fusion can remove that traffic.

Idealized HBM traffic / arithmetic intensity (weights read **once** — optimistic; real `ragged_dot` may reload tiles):

```math
B_{\mathrm{unfused}} \approx b(2TD + 2TH + 2EDH),\quad
AI_{\mathrm{unfused}} \approx \frac{2/b}{1/H+1/D+E/T}
```

```math
B_{\mathrm{fused}} \approx b(2TD + 2EDH),\quad
AI_{\mathrm{fused}} \approx \frac{2/b}{1/H+E/T}
```

These are **estimates**, not measured HBM. With bf16 ($b=2$) at the headline shape: $AI_{\mathrm{unfused}}\approx 24.4$, $AI_{\mathrm{fused}}\approx 30.1$ FLOPs/byte. Idealized traffic $B_u\approx 88.1$ MB, $B_f\approx 71.3$ MB $\Rightarrow$ fusion traffic ratio $\approx 1.24\times$. Intermediate alone ($T \times H$ write+read) $\approx 16.8$ MB.

**SRAM / tiling caveat:** $2EDH = 33{,}554{,}432$ elements $\approx$ **64 MiB** at bf16 (all experts’ up+down). A practical fused kernel must **tile** a working set; do not assume all expert weights fit in VMEM at once.

TPU v5e peaks $\sim 197$ TFLOP/s, $\sim 819$ GB/s $\Rightarrow$ ridge $\approx 240$ FLOP/byte. Ideal fused $AI_f\approx 30.1$ sits memory-side of the ridge $\Rightarrow$ memory floor $\approx 0.087$ ms; compute floor $\approx 0.011$ ms. Measured latencies ($\sim 0.3$–$0.4$ ms) sit well above that floor.

### Correctness Contract

- Prefer float32 accumulation in matmuls where the backend allows; store in the case dtype.
- Require $Y_{\mathrm{Pallas}} \approx Y_{\mathrm{ragged}}$ (same math), not bitwise equality.
- Tiny float32 tests use tight atol/rtol; bf16 uses looser tolerances.
- Float32 oracle checks set matmul precision to `highest`, then restore `default` before bf16 timing.

Pin: Colab TPU headline timings used jax **0.11.2**, device `TPU v5 lite` / v5e. Local CPU may use interpret / fused-JAX for unit tests.

---

## 2. Initial Kernel Design

**This section is the initial / v1 design.** It is not the frozen control description (§3).

### Program Grid

Static grid (v1):

```math
(E,\ \lceil T / BT \rceil)
```

### Expert-to-Token Mapping

Prefix sums:

```math
s_e = \sum_{i=0}^{e-1} \mathrm{group\_sizes}[i]
```

Program `(e, k)` owns:

```math
t_{\mathrm{start}} = s_e + k\cdot BT,\qquad
n_{\mathrm{valid}} = \min(BT,\ \mathrm{group\_sizes}[e] - k\cdot BT)
```

If $n_{\mathrm{valid}} \le 0$, the program is a no-op.

**Panel A** — general/initial tile story (`group_sizes` → token range → tiles → programs):

```mermaid
flowchart TB
  GS["group_sizes + prefix"] --> Range["token range for e"]
  Range --> T0["tile k=0"]
  Range --> T1["tile k=1"]
  Range --> Tlast["tile k last"]
  T0 --> P0["program e,0"]
  T1 --> P1["program e,1"]
  Tlast --> Plast["program e,k_last"]
```

**Panel B** — **implemented** balanced control (`grid=(E,1)`, `BT=tpe`, `reuse=1`). Do not conflate with Panel A:

```mermaid
flowchart LR
  Ctrl["BT = tpe, reuse=1"] --> Grid["grid = E x 1"]
  Grid --> Ponly["program e,0"]
  Ponly --> Tile["one full tile"]
```

### Masking

- Empty expert (`group_sizes[e]=0`): all `k` no-ops.
- Partial last tile: only first `n_valid` rows contribute.
- Grid uses upper bound $\lceil T/BT\rceil$; runtime sizes decide useful work.

### Hidden-Dimension Strategy

| Strategy | Decision |
|----------|----------|
| Full-H in one program | **v1 default** |
| Sequential H-loop | Fallback if VMEM cannot hold full-H tiles |
| Split-H + cross-program reduce | Avoid |

### Weight-Tile Lifecycle

Design objective: across **up → ReLU → down** for a token tile, load each needed weight tile from HBM **once** and reuse it for that fused sequence (do not write the full $T \times H$ activation to HBM).

Preferred sequence:

1. Load up-weight tile for expert `e`
2. `Z = X_tile @ W_up`; `A = ReLU(Z)` in scratch (inside the fused program)
3. Load down-weight tile for expert `e`
4. `Y = (A @ W_down) * gate`; store output tile

Do **not** assume both full `[D,H]` and `[H,D]` matrices always remain resident for all of an expert’s token tiles without a resource check. Multi-tile reuse (`reuse_token_tiles>1`) was investigated and **closed** for the headline (§7).

Traffic models for analysis: **Ideal** (weights once / expert) · **Tiled** (reload per token tile) · **Measured** (profiler if available).

First config targets: `BT=32` (balanced `T/E`), full `H=512`, full `D=128`, `reuse_token_tiles=1`.

---

## 3. Final Implementation

**This section is the frozen / final implementation.** Do not conflate with the initial static-grid description in §2.

### Frozen Balanced Control

Balanced headline Mosaic path `_fused_moe_mosaic_uniform` is the **control**. Do not silently edit it; experiments are additive variants with distinct labels.

```
control (mosaic_uniform_control):
  BT = tpe = T/E     # headline: 32
  reuse_token_tiles = 1
  n_blocks = 1         # requires BT >= tpe (we set BT = tpe)
```

With `reuse=1`, **one program ↔ one token tile** per expert on the balanced headline. BlockSpecs map each program to that expert’s up/down weight blocks; the program processes its assigned tile. The intermediate activation remains inside the fused program rather than a full $T \times H$ HBM tensor.

This does **not** establish that the entire expert’s weight matrices remain resident simultaneously in VMEM throughout execution.

```mermaid
flowchart LR
  HBM[(HBM)]
  Prog(["Fused Pallas program"])
  Act["A intermediate"]
  Ghost["Z[T,H] unfused ghost"]
  HBM -->|"load X tile"| Prog
  HBM -->|"load W_up"| Prog
  HBM -->|"load W_down"| Prog
  HBM -->|"load gate"| Prog
  Prog --> Act
  Act --> Prog
  Prog -->|"store Y tile"| HBM
  Prog -.->|"avoided write/read"| Ghost
```

Solid edges = loads/stores performed. Dashed edge = avoided unfused $Z \in \mathbb{R}^{T \times H}$ HBM materialization (including `gate_sorted` in the fused path). Not a claim of full-matrix VMEM residency.

### Mosaic Execution Path

On TPU, the balanced control lowers via Mosaic (`pl.pallas_call`). Observed StableHLO includes `stablehlo.custom_call @tpu_custom_call` (compiler inspection, §6).

Public API:

```python
from moe_pallas import TileConfig, fused_moe_projections, moe_pallas, moe_ragged

y = fused_moe_projections(
    x_sorted, w_up, w_down, gate_sorted, group_sizes,
    tile_cfg=TileConfig(bt=32, reuse_token_tiles=1),
)
```

### JAX Fallback

If Mosaic lowering fails (or `force_jax=True` / non-TPU), the fused JAX residency twin runs. CPU unit tests use `interpret=True`.

| Label | Implementation | Purpose |
|-------|----------------|---------|
| `mosaic_uniform_control` | `_fused_moe_mosaic_uniform` | Frozen balanced TPU control |
| `pallas_fused_jax` / `jax_fallback` | `_fused_moe_jax` | JAX fallback / CPU interpret |
| `mosaic_worklist` / `mosaic_worklist_*` | worklist Mosaic | Non-uniform TPU experimental path |

Always tag CSV rows with `fused_path` so JAX fallback is never attributed to Mosaic. Early skewed rows labeled `pallas_fused` were often **mislabeled JAX fallback** — do not cite them as Mosaic.

### Worklist Implementation

For **skewed** (non-uniform) routing only: compact worklist Mosaic gathers useful tiles. Balanced **`mosaic_uniform_control` was left unchanged**. Kernel-only worklist A/B was competitive with `ragged_dot` (~1.02–1.04× on proj); end-to-end pack + scatter remained slower. See §6.

---

## 4. Design Decisions

### Tile Size

Headline control uses `BT = tpe = 32`. Larger BT on the balanced control was neutral or slower in early A/B (`054803Z`). Pad-to-larger-BT rejected (§7).

### Token Reuse

Control locks `reuse_token_tiles=1`. `reuse>1` with `fori_loop`/`pl.ds` failed Mosaic lowering (`dynamic_slice`) — closed (§7).

### Number of Blocks

Control locks `n_blocks=1`. `n_blocks>1` / `BT < tpe` hit fatal DMA `E0200` — closed (§7).

### Memory and VMEM Considerations

- Fusion goal: avoid materialising full $T\times H$ in HBM.
- Weight tiles are consumed within the fused program sequence; no claim of full-expert dual-matrix VMEM residency for the expert lifetime.
- Prefetch of a “next expert” is not a natural fit under one-tile-per-expert control; extra prefetch variants were structural nulls (§7).
- H-dimension pipeline gated: no dump/shape evidence of H-VMEM pressure.

TPU v5e MXU is $128 \times 128$. Headline $M=32$ gives $M/128=25\%$ as a **logical row-to-MXU-dimension ratio**, not measured MXU utilisation. Shape sweep (§6) does not support small-$M$ as the dominant Pallas-specific limitation.

Historical experiment roles: Exp1 correctness; Exp2 BT sweep (closed for headline); Exp3 multi-tile reuse (closed); Exp4 same-session A/B + writeup.

---

## 5. Benchmark Methodology

### Same-Session A/B

1. One process / one TPU session (Colab TPU v5e, jax 0.11.2).
2. Identical tensors, routing, gates for ragged and Pallas.
3. Exclude compile; median of repeats (`warmup=10`, `repeats=50`).
4. Speedup $= t_{\mathrm{ragged}} / t_{\mathrm{Pallas}}$.

### Timing Scopes

| Scope | Meaning |
|-------|---------|
| `proj` | Jitted projections + gate (tokens already sorted) — kernel diagnostic |
| `full` | Jitted end-to-end (sort/restore + projections) — forward-pass claim |
| `sort` | Jitted sort + restore only (no GEMMs) |

`make_routing` / expert-id generation is **outside** the timed region. Each grid stamps a UTC `run_id`. Append-only CSVs. `--figure` writes `figures/latency.png` (working); frozen figure is `figures/latency_closeout.png`.

Optional lab grids (not headline):

```bash
python -m moe_pallas.benchmark --kernel both --bt 32,64,128 --reuse 1,2 --figure
python -m moe_pallas.benchmark --kernel baseline --sessions 3
python -m moe_pallas.benchmark --kernel both --tiny --bt 8,16 --reuse 1,2 --figure
```

### Acceptance Criteria

- Control immutable (`mosaic_uniform_control`); variants additive only.
- Promotion: ≥5% `proj` vs same-session control beyond noise; **`full` must not regress**; numerical match required. Measured nulls are valid closes.
- Headline citation: `results/final_ab_summary.json` + `figures/latency_closeout.png`, run_id `20261104T180210Z` (proj **1.21×**, full **1.09×**). Historical band ~1.1–1.25× is a **range**, not one guarantee.
- Idealized traffic ≈ **1.24×** is analytical — **not** measured HBM. Measured full-forward is **1.09×**.
- 1.5× / 2× / 3× lines on figures are **reference targets**, not claims.

---

## 6. Performance Investigation

### Historical Baseline

**October ragged-only** (`run_id=20261029T091150Z`), TPU v5e, bf16, headline shape:

| routing | scope | median_ms | std_ms |
|---------|-------|-----------|--------|
| balanced | full | 0.416 | 0.010 |
| balanced | proj | 0.418 | 0.018 |
| skewed | full | 0.454 | 0.015 |
| skewed | proj | 0.421 | 0.010 |

Effective throughput at balanced proj 0.418 ms ≈ **5.14 TFLOP/s** (FLOPs / wall-time $t$; not measured util). Follow-up sort-scope / multi-session run_ids: `20261029T092502Z`, `…507Z`, `…512Z`, fresh VM `…092820Z`. Skewed `full` slower than balanced `full` reproduces (~0.45–0.46 vs ~0.41–0.44 ms). `sort` alone ~0.17–0.23 ms — not additive with `proj` to explain `full`.

**Early fused A/B** (`run_id=20261104T054803Z`) — historical, **not** the submission headline:

| kernel | bt | reuse | proj median_ms | speedup |
|--------|----|-------|----------------|---------|
| ragged | — | — | 0.374 | 1.00× |
| pallas fused | 32 | 1 | 0.317 | 1.18× |
| pallas fused | 64 | 1 | 0.349 | 1.07× |

Balanced `full` at bt=64 that session: 0.360 vs 0.450 ms → 1.25×. Skewed rows in that early run labeled `pallas_fused` were often **JAX fallback** — do not cite as Mosaic.

**Local CPU** (`20261104T052754Z`): interpret-mode Pallas on tiny shapes is slower than `ragged_dot` (no TPU MXU). Correctness + harness only.

### Shape-Efficiency Sweep

Cite `run_id=20261104T175847Z` / `results/shape_sweep.csv`. Same session; `E=256`, `D=128`, `H=512` bf16; balanced; **`BT = T/E`** (keeps `n_blocks=1`); same routing seeds. Changing $T$ also changes FLOPs, traffic, and overhead — $S(T)$ alone is not an MXU util measurement.

| T | BT | scope | ragged ms | pallas ms | S(T) |
|---|----|-------|-----------|-----------|------|
| 8192 | 32 | proj | 0.374 | 0.334 | **1.12×** |
| 16384 | 64 | proj | 0.418 | 0.394 | **1.06×** |
| 32768 | 128 | proj | 0.429 | 0.404 | **1.06×** |
| 8192 | 32 | full | 0.423 | 0.373 | **1.14×** |
| 16384 | 64 | full | 0.484 | 0.433 | **1.12×** |
| 32768 | 128 | full | 0.699 | 0.629 | **1.11×** |

**Interpretation:** Increasing $M$ did not improve Pallas’s relative performance against `ragged_dot`. The hypothesis that small-$M$ inefficiency was the dominant, Pallas-specific limitation is **not supported**. MXU underutilisation remains **unconfirmed** (no hardware utilisation %).

### Balanced vs Skewed Routing

**Diagnosis:** Early skewed TPU often used `_fused_moe_jax` iterating $E \times \lceil T/\mathrm{BT}\rceil$ (mostly empty). Headline skew (`seed=4`): expert0 $\approx 50\%$ of tokens; tightening to $\sum_e\lceil n_e/\mathrm{BT}\rceil$ cut latency sharply ($\sim 171\times$ fewer slots).

**Force-JAX confirmation** (`20261104T171720Z`): skewed full BT=32 jax ~1.634 ms (was ~28 ms before bound fix).

**Worklist Mosaic** (`20261104T172235Z`):

| routing | scope | path | ragged | pallas | speedup |
|---------|-------|------|--------|--------|---------|
| balanced | full BT=32 | mosaic uniform | 0.425 | 0.341 | **1.25×** |
| skewed | proj (kernel) BT=32 | `mosaic_worklist_kernel` | 0.408 | 0.400 | **1.02×** |
| skewed | proj (kernel) BT=64 | `mosaic_worklist_kernel` | 0.408 | 0.393 | **1.04×** |
| skewed | proj_e2e BT=32 | pack+kernel+scatter | 0.408 | 1.625 | 0.25× |
| skewed | full BT=64 | worklist full | 0.478 | 1.309 | 0.37× |

Skewed **kernel-only** meets/beats `ragged_dot`; **end-to-end** still pays pack/scatter — **not** a full forward-pass win. Diagnostics: `python -m moe_pallas.diagnose_routing`.

### Compiler Inspection

On jax **0.11.2** / Colab TPU v5e (`results/compiler_inspect/notes.md`):

- `jax_ragged_dot_use_ragged_dot_instruction = True`.
- Timed ragged StableHLO contains **`chlo.ragged_dot`** (specialised at StableHLO level — not a full machine-exec claim).
- Fused Pallas control observed as **`stablehlo.custom_call @tpu_custom_call`**.
- `--xla_mosaic_dump_to` produced **0 dump files** — Mosaic pass dumps unavailable. Compiler IR ≠ hardware MXU %.

### Bottleneck Assessment

Evidence: idealized $AI_{\mathrm{unfused}}\approx 24.4$; measured proj latency ~0.39–0.44 ms historically (~5.1 TFLOP/s effective); one raw profiler trace exists (`profile_20261029T092501Z`) without ridge/stall analysis.

**Not enough** to claim the baseline is strictly memory-bound from AI alone. $E>D$ alone does not prove memory-bound. Relative win vs specialised `ragged_dot` tracks fusion traffic (estimate ~1.24×; measured full **1.09×**), not an MXU-packing leap.

---

## 7. Rejected Optimizations

Do not reopen on this workload:

| Hypothesis | Experiment | Observation | Conclusion |
|------------|------------|-------------|------------|
| More tiles/program improve weight reuse | `reuse > 1` + `fori_loop`/`pl.ds` | Mosaic lowering fails (`dynamic_slice`) | Not viable |
| Multi-block grid improves scheduling | `n_blocks > 1` / `BT < tpe` | Fatal DMA `E0200` | Not viable |
| Static unroll reduces overhead | 2×16 token tiles | Slower than BT=32 | No benefit |
| Gate outside kernel | gate after Mosaic | ≤3% | Deprioritize |
| Pad to larger BT on tpe=32 | BT=64 | Neutral/slower | Reject |
| Larger M fixes Pallas-only MXU waste | Shape sweep T=8k→32k, `BT=T/E` | $S(T)$ flat | MXU packing redesign not justified |
| Stored `W_down` transpose | additive layout variant | ~0% `proj`; `full` worse | Reject |
| `fuse_transposed_lhs_in_matmul` | CompilerParams flag | `proj` **slower** | Reject |
| Extra in-program prefetch | `pltpu` async APIs | Structural null under one-tile/expert grid | Stop |
| H-dimension pipeline | gated | No dump/shape evidence of H-VMEM pressure | Skipped |

---

## 8. Alternative Approaches

### Megablox / GMM

See `results/gmm_comparison.md`. GMM provides **grouped matrix multiplication**; using GMM twice for up and down does **not** automatically fuse up → activation → down into one MoE program or eliminate intermediate activation materialisation. Ironwood/Tokamax material is TPU7x-oriented and does not transfer to v5e.

### Why It Was Deferred

- **Exercise 3:** No GMM implementation required — beat `ragged_dot` via fusion and explain the measured speedup.
- Baseline already specialises to `chlo.ragged_dot` at StableHLO; shape sweep does not support small-M as the primary gap.
- Principal contribution of custom Pallas remains fusion (avoid intermediate HBM materialisation). GMM×2+ReLU vs fused Pallas may be a **separate** controlled experiment later.

---

## 9. Final Conclusions

### What Worked

- Fused MoE Pallas kernel for $E>D$, numerically matched to `ragged_dot`.
- Same-session measurable speedup vs specialised `ragged_dot`: **1.21× proj / 1.09× full** at `20261104T180210Z`.
- Explanation: avoid materialising intermediate $T \times H$ in HBM; idealized traffic estimate $\sim 1.24\times$ (not a measured HBM counter).

### What Did Not

- BT×reuse / multi-block / layout / prefetch-without-redesign do **not** unlock 2×/3× here.
- Skewed worklist kernel ≈ ragged; e2e pack/scatter still slower.
- Small-M MXU packing as the dominant Pallas-specific story: **not supported**.

### Limitations

- No Mosaic pass dumps on this Colab runtime; no hardware MXU util %.
- Absolute util modest vs roofline floors; relative win is the credible claim.
- Historical band ~1.1–1.25× is a range across configs/sessions, not one universal guarantee.

### Final Benchmark Reference

| Config | proj ms | full ms | speedup |
|--------|---------|---------|---------|
| `ragged_dot` | 0.400 | 0.432 | 1.00× |
| Frozen Pallas control | **0.331** | **0.396** | **1.21× proj / 1.09× full** |

- run_id: `20261104T180210Z`
- Control: `mosaic_uniform_control` (`BT=32`, `reuse=1`)
- Summary: `results/final_ab_summary.json`
- Figure: `figures/latency_closeout.png`
- Reference lines from ragged **full** (not claims): 1.5× → 0.288 ms · 2× → 0.216 ms · 3× → 0.144 ms

**We do not claim 2× or 3×.** Measured nulls are results — Exercise 3 is closed without another kernel family.
