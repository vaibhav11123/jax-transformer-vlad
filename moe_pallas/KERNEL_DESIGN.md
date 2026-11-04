# Fused MoE Pallas — kernel design (Phase 1A)

## 1. Tensors

| Name | Shape | Dtype (headline) | Role |
|------|-------|------------------|------|
| `x_sorted` | `[T, D]` | bf16 | Tokens sorted by expert |
| `w_up` | `[E, D, H]` | bf16 | Per-expert up projection |
| `w_down` | `[E, H, D]` | bf16 | Per-expert down projection |
| `gate_sorted` | `[T]` | bf16 | Token gates (sorted) |
| `group_sizes` | `[E]` | int32 | Tokens per expert |
| `y_sorted` | `[T, D]` | bf16 | Output (sorted) |

Headline: `T=8192, E=256, D=128, H=512` (`E > D`).

## 2. Program map

Static grid (v1):

\[
(E,\ \lceil T / BT \rceil)
\]

Prefix sums:

\[
s_e = \sum_{i=0}^{e-1} \mathrm{group\_sizes}[i]
\]

Program `(e, k)` owns:

\[
t_{\mathrm{start}} = s_e + k\cdot BT,\qquad
n_{\mathrm{valid}} = \min(BT,\ \mathrm{group\_sizes}[e] - k\cdot BT)
\]

If \(n_{\mathrm{valid}} \le 0\), the program is a no-op.

## 3. Hidden-dimension reduction

| Strategy | Decision |
|----------|----------|
| Full-H in one program | **v1 default** |
| Sequential H-loop | Fallback if VMEM cannot hold full-H tiles |
| Split-H + cross-program reduce | Avoid |

## 4. Weight-tile lifecycle (Vlad: keep weights in SRAM across fuse)

Design objective: across **up → ReLU → down** for a token tile, load each needed weight tile from HBM **once** and reuse it for that fused sequence (do not write the full `T×H` activation to HBM).

Preferred sequence:

1. Load up-weight tile for expert `e`
2. `Z = X_tile @ W_up`; `A = ReLU(Z)` in scratch/VMEM
3. Load down-weight tile for expert `e`
4. `Y = (A @ W_down) * gate`; store output tile

Do **not** assume both full `[D,H]` and `[H,D]` matrices always remain resident for all of an expert’s token tiles without a resource check. Exp3 investigates looping multiple token tiles while retaining weights.

Traffic models for analysis: **Ideal** (weights once / expert) · **Tiled** (reload per token tile) · **Measured** (profiler if available).

## 5. Masking

- Empty expert (`group_sizes[e]=0`): all `k` no-ops
- Partial last tile: only first `n_valid` rows contribute
- Grid uses upper bound `ceil(T/BT)`; runtime sizes decide useful work

## 6. Numerics contract

- Prefer float32 accumulation in matmuls where the backend allows; store in the case dtype
- Require \(Y_{\mathrm{Pallas}} \approx Y_{\mathrm{ragged}}\) (same math), not bitwise equality
- Tiny float32 tests use tight atol/rtol; bf16 uses looser tolerances

## 7. First config

- `BT=32` (matches balanced `T/E=32`)
- Full `H=512`, full `D=128`
- `reuse_token_tiles=1` (v1); Exp3 may raise this

## 8. JAX / TPU pin

- October Colab baseline: jax **0.11.2**, TPU v5e / “TPU v5 lite”
- Local CPU may use interpret / fused-JAX path for unit tests
- Headline timing: Colab TPU, same session as re-run `ragged_dot`

## 9. Experiments (historical)

| Exp | Role |
|-----|------|
| Exp1 | Mandatory correct fused kernel |
| Exp2 | Optional BT sweep — **closed for headline** (see §10) |
| Exp3 | Weight residency / multi-tile reuse — **closed for headline** (see §10) |
| Exp4 | Same-session A/B + roofline writeup |

## 10. Frozen balanced control (immutable)

Balanced headline Mosaic path `_fused_moe_mosaic_uniform` is the **control**. Do not silently edit it; experiments are additive variants with distinct labels.

```
control (mosaic_uniform_control):
  BT = tpe = T/E     # headline: 32
  reuse_token_tiles = 1
  n_blocks = 1         # requires BT >= tpe (we set BT = tpe)
```

### Rejected on this workload (do not reopen)

| Hypothesis | Experiment | Observation | Conclusion |
|------------|------------|-------------|------------|
| More tiles/program improve weight reuse | `reuse > 1` + `fori_loop`/`pl.ds` | Mosaic lowering fails (`dynamic_slice`) | Not viable |
| Multi-block grid improves scheduling | `n_blocks > 1` / `BT < tpe` | Fatal DMA `E0200` bounds check | Not viable |
| Static unroll reduces overhead | 2×16 token tiles | Slower than BT=32 | No benefit |
| Gate outside kernel | gate after Mosaic | ≤3% | Deprioritize |
| Pad to larger BT on tpe=32 | BT=64 | Neutral/slower | Reject |

Each expert's single token tile is processed within one program. The up and down weight tiles are consumed within the same fused execution, avoiding materialisation of the intermediate activation in HBM. This does **not** establish that the entire expert's weight matrices remain resident simultaneously in VMEM throughout execution. Extra token-tile reuse is not the bottleneck on this workload (see rejected table above).

### Execution paths (do not conflate in CSV / prose)

| Label | Implementation | Purpose |
|-------|----------------|---------|
| `mosaic_uniform_control` | `_fused_moe_mosaic_uniform` | Frozen balanced TPU control |
| `pallas_fused_jax` / `jax_fallback` | `_fused_moe_jax` | JAX fallback / CPU interpret |
| `mosaic_worklist` | worklist Mosaic | Non-uniform TPU experimental path |

Always tag results with `fused_path` so JAX fallback is never attributed to Mosaic.

### MXU shape note

TPU v5e MXU is 128×128. Headline \(M=32\) gives \(M/128=25\%\) as a **logical row-to-MXU-dimension ratio**, not measured MXU utilisation. The shape-efficiency sweep and interpretation are in **§11**. Hardware MXU utilisation remains **unconfirmed** without profiler evidence.

### Prefetch note

Frozen grid is one program per expert, one tile. Prefetch of a “next expert” inside that program is not a natural fit; only in-program overlap under the existing structure is in scope. Do not redesign the grid solely to exercise prefetch.

## 11. Historical shape-efficiency measurements

Cite `run_id=20261104T175847Z` / `results/shape_sweep.csv`. Same session; `E=256`, `D=128`, `H=512` bf16; balanced; **`BT = T/E`** (keeps `n_blocks=1`); same routing seeds. Changing \(T\) also changes FLOPs, traffic, and overhead — \(S(T)\) alone is not an MXU util measurement.

| Tokens/expert | BT | Projection speedup | Full speedup |
|---------------|----|--------------------|--------------|
| 32 | 32 | 1.121× | 1.136× |
| 64 | 64 | 1.061× | 1.117× |
| 128 | 128 | 1.061× | 1.111× |

**Interpretation:** Increasing \(M\) did not improve Pallas’s relative performance against `ragged_dot`. The hypothesis that small-\(M\) inefficiency was the dominant, Pallas-specific limitation is **not supported**. MXU underutilisation itself remains **unconfirmed** (no hardware utilisation %).

## 12. Skewed-routing implementation and results

**Diagnosis:** Early skewed rows labeled as Mosaic were often the **JAX fallback**, which iterated \(E\times\lceil T/BT\rceil\) (mostly empty) tile slots. Tightening to \(\sum_e\lceil n_e/BT\rceil\) cut latency sharply and confirmed excess iteration—not a Mosaic launch storm.

**Worklist Mosaic** (`mosaic_worklist`): compact useful tiles; kernel-only A/B was competitive with `ragged_dot` (~1.02–1.04× on proj). End-to-end pack + scatter remained slower than ragged. Balanced **`mosaic_uniform_control` was left unchanged**.

Numbers: `results/comparison.csv` and README “Skewed scheduling fix”. Always use `fused_path` when citing.

## 13. Compiler investigation and GMM research

### Lowering observations (qualified)

On jax **0.11.2** / Colab TPU v5e (`results/compiler_inspect/notes.md`):

- `jax_ragged_dot_use_ragged_dot_instruction = True`.
- Timed ragged StableHLO contains **`chlo.ragged_dot`**. That is strong evidence of a specialised ragged op at the **StableHLO** level; it does **not** by itself establish every detail of final TPU machine execution.
- Fused Pallas control is observed to lower via **`stablehlo.custom_call @tpu_custom_call`**. Treat that as the observed Pallas/TPU custom-call lowering, not a complete identification of the entire execution stack.
- `--xla_mosaic_dump_to` produced **0 dump files** on this runtime — Mosaic pass dumps unavailable. Compiler IR ≠ hardware MXU utilisation %.

Checklist attempted: matrix ops, padding/tiles, relayouts/transpose fusion, VMEM/spills, scheduling. Without Mosaic dumps, several items remain opaque.

### Megablox / GMM (research context only)

See `results/gmm_comparison.md`. GMM provides **grouped matrix multiplication**; using GMM twice for up and down does **not** automatically fuse up → activation → down into one MoE program or eliminate intermediate activation materialisation. Ironwood/Tokamax performance material is TPU7x-oriented and does not transfer to v5e.

**Decision:**

- **Exercise 3:** No GMM implementation required — beat `ragged_dot` via fusion and explain the measured speedup.
- **Close-out:** Keep specialised `ragged_dot` as the comparison baseline; GMM deferred.
- **Future:** GMM×2+ReLU vs fused Pallas only as a separate controlled experiment.

> Megablox GMM is a relevant alternative grouped-matmul implementation, but the current evidence does not justify replacing the specialised `jax.lax.ragged_dot` baseline. The shape sweep provides no evidence that our relative performance gap is primarily caused by small-M inefficiency. The principal contribution of the custom Pallas implementation remains fusion of the up-projection, activation and down-projection, avoiding intermediate activation materialisation. GMM replacement is therefore deferred; it may be revisited as a separate, controlled experiment.

## 14. Final benchmark methodology and acceptance criteria

- **Same-session A/B** on Colab TPU v5e; identical tensors/routing; exclude compile; median of repeats.
- **`proj`** = kernel diagnostic; **`full`** = acceptance / forward-pass claim.
- Control immutable (`mosaic_uniform_control`); variants additive only.
- Promotion: ≥5% `proj` vs same-session control beyond noise; **`full` must not regress**; numerical match required. Measured nulls are valid closes.
- **Headline speedup:** cite `results/final_ab_summary.json` and frozen figure `figures/latency_closeout.png` for a single same-session run (`20261104T180210Z`: proj **1.21×**, full **1.09×`). The ~1.1–1.25× band across historical runs is a **range**, not one universal guarantee.
- Idealized fusion traffic ratio ≈ **1.24×** (analytical estimate of removing \(T\times H\) write+read — **not** measured HBM). Measured full-forward speedup is **1.09×**; do not equate the estimate with observed latency. Story is fusion/traffic, not an MXU-packing win.
- 1.5× / 2× / 3× latency lines on figures are **reference targets**, not claims.
