# Exercise 3 — MoE fused Pallas + `ragged_dot` baseline

This implementation fuses the expert up-projection, ReLU activation and down-projection in a Pallas Mosaic kernel. It is benchmarked against an unfused `jax.lax.ragged_dot` baseline using the same inputs and execution environment.

The exercise statement uses \(F>D\); in this implementation \(E\) denotes the expert count and corresponds to \(F\). Code and CSVs use only `E` / `expert_count`.

## Results

Headline same-session run: `20261104T180210Z`

- Workload: `T=8192, E=256, D=128, H=512`, bf16
- Device: Colab TPU v5e
- JAX: `0.11.2`
- Control: `mosaic_uniform_control`, `BT=32`, `reuse=1`
- Projection speedup (`proj`): **1.21×** (0.400 → 0.331 ms)
- Full forward-pass speedup (`full`): **1.09×** (0.432 → 0.396 ms)

Frozen submission figure: [`figures/latency_closeout.png`](figures/latency_closeout.png).  
(`figures/latency.png` is the working output of `--figure` and may change on a new run.)

Design + experimental close-out: [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §§10–14. Across historical runs the speedup band is ~1.1–1.25× — a **range**, not one universal guarantee.

## Reproduce

Correctness (CPU / any backend — does **not** reproduce headline timings):

```bash
python -m pytest tests/test_moe.py -q
```

Headline performance comparison — Colab TPU v5e with jax/jaxlib **0.11.2**, same workload and control as above:

```bash
python -m moe_pallas.benchmark --kernel both --bt 32 --reuse 1 --figure
```

A new run appends new measurements; it does **not** recreate `run_id=20261104T180210Z` or guarantee identical timings. The recorded headline run (and [`results/final_ab_summary.json`](results/final_ab_summary.json)) remains the reference.

## Why fusion helps

The unfused baseline materialises an intermediate activation of shape \(T \times H\) between its two projections. The fused Pallas program keeps this intermediate within the fused computation, avoiding the full intermediate HBM write/read round-trip.

BlockSpecs map each program to that expert’s up/down weight blocks; the program then processes its assigned token tile(s). With `reuse=1` (control), one program ↔ one token tile.

A simplified memory-traffic model estimates approximately **1.24×** lower traffic. That is an analytical estimate, not a measured HBM counter. The observed full-forward speedup is **1.09×**; projection-scope diagnostic is **1.21×**. Actual performance also depends on computation, memory behaviour, and compiler lowering. See [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §§11–14 (shape sweep / GMM deferred).

## Layout

```text
moe_pallas/
  pallas_kernel.py      # fused up→ReLU→down (control: mosaic_uniform_control)
  ragged_baseline.py    # two ragged_dot + ReLU (timing oracle)
  routing.py            # assign / sort / group_sizes / restore
  reference.py          # dense einsum oracle (tiny only)
  benchmark.py          # same-session A/B → comparison.csv + figure
  KERNEL_DESIGN.md      # design locks + §§10–14 close-out
  README.md             # this file
  # probes (supporting; not the headline path)
  shape_sweep.py  diagnose_routing.py  compiler_inspect.py
  bottleneck_probe.py  layout_prefetch_probe.py
  results/  figures/
```

---

## Lab notebook (historical detail)

## Shapes

| Role | T | E | D | H | dtype |
|------|---|---|---|---|-------|
| Correctness / unit tests | 32 | 4 | 8 | 16 | float32 |
| Headline profile | 8192 | 256 | 128 | 512 | bfloat16 |

Headline satisfies `E > D`. First locked TPU baseline: **`run_id=20261029T091150Z`** (Colab `--tpu v5e1`, device `TPU v5 lite`, jax `0.11.2`). Later `run_id`s are reproducibility / `sort`-scope follow-ups; the CSV is append-only.

## Math (idealized estimates)

Top-1 MoE MLP: up `D→H`, ReLU, down `H→D`. Balanced load: \(T_e \approx T/E\).

**FLOPs** (2 per MAC): \(4TDH\).

**Unfused intermediate** (write+read of \(T\times H\)): \(\Delta B = 2bTH\) under the usual assumptions — fusion can remove that traffic.

Idealized HBM traffic / arithmetic intensity (weights read **once** — optimistic; real `ragged_dot` may reload tiles):

\[
B_{\mathrm{unfused}} \approx b(2TD + 2TH + 2EDH),\quad
AI_{\mathrm{unfused}} \approx \frac{2/b}{1/H+1/D+E/T}
\]

\[
B_{\mathrm{fused}} \approx b(2TD + 2EDH),\quad
AI_{\mathrm{fused}} \approx \frac{2/b}{1/H+E/T}
\]

These are **estimates**, not measured HBM. \(E>D\) can lower estimated AI via smaller per-expert GEMMs and a larger \(E/T\) term — a **hypothesis to test**, not a proof that the kernel is memory-bound.

**SRAM / tiling caveat:** for the headline, \(2EDH = 33{,}554{,}432\) elements ≈ **64 MiB** at bf16 (all experts’ up+down). A practical fused kernel must **tile** a working set into VMEM/SRAM; November owns that design.

### Headline AI (bf16, \(b=2\)) — reproducible

With \(T=8192,\,E=256,\,D=128,\,H=512\):

\[
AI_{\mathrm{unfused}}
= \frac{1}{1/512 + 1/128 + 256/8192}
= \frac{1}{1/512 + 1/128 + 1/32}
= \frac{1}{0.041015625}
\approx 24.4 \text{ FLOPs/byte}
\]

\[
AI_{\mathrm{fused}}
= \frac{1}{1/512 + 1/32}
= \frac{1}{0.033203125}
\approx 30.1 \text{ FLOPs/byte}
\]

FLOPs \(= 4TDH = 2.147\times 10^9\).

### Extra benchmark commands (lab)

```bash
# Exp2 BT sweep / Exp3 reuse (not the headline control-only command)
python -m moe_pallas.benchmark --kernel both --bt 32,64,128 --reuse 1,2 --figure
# October ragged-only grid
python -m moe_pallas.benchmark --kernel baseline --sessions 3
python -m moe_pallas.benchmark --kernel baseline --profile
# CPU-friendly tiny shapes
python -m moe_pallas.benchmark --kernel both --tiny --bt 8,16 --reuse 1,2 --figure
```

`--figure` writes `figures/latency.png` (working output). The frozen submission figure remains `figures/latency_closeout.png`.

Timing scopes in CSV:

- **`proj`** — jitted projections + gate (tokens already sorted)
- **`full`** — jitted end-to-end (device sort/restore + projections)
- **`sort`** — jitted sort + restore only (no GEMMs); for balanced vs skewed rearrangement cost

`make_routing` / expert-id generation is **outside** the timed region. Each timing grid stamps a UTC `run_id`. `--sessions N` repeats the grid with a fresh `run_id` each time (within-kernel variance). Fresh Colab VMs separate across-session variance.

Float32 oracle checks set matmul precision to `highest`, then restore `default` before bf16 timing — Mosaic `ragged_dot` fails to compile bf16 under `highest`.

## Colab CLI (no git clone) — verified 2026-10-29

Same pattern as Exercise 1: session → **mkdir before upload** → upload → exec → download. Flags: `colab new --help` / `colab exec -h` / `colab download --help`.

This Colab CLI build has **no** `colab exec -c`; pass a **local** script with `-f`.

```bash
# 1) TPU session
colab new -s moe-tpu --tpu v5e1

# 2) Parent dirs FIRST
cat > /tmp/_moe_mkdir.py <<'PY'
import os
os.makedirs("/content/moe_pallas/results", exist_ok=True)
os.makedirs("/content/moe_pallas/figures", exist_ok=True)
os.makedirs("/content/tests", exist_ok=True)
print("mkdirs ok")
PY
colab exec -s moe-tpu -f /tmp/_moe_mkdir.py --timeout 60

# 3) Upload package + tests + existing CSV (append-only; keep first run_id)
colab upload -s moe-tpu moe_pallas/__init__.py /content/moe_pallas/__init__.py
colab upload -s moe-tpu moe_pallas/routing.py /content/moe_pallas/routing.py
colab upload -s moe-tpu moe_pallas/reference.py /content/moe_pallas/reference.py
colab upload -s moe-tpu moe_pallas/ragged_baseline.py /content/moe_pallas/ragged_baseline.py
colab upload -s moe-tpu moe_pallas/pallas_kernel.py /content/moe_pallas/pallas_kernel.py
colab upload -s moe-tpu moe_pallas/KERNEL_DESIGN.md /content/moe_pallas/KERNEL_DESIGN.md
colab upload -s moe-tpu moe_pallas/benchmark.py /content/moe_pallas/benchmark.py
colab upload -s moe-tpu moe_pallas/results/baseline.csv /content/moe_pallas/results/baseline.csv
colab upload -s moe-tpu tests/test_moe.py /content/tests/test_moe.py

# 4) Deps
colab install -s moe-tpu pytest

# 5) Benchmark (add --sessions 3 and/or --profile as needed)
cat > /tmp/_moe_bench.py <<'PY'
import os, sys
os.chdir("/content")
sys.argv = ["moe_pallas.benchmark", "--sessions", "1", "--profile"]
import runpy
runpy.run_module("moe_pallas.benchmark", run_name="__main__")
PY
colab exec -s moe-tpu -f /tmp/_moe_bench.py --timeout 900

# 6) Fetch CSV
colab download -s moe-tpu /content/moe_pallas/results/baseline.csv moe_pallas/results/baseline.csv
```

For a second **fresh** VM, `colab new -s moe-tpu-b --tpu v5e1` and repeat upload/exec/download (merge by keeping append-only CSV).

## First headline results (`run_id=20261029T091150Z`)

TPU v5e · bf16 · `T=8192, E=256, D=128, H=512` (scopes `full` / `proj` only in this first run):

| routing | scope | median_ms | std_ms |
|---------|-------|-----------|--------|
| balanced | full | 0.416 | 0.010 |
| balanced | proj | 0.418 | 0.018 |
| skewed | full | 0.454 | 0.015 |
| skewed | proj | 0.421 | 0.010 |

### What these measurements show

Fastest median: **0.416 ms** (balanced / full). Slowest: **0.454 ms** (skewed / full).

Routing distribution:

- Full: skewed is **+0.038 ms** (~**9.1%**) vs balanced.
- Proj: skewed is **+0.003 ms** (~**0.7%**) vs balanced.

So the distribution shows up more in `full` than in `proj` on this run — an **observation**, not yet a proven cause.

Within-run std is small vs the medians; that does not measure variance across separate sessions, compilations, or device conditions (see later `run_id`s).

### Why `full` and `proj` look almost identical

| Routing  | Full     | Proj     | Difference |
| -------- | -------- | -------- | ---------- |
| Balanced | 0.416 ms | 0.418 ms | −0.002 ms  |
| Skewed   | 0.454 ms | 0.421 ms | +0.033 ms  |

Balanced: `full` is **0.002 ms faster** than `proj`. Do **not** read that as “sorting speeds up the compute” — the delta is tiny, and separately compiled paths can differ. It is not a reliable sort-overhead estimate.

Skewed: `full` is **+0.033 ms** (~7.8% of proj). That gap is worth investigating with the `sort` scope and multi-session repeats.

### Effective throughput (~5.14 TFLOP/s)

\[
4TDH = 4(8192)(128)(512) = 2.147\times 10^9 \text{ FLOPs}
\]

Balanced `proj` median 0.418 ms:

\[
P = \frac{2.147\times 10^9}{0.418\times 10^{-3}} \approx 5.14\times 10^{12}
\quad\Rightarrow\quad 5.14\ \mathrm{TFLOP/s}
\]

Skewed `proj` at 0.421 ms ≈ **5.10 TFLOP/s**. This is an effective estimate for the two matmuls, not measured TPU utilization, and not by itself a compute- vs memory-bound verdict.

## Follow-up runs (sort scope + multi-session)

Append-only CSV after the first headline. Within-kernel repeats: `20261029T092502Z`, `…507Z`, `…512Z` (`moe-tpu-a`, `--sessions 3 --profile`). Fresh VM: `20261029T092820Z` (`moe-tpu-b`). Profile trace wrote to `results/profile_20261029T092501Z` on session A.

Representative medians (ms):

| run_id | bal full | bal proj | bal sort | skew full | skew proj | skew sort |
|--------|----------|----------|----------|-----------|-----------|-----------|
| 20261029T091150Z (first) | 0.416 | 0.418 | — | 0.454 | 0.421 | — |
| 20261029T092502Z | 0.432 | 0.420 | 0.228 | 0.456 | 0.430 | 0.194 |
| 20261029T092507Z | 0.420 | 0.418 | 0.193 | 0.460 | 0.441 | 0.201 |
| 20261029T092512Z | 0.440 | 0.389 | 0.219 | 0.451 | 0.407 | 0.244 |
| 20261029T092820Z (fresh VM) | 0.406 | 0.388 | 0.202 | 0.462 | 0.424 | 0.166 |

Observations (not proven mechanisms):

- **Skewed `full` slower than balanced `full` reproduces** across within-kernel and fresh-VM runs (~0.45–0.46 vs ~0.41–0.44 ms).
- **`sort` alone is ~0.17–0.23 ms** — large vs the ~0.03 ms skewed `full`−`proj` gap on the first run. Do **not** add `sort`+`proj` to explain `full`: separately compiled paths are not additive.
- **Skewed `sort` is often similar to or faster than balanced `sort`**, so the skewed-`full` penalty is **not** explained by “skewed routing makes rearrange slower” in these measurements.
- Within-session and across-session medians for `proj` sit roughly in **0.39–0.44 ms**; the first-run ~0.42 ms headline remains a fair center.

## Bottleneck assessment (cautious)

Evidence in hand:

1. Idealized \(AI_{\mathrm{unfused}} \approx 24.4\) FLOPs/byte (weights-read-once model).
2. Measured latency ≈ **0.39–0.44 ms** on the projection-only path across runs (~**5.1 TFLOP/s** effective at 0.418 ms).
3. A `jax.profiler.trace` directory exists for one balanced `proj` call (`profile_20261029T092501Z`) — raw traces only; not yet a ridge / stall analysis.

**Not yet enough** to claim the baseline is memory-bound. A defensible claim needs comparing that AI to TPU v5e peak BF16 compute vs HBM bandwidth (ridge point), and reading the profiler for memory stalls / compute util / traffic. **`E > D` alone does not prove memory-bound.**

`--profile` writes under `moe_pallas/results/profile_*/` when `jax.profiler.trace` works; if the Colab image rejects it, the benchmark prints `profile skipped` and continues.

---

## November — fused Pallas MoE (Exercise 3)

Vlad’s bar: *write a Pallas kernel that beats `ragged_dot` for \(F>D\) by fusing the up/down projections; find a measurable forward speedup and explain why.*

Design locks live in [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md). Public API:

```python
from moe_pallas import TileConfig, fused_moe_projections, moe_pallas, moe_ragged

y = fused_moe_projections(x_sorted, w_up, w_down, gate_sorted, group_sizes,
                          tile_cfg=TileConfig(bt=32, reuse_token_tiles=1))
```

### Kernel sketch

- Grid \((E,\ \lceil\lceil T/BT\rceil / \mathrm{reuse}\rceil)\); prefix-sum maps program `(e, k_block)` → token range.
- Per program: load `W_up[e]`, `W_down[e]` **once**, then for each local token tile: `Z=X@W_up` → `A=ReLU(Z)` (scratch) → `Y=(A@W_down)*gate` → store. No full `T×H` HBM round-trip.
- `reuse_token_tiles>1` (Exp3): keep those weights live across several token tiles in one program.
- CPU / unit tests: `pl.pallas_call(..., interpret=True)`. TPU: Mosaic first; if lowering fails, fused JAX residency twin (`force_jax=True` / automatic fallback).

### Experiments

| Exp | Status | What |
|-----|--------|------|
| Exp1 | Required | Tiny float32 + headline `BT=32` fused kernel correct vs ragged/reference |
| Exp2 | Optional | `--bt 32,64,128` latency sweep |
| Exp3 | Important | `--reuse 1,2,…` weight residency across token tiles |
| Exp4 | Required | Same-session A/B, roofline explain, `comparison.csv`, `figures/latency.png` |

Hypothesis table:

| Hypothesis | Experiment | Measure |
|------------|------------|---------|
| Larger BT improves reuse | Exp2 32/64/128 | Latency |
| Token loop cuts weight reloads | Exp3 | Latency (balanced + skewed) |
| Full-H beats H-loop | only if VMEM forces H-loop | Latency / fit |
| Dot layout matters | only if Exp1–3 stall | Latency |

### Roofline / why the measured win is there

Headline FLOPs \(F=4TDH=2.147\times10^9\). Idealized traffic (bf16, weights once): \(B_u\approx88.1\) MB, \(B_f\approx71.3\) MB → fusion traffic ratio \(\approx\mathbf{1.24\times}\). Intermediate alone (\(T\times H\) write+read) \(\approx16.8\) MB — what fusion removes from HBM.

TPU v5e peaks ~197 TFLOP/s, ~819 GB/s → ridge \(\approx240\) FLOP/byte. Ideal fused \(AI_f\approx30.1\) sits **memory-side** of the ridge → memory floor \(\approx0.087\) ms; compute floor \(\approx0.011\) ms. Measured latencies (~0.3–0.4 ms) sit well above the memory floor, so absolute util is modest; the **relative** win vs `ragged_dot` matches fusion traffic, not a large MXU leap:

\[
S_{\mathrm{total}} \approx S_{\mathrm{fusion}}\times S_{\mathrm{execution}},\quad S_{\mathrm{fusion}}\approx1.24
\]

**Tied to final A/B (`20261104T180210Z`):** observed proj **1.21×** / full **1.09×** sit next to \(S_{\mathrm{fusion}}\approx1.24\). Explanation: fused Mosaic path avoids materialising the intermediate activation in HBM and consumes up/down weights in one program. Baseline StableHLO uses specialised **`chlo.ragged_dot`** (not naive padded GEMMs) — we beat a strong oracle via fusion. Shape sweep showed \(S(T)\) flat as \(M\) grew → small-M MXU packing is **not** the story. See [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §§11–14.
### Same-session A/B protocol

1. One process / one TPU session.
2. Identical tensors, routing, gates for ragged and pallas.
3. Exclude compile; median of repeats (`warmup=10`, `repeats=50`).
4. Primary scope: **`proj`**. Report **`full`** separately.
5. Speedup \(= t_{\mathrm{ragged}} / t_{\mathrm{Pallas}}\). Effective TFLOP/s \(= 2.147\times10^9 / t\).

```bash
# Colab TPU (headline) — upload moe_pallas/ + tests/, then:
python -m moe_pallas.benchmark --kernel both --bt 32,64,128 --reuse 1,2 --figure
# Download results/comparison.csv and figures/latency.png
```

### TPU same-session A/B (`run_id=20261104T054803Z`)

Colab `--tpu v5e1` · device `TPU v5 lite` · jax `0.11.2` · headline `T=8192,E=256,D=128,H=512` bf16.

**Balanced `proj` (primary claim):**

| kernel | bt | reuse | median_ms | speedup vs ragged |
|--------|----|-------|-----------|-------------------|
| ragged | — | — | 0.374 | 1.00× |
| **pallas fused** | **32** | **1** | **0.317** | **1.18×** |
| pallas fused | 64 | 1 | 0.349 | 1.07× |
| pallas fused | 128 | 1 | 0.350 | 1.07× |

**Balanced `full`:** pallas `bt=64` reuse=1 → **0.360 ms** vs ragged **0.450 ms** → **1.25×**.

Why the win: Mosaic BlockSpecs map each program to that expert’s weight blocks; the intermediate stays inside the fused program (not a full \(T\times H\) HBM tensor). Observed ~1.18–1.25× sits next to the idealized traffic **estimate** ~1.24× — a **fusion / traffic** story, not a measured HBM counter or a big MXU leap. Effective TFLOP/s at 0.317 ms ≈ **6.8** (vs ~5.7 for ragged at 0.374 ms).

**Skewed in that early run:** rows labeled `pallas_fused` were **mislabeled** — they were the JAX fallback (see below), not Mosaic. Do not cite them as Mosaic.

See `results/comparison.csv` and `figures/latency.png`.

### Skewed scheduling fix (TPU)

**Diagnosis:** skewed TPU did **not** hit Mosaic. It used `_fused_moe_jax` looping \(E\times\lceil T/BT\rceil\) tile slots (most no-ops). Headline skew (`seed=4`): expert0 ≈50% of tokens, `N_old=65536`, `N_new=384` (~171×). Latency halved as BT doubled — matches excess iteration, not a Mosaic 65k-program launch.

**Step 3 confirmation** (`run_id=20261104T171720Z`, `--force-jax`, correctly tagged `pallas_fused_jax`):

| routing | scope | ragged | jax (tightened) | notes |
|---------|-------|--------|-----------------|-------|
| skewed | full BT=32 | 0.481 ms | **1.634 ms** | was ~28 ms before bound fix |
| skewed | full BT=64 | — | **1.535 ms** | was ~15 ms |

Tightening to \(\sum_e\lceil n_e/BT\rceil\) confirms the bottleneck.

**Step 4–6** (`run_id=20261104T172235Z`): compact worklist Mosaic for non-uniform (gathered per-tile weights; direct `[E]` index attempted first). **Balanced control untouched.**

| routing | scope | path | ragged | pallas | speedup |
|---------|-------|------|--------|--------|---------|
| balanced | full BT=32 | `mosaic_uniform` | 0.425 | **0.341** | **1.25×** |
| balanced | proj BT=32 | `mosaic_uniform` | 0.382 | 0.335 | 1.14× |
| skewed | proj (kernel) BT=32 | `mosaic_worklist_kernel` | 0.408 | **0.400** | **1.02×** |
| skewed | proj (kernel) BT=64 | `mosaic_worklist_kernel` | 0.408 | **0.393** | **1.04×** |
| skewed | proj_e2e BT=32 | pack+kernel+scatter | 0.408 | 1.625 | 0.25× |
| skewed | full BT=64 | worklist full | 0.478 | 1.309 | 0.37× |

Takeaways: balanced ~1.25× **preserved**. Skewed **kernel** meets/beats `ragged_dot`. End-to-end still pays pack/scatter + weight gather (~96 MiB risk avoided for the kernel-only number; e2e remains the honest forward-pass tax until pack is fused further). CSV `impl` / `fused_path` distinguish Mosaic vs JAX.

Diagnostics: `python -m moe_pallas.diagnose_routing` or `python -m moe_pallas.benchmark --diagnose`.

### Local CPU note (`run_id=20261104T052754Z`)

Interpret-mode Pallas on CPU tiny shapes is slower than `ragged_dot` (no TPU MXU). That run validates correctness + harness only.

### Investigation close-out (shape / compilers / layouts)

**Frozen control (immutable):** balanced Mosaic `BT = tpe`, `reuse = 1`, `n_blocks = 1` (`mosaic_uniform_control`). Full experimental layer: [`KERNEL_DESIGN.md`](KERNEL_DESIGN.md) §§10–14. BT×reuse / multi-block / fori-reuse remain **closed**. Megablox/GMM is **research only** ([`results/gmm_comparison.md`](results/gmm_comparison.md)).

#### Failed / rejected optimisations

| Hypothesis | Experiment | Observation | Conclusion |
|------------|------------|-------------|------------|
| More tiles/program improve weight reuse | `reuse > 1` + `fori_loop`/`pl.ds` | Mosaic lowering fails (`dynamic_slice`) | Not viable |
| Multi-block improves scheduling | `n_blocks > 1` / `BT < tpe` | Fatal DMA `E0200` | Not viable |
| Static unroll reduces overhead | 2×16 token tiles | Slower than BT=32 | No benefit |
| Gate outside kernel | gate after Mosaic | ≤3% | Deprioritize |
| Larger M fixes Pallas-only MXU waste | Shape sweep T=8k→32k, `BT=T/E` | \(S(T)\) **flat**; both impls scale similarly | MXU packing redesign not justified |
| Stored `W_down` transpose | additive layout variant | ~0% `proj`; `full` worse | Reject |
| `fuse_transposed_lhs_in_matmul` | CompilerParams flag | `proj` **slower** | Reject |
| Extra in-program prefetch | `pltpu` async APIs | Structural null under one-tile/expert grid | Stop (no redesign) |
| H-dimension pipeline | gated | No dump/shape evidence of H-VMEM pressure | Skipped |
| Megablox GMM replaces baseline | research | Baseline already specialised `chlo.ragged_dot` (StableHLO) | Deferred — no implement |

#### Shape-efficiency sweep (`results/shape_sweep.csv`, `run_id=20261104T175847Z`)

Same session, `E=256,D=128,H=512` bf16, balanced, **`BT=T/E`**, same routing seeds. FLOPs \(=4TDH\). Confounders (total FLOPs, traffic, overhead) are intentional — rising \(S(T)\) alone would not prove MXU util.

| T | BT | scope | ragged ms | pallas ms | S(T) | pallas scale | ragged scale |
|---|----|-------|-----------|-----------|------|--------------|--------------|
| 8192 | 32 | proj | 0.374 | 0.334 | **1.12×** | 1.00 | 1.00 |
| 16384 | 64 | proj | 0.418 | 0.394 | **1.06×** | 1.70 | 1.79 |
| 32768 | 128 | proj | 0.429 | 0.404 | **1.06×** | 3.30 | 3.49 |
| 8192 | 32 | full | 0.423 | 0.373 | **1.14×** | 1.00 | 1.00 |
| 16384 | 64 | full | 0.484 | 0.433 | **1.12×** | 1.72 | 1.75 |
| 32768 | 128 | full | 0.699 | 0.629 | **1.11×** | 2.37 | 2.42 |

**MXU hypothesis verdict: not supported.** \(M/128=25\%\) is only a logical shape warning; hardware util unconfirmed. Throughput scales similarly for Pallas and ragged as \(M\) grows.

#### Compiler inspection (`results/compiler_inspect/notes.md`)

- `jax_ragged_dot_use_ragged_dot_instruction = True`.
- Ragged StableHLO contains **`chlo.ragged_dot`** (StableHLO-level specialised op — not a full machine-exec claim).
- Pallas observed as `stablehlo.custom_call @tpu_custom_call`.
- `--xla_mosaic_dump_to` produced **0 files** on this Colab jax 0.11.2 runtime — Mosaic pass dumps unavailable; IR ≠ MXU %.

#### Final same-session A/B (`run_id=20261104T180210Z`)

| Config | proj ms | full ms | speedup |
|--------|---------|---------|---------|
| `ragged_dot` | 0.400 | 0.432 | 1.00× |
| Frozen Pallas control | **0.331** | **0.396** | **1.21× proj / 1.09× full** |
| Best layout/prefetch variant | — | — | none passed gates |

Reference lines from this session’s ragged **full** baseline (not claims): 1.5× → 0.288 ms · 2× → 0.216 ms · 3× → 0.144 ms.

Figure: [`figures/latency_closeout.png`](figures/latency_closeout.png).

#### What Exercise 3 claims (and does not)

1. Fused MoE Pallas kernel for \(E>D\), correct vs `ragged_dot`.
2. Same-session measurable speedup (**1.21× proj / 1.09× full** at `20261104T180210Z`); historical band ~1.1–1.25× across configs.
3. Why: fusion avoids materialising intermediate \(T\times H\) in HBM; idealized traffic estimate ~1.24×; measured full **1.09×** — not MXU packing or beating a naive baseline.
4. Skewed: JAX over-iteration diagnosed; worklist kernel ≈ ragged; e2e pack/scatter still slower.
5. BT×reuse / multi-block / layout / prefetch-without-redesign do **not** unlock 2×/3× here.

**We do not claim 2× or 3×.** Measured nulls are results — Exercise 3 is closed without another kernel family.

