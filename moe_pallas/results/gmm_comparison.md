# Megablox / GMM vs our baseline (research only — no implement)

## What we measured

On jax **0.11.2** / TPU v5e:

1. `jax_ragged_dot_use_ragged_dot_instruction = True` (default).
2. Timed `ragged_projections` StableHLO contains **`chlo.ragged_dot`**, not ordinary `dot_general`. This is strong evidence of a specialised ragged operation at the **StableHLO** level; it does **not** by itself establish every detail of final TPU machine execution.
3. Fused Pallas control is observed to lower via **`stablehlo.custom_call @tpu_custom_call`** — the observed Pallas/TPU custom-call path, not a full identification of the execution stack.
4. Shape sweep: Pallas and ragged **scale similarly** as \(M=T/E\) grows; \(S(T)\) does **not** rise. No evidence of a Pallas-only small-M deficit vs this baseline.

## What Megablox GMM is

[`jax.experimental.pallas.ops.tpu.megablox.gmm`](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/megablox/gmm.py) is a Pallas grouped matmul over ragged token groups with explicit tiling (often 128³). MaxText MoE stacks can choose Tokamax GMM, Megablox, or `jax.lax.ragged_dot` depending on config — i.e. **GMM is an alternative implementation family**, not something automatically “missing” when you call `ragged_dot`.

Google’s Ironwood/Tokamax performance pages describe **TPU7x**; those speedups **do not transfer** to our Colab v5e runs.

## Comparison (implementation level)

| Aspect | Our baseline | Megablox GMM | Our fused Pallas |
|--------|--------------|--------------|------------------|
| API | `jax.lax.ragged_dot` ×2 + ReLU | Pallas GMM kernel | Custom fused up→ReLU→down |
| Lowering observed | `chlo.ragged_dot` (StableHLO) | Separate Mosaic GMM | `tpu_custom_call` (observed) |
| Fusion of up/ReLU/down | No (two ragged ops) | Provides grouped matmul; up, activation, and down are **not** automatically fused into one MoE program by using GMM twice | Yes (single fused program) |
| Goal vs us | Oracle / fair A/B | Alternate projection kernel | Beat ragged on fused path |

## Decision (objective-conditional)

- **Exercise 3:** No GMM implementation required. The task is to beat `ragged_dot` through fusion and explain the measured speedup.
- **Current close-out:** Preserve the specialised `ragged_dot` baseline; do not replace it with Megablox/GMM.
- **Future research:** A GMM×2+ReLU comparison is legitimate only as a **separate** experiment (correctness, same-session A/B, full-forward).

## Verdict

> Megablox GMM is a relevant alternative grouped-matmul implementation, but the current evidence does not justify replacing the specialised `jax.lax.ragged_dot` baseline. The shape sweep provides no evidence that our relative performance gap is primarily caused by small-M inefficiency. The principal contribution of the custom Pallas implementation remains fusion of the up-projection, activation and down-projection, avoiding intermediate activation materialisation. GMM replacement is therefore deferred; it may be revisited as a separate, controlled experiment.
