# Compiler inspection (Colab TPU v5e, jax 0.11.2)

## Ragged config / lowering

- `jax_ragged_dot_use_ragged_dot_instruction` = **True**
- StableHLO for `ragged_projections` contains **`chlo.ragged_dot`** (4 ops observed; 6 `ragged_dot` string matches).
- No `stablehlo.dot` / `dot_general` in that StableHLO excerpt — baseline is **not** a naive pair of dense dots.
- Compiled module text references ragged_dot-related symbols, fusions, and custom-calls (best-effort).

Example StableHLO:

```text
%0 = "chlo.ragged_dot"(...) <{... ragged_dot_dimension_numbers = #chlo.ragged_dot<...>}>
%2 = "chlo.ragged_dot"(...)
```

## Pallas Mosaic dump (control)

- Set `XLA_FLAGS=--xla_mosaic_dump_to=... --xla_enable_transpose_trace`.
- Control kernel compiled and ran OK.
- **Mosaic dump directory was empty** on this Colab jax 0.11.2 / TPU runtime — flag appears unsupported or dumps elsewhere. Documented gap: cannot claim MXU util % or detailed Mosaic pass evidence from files.
- Pallas StableHLO shows `stablehlo.custom_call @tpu_custom_call` (Mosaic/TPU custom call), not `chlo.ragged_dot`.

## Checklist

| Item | Status |
|------|--------|
| MXU matrix ops in Mosaic dump | **Unavailable** (0 dump files) |
| Padding / tile dims | Not visible without Mosaic dump |
| Relayouts / transpose fusion | Trace flag set; no dump artifacts |
| VMEM / spills | Not visible |
| Ragged `chlo.ragged_dot` | **Confirmed** |
| Kernel scheduling | Pallas → `tpu_custom_call`; ragged → CHLO ragged_dot |

**Note:** Mosaic IR ≠ hardware MXU utilisation %. Shape sweep (separate) did not show Pallas-specific scaling with M.
