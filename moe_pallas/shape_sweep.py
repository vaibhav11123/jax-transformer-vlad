"""Shape-efficiency sweep: S(T), effective TFLOP/s, scaling efficiency.

Preserves frozen architecture: BT = tpe = T/E, reuse=1, n_blocks=1.
Same routing seed/distribution across T. Confounders are intentional —
rising S(T) alone does not prove MXU underutilisation.
"""
from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from moe_pallas.benchmark import _median_ms, make_case
from moe_pallas.pallas_kernel import TileConfig, fused_moe_projections, moe_pallas
from moe_pallas.ragged_baseline import moe_ragged, ragged_projections
from moe_pallas.routing import make_routing, sort_tokens

OUT = Path(__file__).resolve().parent / "results" / "shape_sweep.csv"
E, D, H = 256, 128, 512
DTYPE = jnp.bfloat16
TS = (8192, 16384, 32768)
SEED_CASE, SEED_ROUTE = 3, 4
WARMUP, REPEATS = 12, 35


def flops(T: int) -> float:
    """Approx FLOPs for up+down matmuls (2 per MAC): 4 * T * D * H."""
    return float(4 * T * D * H)


def main():
    meta = jax.devices()[0]
    print(
        f"backend={jax.default_backend()} device={getattr(meta, 'device_kind', meta)} "
        f"jax={jax.__version__}"
    )
    jax.config.update("jax_default_matmul_precision", "default")
    run_id = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    rows = []
    thr_base = {}  # scope,impl -> throughput at T=8192

    for T in TS:
        bt = T // E
        assert T % E == 0 and bt == T // E
        x, w_up, w_down, gate = make_case(T, E, D, H, DTYPE, seed=SEED_CASE)
        _, order, sizes = make_routing(
            T, E, seed=SEED_ROUTE, distribution="balanced"
        )
        x_s, g_s = sort_tokens(x, gate, order)
        F = flops(T)
        print(f"\n=== T={T} tpe=BT={bt} FLOPs={F:.3e} M/128={bt/128:.2f} ===")

        cfgs = [
            (
                "proj",
                "ragged",
                jax.jit(
                    lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes)
                ),
            ),
            (
                "proj",
                "pallas",
                jax.jit(
                    lambda: fused_moe_projections(
                        x_s,
                        w_up,
                        w_down,
                        g_s,
                        sizes,
                        tile_cfg=TileConfig(bt=bt, reuse_token_tiles=1),
                        uniform_experts=True,
                    )
                ),
            ),
            (
                "full",
                "ragged",
                jax.jit(
                    lambda: moe_ragged(x, w_up, w_down, gate, order, sizes)
                ),
            ),
            (
                "full",
                "pallas",
                jax.jit(
                    lambda: moe_pallas(
                        x,
                        w_up,
                        w_down,
                        gate,
                        order,
                        sizes,
                        tile_cfg=TileConfig(bt=bt, reuse_token_tiles=1),
                        uniform_experts=True,
                    )
                ),
            ),
        ]

        timed = {}
        for scope, impl, fn in cfgs:
            try:
                jax.block_until_ready(fn())
                med, std = _median_ms(fn, warmup=WARMUP, repeats=REPEATS)
            except Exception as e:
                print(f"  FAIL {scope}/{impl}: {type(e).__name__}: {e}")
                jax.clear_caches()
                if "halt" in str(e).lower() or "E0200" in str(e):
                    raise
                continue
            tflops = (F / (med * 1e-3)) / 1e12
            thr = F / (med * 1e-3)  # FLOP/s
            timed[(scope, impl)] = (med, std, tflops, thr)
            print(
                f"  {scope:4s} {impl:6s}  {med:7.3f}±{std:.3f} ms  "
                f"{tflops:5.2f} TFLOP/s"
            )
            jax.clear_caches()

        for scope in ("proj", "full"):
            if (scope, "ragged") not in timed or (scope, "pallas") not in timed:
                continue
            r_med, r_std, r_tf, r_thr = timed[(scope, "ragged")]
            p_med, p_std, p_tf, p_thr = timed[(scope, "pallas")]
            s = r_med / p_med if p_med > 0 else float("nan")
            for impl, med, std, tflops, thr in [
                ("ragged", r_med, r_std, r_tf, r_thr),
                ("pallas", p_med, p_std, p_tf, p_thr),
            ]:
                key = (scope, impl)
                if T == 8192:
                    thr_base[key] = thr
                scale = thr / thr_base[key] if key in thr_base else float("nan")
                row = {
                    "run_id": run_id,
                    "T": T,
                    "E": E,
                    "D": D,
                    "H": H,
                    "bt": bt,
                    "M_over_128": bt / 128.0,
                    "scope": scope,
                    "impl": impl,
                    "median_ms": med,
                    "std_ms": std,
                    "flops": F,
                    "tflops": tflops,
                    "scaling_efficiency": scale,
                    "speedup_vs_ragged": s if impl == "pallas" else 1.0,
                    "backend": jax.default_backend(),
                    "device_kind": getattr(meta, "device_kind", str(meta)),
                    "jax_version": jax.__version__,
                }
                rows.append(row)
            print(
                f"  {scope} S(T)={s:.3f}x  "
                f"pallas_scale={rows[-1]['scaling_efficiency']:.3f}  "
                f"ragged_scale={rows[-2]['scaling_efficiency']:.3f}"
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    write_header = not OUT.exists() or OUT.stat().st_size == 0
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows → {OUT}")

    # Verdict helper
    print("\n=== MXU-hypothesis interpretation (suggestive) ===")
    for scope in ("proj", "full"):
        sub = [r for r in rows if r["scope"] == scope and r["impl"] == "pallas"]
        if len(sub) < 2:
            continue
        s_vals = [r["speedup_vs_ragged"] for r in sub]
        p_scale = [r["scaling_efficiency"] for r in sub]
        r_scale = [
            r["scaling_efficiency"]
            for r in rows
            if r["scope"] == scope and r["impl"] == "ragged"
        ]
        print(
            f"{scope}: S(T)={[f'{x:.3f}' for x in s_vals]}  "
            f"pallas_scale={[f'{x:.3f}' for x in p_scale]}  "
            f"ragged_scale={[f'{x:.3f}' for x in r_scale]}"
        )


if __name__ == "__main__":
    main()
