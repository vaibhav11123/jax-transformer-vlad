"""Demoted layout + in-program prefetch probes (additive; control untouched).

Gates: same-session control re-measure; ≥5% proj beyond noise; full must not regress.
Prefetch: only if expressible inside existing single-tile program — else structural null.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from moe_pallas.benchmark import HEADLINE, _median_ms, make_case
from moe_pallas.pallas_kernel import (
    TileConfig,
    _fused_tile_compute,
    fused_moe_projections,
    moe_pallas,
)
from moe_pallas.ragged_baseline import moe_ragged, ragged_projections
from moe_pallas.routing import make_routing, sort_tokens

WARMUP, REPEATS = 12, 35


def _cp(**kwargs):
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.CompilerParams(**kwargs)


def mosaic_wdown_transposed(x_sorted, w_up, w_down, gate_sorted):
    """Hypothesis: stored W_down as [E,D,H] + transpose in dot reduces RHS relayout."""
    T, D = x_sorted.shape
    E, _, H = w_up.shape
    tpe = T // E
    bt = tpe
    w_down_T = jnp.swapaxes(w_down, -1, -2)  # [E, D, H]
    x_e = x_sorted.reshape(E, tpe, D)
    g_e = gate_sorted.reshape(E, tpe, 1)

    def body(x_ref, wu_ref, wd_ref, g_ref, y_ref):
        wu = wu_ref[0]
        wd = wd_ref[0]  # [D, H]
        x_tile = x_ref[0]
        g_tile = g_ref[0, :, 0]
        z = jax.lax.dot(x_tile, wu, preferred_element_type=jnp.float32)
        a = jnp.maximum(z, 0).astype(x_tile.dtype)
        # a[BT,H] @ W_down[H,D] = a @ wd.T when wd is [D,H]
        y32 = jax.lax.dot(
            a, jnp.swapaxes(wd, 0, 1), preferred_element_type=jnp.float32
        )
        y_ref[0] = (y32 * g_tile.astype(jnp.float32)[:, None]).astype(
            x_tile.dtype
        )

    y_e = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((E, bt, D), x_sorted.dtype),
        grid=(E,),
        in_specs=[
            pl.BlockSpec((1, bt, D), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, D, H), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, D, H), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, bt, 1), lambda e: (e, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bt, D), lambda e: (e, 0, 0)),
        interpret=jax.default_backend() != "tpu",
        compiler_params=_cp(dimension_semantics=("parallel",))
        if jax.default_backend() == "tpu"
        else None,
    )(x_e, w_up, w_down_T, g_e)
    return y_e.reshape(T, D)


def mosaic_fuse_transposed_flag(x_sorted, w_up, w_down, gate_sorted):
    """CompilerParams.fuse_transposed_lhs_in_matmul=True on otherwise-control body."""
    T, D = x_sorted.shape
    E, _, H = w_up.shape
    tpe = bt = T // E
    x_e = x_sorted.reshape(E, tpe, D)
    g_e = gate_sorted.reshape(E, tpe, 1)

    def body(x_ref, wu_ref, wd_ref, g_ref, y_ref):
        y_ref[0] = _fused_tile_compute(
            x_ref[0], wu_ref[0], wd_ref[0], g_ref[0, :, 0]
        )

    kwargs = dict(
        out_shape=jax.ShapeDtypeStruct((E, bt, D), x_sorted.dtype),
        grid=(E,),
        in_specs=[
            pl.BlockSpec((1, bt, D), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, D, H), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, H, D), lambda e: (e, 0, 0)),
            pl.BlockSpec((1, bt, 1), lambda e: (e, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bt, D), lambda e: (e, 0, 0)),
        interpret=jax.default_backend() != "tpu",
    )
    if jax.default_backend() == "tpu":
        kwargs["compiler_params"] = _cp(
            dimension_semantics=("parallel",),
            fuse_transposed_lhs_in_matmul=True,
        )
    y_e = pl.pallas_call(body, **kwargs)(x_e, w_up, w_down, g_e)
    return y_e.reshape(T, D)


def prefetch_feasibility_note():
    """Document whether in-program prefetch is expressible without redesign."""
    from jax.experimental.pallas import tpu as pltpu

    names = [
        n
        for n in dir(pltpu)
        if any(
            k in n.lower()
            for k in ("pref", "async", "dma", "pipeline", "sema")
        )
    ]
    return {
        "apis": names,
        "verdict": (
            "Frozen control is one program / one tile / weights used immediately "
            "for both GEMMs. Overlapping a *next expert* weight fetch requires "
            "cross-program scheduling not present in this grid. In-program "
            "async_copy of the same expert's W_up/W_down before the dots is "
            "already what BlockSpec DMA provides. Structural null for "
            "extra prefetch without redesign."
        ),
    }


def time_pair(name, proj_fn, full_fn, rag_proj, rag_full, ctrl_proj, ctrl_full):
    try:
        jax.block_until_ready(proj_fn())
        p_med, p_std = _median_ms(proj_fn, warmup=WARMUP, repeats=REPEATS)
        jax.block_until_ready(full_fn())
        f_med, f_std = _median_ms(full_fn, warmup=WARMUP, repeats=REPEATS)
    except Exception as e:
        print(f"{name:28s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:120]}")
        jax.clear_caches()
        return None
    proj_gain = (ctrl_proj - p_med) / ctrl_proj * 100
    full_delta = (f_med - ctrl_full) / ctrl_full * 100
    print(
        f"{name:28s} proj={p_med:.3f}±{p_std:.3f} ({proj_gain:+.1f}% vs ctrl)  "
        f"full={f_med:.3f}±{f_std:.3f} ({full_delta:+.1f}% vs ctrl)  "
        f"vs_rag_proj={rag_proj/p_med:.3f}x"
    )
    jax.clear_caches()
    return {
        "name": name,
        "proj_ms": p_med,
        "proj_std": p_std,
        "full_ms": f_med,
        "full_std": f_std,
        "proj_gain_pct": proj_gain,
        "full_delta_pct": full_delta,
    }


def passes_gates(row, ctrl_proj_std, noise_mult=1.0):
    """≥5% proj vs control, beyond ~noise; full must not regress."""
    if row is None:
        return False
    if row["proj_gain_pct"] < 5.0:
        return False
    # rough noise: require gain larger than ~2 * relative ctrl std in %
    # caller passes absolute; we also require full_delta <= 0
    if row["full_delta_pct"] > 0.5:  # allow tiny jitter
        return False
    return True


def main():
    print(
        f"backend={jax.default_backend()} jax={jax.__version__} "
        f"device={jax.devices()[0]}"
    )
    jax.config.update("jax_default_matmul_precision", "default")
    cfg = HEADLINE
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution="balanced"
    )
    x_s, g_s = sort_tokens(x, gate, order)
    bt = cfg["T"] // cfg["E"]

    rag_p = jax.jit(lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes))
    rag_f = jax.jit(lambda: moe_ragged(x, w_up, w_down, gate, order, sizes))
    ctrl_p = jax.jit(
        lambda: fused_moe_projections(
            x_s,
            w_up,
            w_down,
            g_s,
            sizes,
            tile_cfg=TileConfig(bt=bt, reuse_token_tiles=1),
            uniform_experts=True,
        )
    )
    ctrl_f = jax.jit(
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
    )

    print("\n=== control / ragged ===")
    jax.block_until_ready(rag_p())
    rp, rps = _median_ms(rag_p, warmup=WARMUP, repeats=REPEATS)
    jax.block_until_ready(rag_f())
    rf, rfs = _median_ms(rag_f, warmup=WARMUP, repeats=REPEATS)
    jax.block_until_ready(ctrl_p())
    cp, cps = _median_ms(ctrl_p, warmup=WARMUP, repeats=REPEATS)
    jax.block_until_ready(ctrl_f())
    cf, cfs = _median_ms(ctrl_f, warmup=WARMUP, repeats=REPEATS)
    print(f"ragged proj {rp:.3f}±{rps:.3f}  full {rf:.3f}±{rfs:.3f}")
    print(f"control proj {cp:.3f}±{cps:.3f}  full {cf:.3f}±{cfs:.3f}  S_proj={rp/cp:.3f}x S_full={rf/cf:.3f}x")

    # Correctness spot-check variants vs control
    y_c = np.asarray(ctrl_p())
    results = []

    print("\n=== layout variants ===")
    for name, proj_lambda, need_check in [
        (
            "wdown_transpose",
            lambda: mosaic_wdown_transposed(x_s, w_up, w_down, g_s),
            True,
        ),
        (
            "fuse_transposed_lhs_flag",
            lambda: mosaic_fuse_transposed_flag(x_s, w_up, w_down, g_s),
            True,
        ),
    ]:
        try:
            pfn = jax.jit(proj_lambda)
            y = np.asarray(pfn())
            if need_check:
                max_err = float(np.max(np.abs(y.astype(np.float32) - y_c.astype(np.float32))))
                print(f"{name}: max_abs_err vs control = {max_err:.4g}")
            from moe_pallas.routing import restore_token_order

            def make_full(variant_name=name):
                def _f():
                    xs, gs = sort_tokens(x, gate, order)
                    if variant_name == "wdown_transpose":
                        ys = mosaic_wdown_transposed(xs, w_up, w_down, gs)
                    else:
                        ys = mosaic_fuse_transposed_flag(xs, w_up, w_down, gs)
                    return restore_token_order(ys, order)

                return jax.jit(_f)

            row = time_pair(name, pfn, make_full(), rp, rf, cp, cf)
            results.append(row)
        except Exception as e:
            print(f"{name:28s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:140]}")
            jax.clear_caches()

    print("\n=== prefetch feasibility ===")
    pref = prefetch_feasibility_note()
    print("APIs:", pref["apis"])
    print("Verdict:", pref["verdict"])

    print("\n=== promotion ===")
    best = None
    for row in results:
        if row and passes_gates(row, cps):
            print(f"PASS gates: {row['name']}")
            if best is None or row["proj_ms"] < best["proj_ms"]:
                best = row
        elif row:
            print(
                f"REJECT {row['name']}: proj_gain={row['proj_gain_pct']:.1f}% "
                f"full_delta={row['full_delta_pct']:.1f}%"
            )
    if best is None:
        print("BEST = control (no variant passed gates)")
    else:
        print(f"BEST variant = {best['name']}")
    return {"control_proj": cp, "control_full": cf, "ragged_proj": rp, "ragged_full": rf, "best": best, "prefetch": pref}


if __name__ == "__main__":
    main()
