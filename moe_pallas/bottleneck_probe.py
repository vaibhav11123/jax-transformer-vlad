"""Colab TPU bottleneck probes — one knob per call, clear caches, stop on fatal.

Usage on Colab:
  python -c "import sys; sys.path.insert(0,'/content'); from moe_pallas.bottleneck_probe import main; main()"
Or step modes: main(step='baseline'|'bt'|'overhead'|'fusion'|'full')
"""
from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from moe_pallas.benchmark import HEADLINE, _median_ms, make_case
from moe_pallas.pallas_kernel import TileConfig, fused_moe_projections, moe_pallas
from moe_pallas.ragged_baseline import moe_ragged, ragged_projections
from moe_pallas.routing import make_routing, sort_tokens, restore_token_order


def _compiler_params(grid_rank: int):
    try:
        from jax.experimental.pallas import tpu as pltpu

        return pltpu.CompilerParams(
            dimension_semantics=("parallel",) * grid_rank
        )
    except Exception:
        return None


def mosaic_uniform_simple(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    *,
    bt: int,
    apply_gate: bool = True,
):
    """Uniform Mosaic, reuse=1 only (no fori_loop / dynamic_slice)."""
    T, D = x_sorted.shape
    E, _, H = w_up.shape
    assert T % E == 0
    tpe = T // E
    n_blocks = (tpe + bt - 1) // bt
    tpe_pad = n_blocks * bt

    x_e = x_sorted.reshape(E, tpe, D)
    g_e = gate_sorted.reshape(E, tpe, 1)
    if tpe_pad > tpe:
        x_e = jnp.pad(x_e, ((0, 0), (0, tpe_pad - tpe), (0, 0)))
        g_e = jnp.pad(g_e, ((0, 0), (0, tpe_pad - tpe), (0, 0)))

    def body(x_ref, wu_ref, wd_ref, g_ref, y_ref):
        wu = wu_ref[0]
        wd = wd_ref[0]
        x_tile = x_ref[0]
        g_tile = g_ref[0, :, 0]
        z = jax.lax.dot(x_tile, wu, preferred_element_type=jnp.float32)
        a = jnp.maximum(z, 0).astype(x_tile.dtype)
        y32 = jax.lax.dot(a, wd, preferred_element_type=jnp.float32)
        if apply_gate:
            y_ref[0] = (y32 * g_tile.astype(jnp.float32)[:, None]).astype(
                x_tile.dtype
            )
        else:
            y_ref[0] = y32.astype(x_tile.dtype)

    call_kwargs = dict(
        out_shape=jax.ShapeDtypeStruct((E, tpe_pad, D), x_sorted.dtype),
        grid=(E, n_blocks),
        in_specs=[
            pl.BlockSpec((1, bt, D), lambda e, kb: (e, kb * bt, 0)),
            pl.BlockSpec((1, D, H), lambda e, kb: (e, 0, 0)),
            pl.BlockSpec((1, H, D), lambda e, kb: (e, 0, 0)),
            pl.BlockSpec((1, bt, 1), lambda e, kb: (e, kb * bt, 0)),
        ],
        out_specs=pl.BlockSpec((1, bt, D), lambda e, kb: (e, kb * bt, 0)),
        interpret=jax.default_backend() != "tpu",
    )
    cp = _compiler_params(2)
    if cp is not None and not call_kwargs["interpret"]:
        call_kwargs["compiler_params"] = cp

    y_e = pl.pallas_call(body, **call_kwargs)(x_e, w_up, w_down, g_e)
    y = y_e[:, :tpe, :].reshape(T, D)
    if not apply_gate:
        y = y * gate_sorted[:, None]
    return y


def unfused_two_dots(x_sorted, w_up, w_down, gate_sorted, sizes):
    """Two separate ragged_dots + ReLU + gate — measures fusion traffic win."""
    z = jax.lax.ragged_dot(x_sorted, w_up, sizes)
    a = jnp.maximum(z, 0).astype(x_sorted.dtype)
    y = jax.lax.ragged_dot(a, w_down, sizes)
    return y * gate_sorted[:, None]


def time_fn(fn, warmup=12, repeats=35):
    jax.block_until_ready(fn())
    return _median_ms(fn, warmup=warmup, repeats=repeats)


def _setup():
    meta = jax.devices()[0]
    print(
        f"backend={jax.default_backend()} device={getattr(meta, 'device_kind', meta)} "
        f"jax={jax.__version__}"
    )
    jax.config.update("jax_default_matmul_precision", "default")
    cfg = HEADLINE
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution="balanced"
    )
    x_s, g_s = sort_tokens(x, gate, order)
    return x, w_up, w_down, gate, order, sizes, x_s, g_s


def _record(results, name, med, std, ref_med=None):
    sp = (ref_med / med) if ref_med and med > 0 else None
    results.append((name, med, std, sp))
    sp_s = f"{sp:.3f}x" if sp else "—"
    print(f"{name:44s}  {med:8.3f} ± {std:6.3f} ms   vs_ref={sp_s}")


def step_baseline(results, ctx):
    x, w_up, w_down, gate, order, sizes, x_s, g_s = ctx
    rag = jax.jit(lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes))
    rag_med, rag_std = time_fn(rag)
    _record(results, "A0 ragged proj", rag_med, rag_std)

    rag_full = jax.jit(lambda: moe_ragged(x, w_up, w_down, gate, order, sizes))
    rf, rs = time_fn(rag_full)
    _record(results, "A0 ragged full", rf, rs)

    unf = jax.jit(lambda: unfused_two_dots(x_s, w_up, w_down, g_s, sizes))
    um, us = time_fn(unf)
    _record(results, "A1 unfused two ragged_dots+relu+gate", um, us, rag_med)

    ctrl = jax.jit(
        lambda: fused_moe_projections(
            x_s,
            w_up,
            w_down,
            g_s,
            sizes,
            tile_cfg=TileConfig(bt=32, reuse_token_tiles=1),
            uniform_experts=True,
        )
    )
    cm, cs = time_fn(ctrl)
    _record(results, "A2 control mosaic bt32 reuse1 proj", cm, cs, rag_med)

    # Sort+restore alone
    sort_fn = jax.jit(
        lambda: (
            restore_token_order(
                sort_tokens(x, gate, order)[0], order
            ),
        )
    )
    sm, ss = time_fn(sort_fn)
    _record(results, "A3 sort+restore only", sm, ss)
    return rag_med, rf, cm


def step_bt(results, ctx, rag_med):
    """BT grid with reuse=1 only — production path + simple clone."""
    _, w_up, w_down, _, _, sizes, x_s, g_s = ctx
    for bt in (32, 16, 8, 64):
        name = f"B production TileConfig bt={bt}"
        try:
            fn = jax.jit(
                lambda bt=bt: fused_moe_projections(
                    x_s,
                    w_up,
                    w_down,
                    g_s,
                    sizes,
                    tile_cfg=TileConfig(bt=bt, reuse_token_tiles=1),
                    uniform_experts=True,
                )
            )
            med, std = time_fn(fn)
            _record(results, name, med, std, rag_med)
            jax.clear_caches()
        except Exception as e:
            print(f"{name:44s}  FAIL {type(e).__name__}: {e}")
            jax.clear_caches()
            # Fatal TPU halt → abort remaining BT tests
            if "halt" in str(e).lower() or "E0200" in str(e):
                print("FATAL TPU halt — abort BT step")
                return False

        name2 = f"B simple mosaic bt={bt}"
        try:
            fn2 = jax.jit(
                lambda bt=bt: mosaic_uniform_simple(
                    x_s, w_up, w_down, g_s, bt=bt
                )
            )
            med, std = time_fn(fn2)
            _record(results, name2, med, std, rag_med)
            jax.clear_caches()
        except Exception as e:
            print(f"{name2:44s}  FAIL {type(e).__name__}: {e}")
            jax.clear_caches()
            if "halt" in str(e).lower() or "E0200" in str(e):
                print("FATAL TPU halt — abort BT step")
                return False
    return True


def step_reuse_compile_check():
    """Does reuse>1 even lower on Mosaic? Compile-only tiny shape."""
    print("\n--- C reuse>1 Mosaic lowerability (tiny) ---")
    T, E, D, H, bt, reuse = 64, 4, 8, 16, 8, 2
    x = jnp.ones((T, D), dtype=jnp.bfloat16)
    wu = jnp.ones((E, D, H), dtype=jnp.bfloat16)
    wd = jnp.ones((E, H, D), dtype=jnp.bfloat16)
    g = jnp.ones((T,), dtype=jnp.bfloat16)
    sizes = jnp.full((E,), T // E, dtype=jnp.int32)
    try:
        y = fused_moe_projections(
            x,
            wu,
            wd,
            g,
            sizes,
            tile_cfg=TileConfig(bt=bt, reuse_token_tiles=reuse),
            uniform_experts=True,
            interpret=False,
        )
        jax.block_until_ready(y)
        print(f"C reuse={reuse} bt={bt}: COMPILED+RAN ok shape={y.shape}")
        return True
    except Exception as e:
        print(f"C reuse={reuse} bt={bt}: FAIL {type(e).__name__}: {e}")
        return False


def step_overhead(results, ctx, rag_med):
    """Gate outside vs inside; bf16 accumulate attempt skipped (known Mosaic need)."""
    _, w_up, w_down, _, _, _, x_s, g_s = ctx
    for apply_gate, label in ((True, "D gate_in_kernel"), (False, "D gate_outside")):
        try:
            fn = jax.jit(
                lambda ag=apply_gate: mosaic_uniform_simple(
                    x_s, w_up, w_down, g_s, bt=32, apply_gate=ag
                )
            )
            med, std = time_fn(fn)
            _record(results, label + " bt32", med, std, rag_med)
            jax.clear_caches()
        except Exception as e:
            print(f"{label:44s}  FAIL {type(e).__name__}: {e}")
            jax.clear_caches()
            if "halt" in str(e).lower() or "E0200" in str(e):
                return False
    return True


def step_full(results, ctx, rag_full_med):
    x, w_up, w_down, gate, order, sizes, _, _ = ctx
    try:
        full = jax.jit(
            lambda: moe_pallas(
                x,
                w_up,
                w_down,
                gate,
                order,
                sizes,
                tile_cfg=TileConfig(bt=32, reuse_token_tiles=1),
                uniform_experts=True,
            )
        )
        med, std = time_fn(full)
        _record(results, "E control mosaic full bt32", med, std, rag_full_med)
        return med
    except Exception as e:
        print(f"E full FAIL {type(e).__name__}: {e}")
        return None


def main(step: str = "all"):
    results = []
    ctx = _setup()
    rag_med = rag_full = ctrl_med = None

    if step in ("all", "baseline"):
        print("\n=== STEP A: baseline + fusion delta ===")
        rag_med, rag_full, ctrl_med = step_baseline(results, ctx)

    if step in ("all", "reuse"):
        ok = step_reuse_compile_check()
        print(f"reuse>1 lowerable on Mosaic: {ok}")

    if step in ("all", "bt"):
        print("\n=== STEP B: BT sweep (reuse=1) ===")
        if rag_med is None:
            rag = jax.jit(
                lambda: ragged_projections(
                    ctx[6], ctx[1], ctx[2], ctx[7], ctx[5]
                )
            )
            rag_med, _ = time_fn(rag)
        alive = step_bt(results, ctx, rag_med)
        if not alive:
            print("Stopping early after TPU halt.")
            _summarize(results, rag_full, None)
            return results

    if step in ("all", "overhead"):
        print("\n=== STEP D: gate overhead ===")
        if rag_med is None:
            rag = jax.jit(
                lambda: ragged_projections(
                    ctx[6], ctx[1], ctx[2], ctx[7], ctx[5]
                )
            )
            rag_med, _ = time_fn(rag)
        if not step_overhead(results, ctx, rag_med):
            print("Stopping early after TPU halt.")
            _summarize(results, rag_full, None)
            return results

    if step in ("all", "full"):
        print("\n=== STEP E: full scope ===")
        if rag_full is None:
            rag_full_fn = jax.jit(
                lambda: moe_ragged(
                    ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5]
                )
            )
            rag_full, _ = time_fn(rag_full_fn)
        full_med = step_full(results, ctx, rag_full)
        _summarize(results, rag_full, full_med)
    else:
        _summarize(results, rag_full, None)
    return results


def _summarize(results, rag_full, full_med):
    print("\n=== SUMMARY (lower ms better) ===")
    for n, m, s, sp in sorted(results, key=lambda t: t[1]):
        sp_s = f"{sp:.3f}x" if sp else "—"
        print(f"{m:8.3f} ms  {sp_s:>8}  {n}")
    if rag_full and full_med:
        need = rag_full / 3.0
        print(
            f"\n3× full target: ragged={rag_full:.3f} → {need:.3f} ms; "
            f"control full={full_med:.3f} ms "
            f"(still {full_med / need:.2f}× above 3× line)"
        )


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    main(step=step)
