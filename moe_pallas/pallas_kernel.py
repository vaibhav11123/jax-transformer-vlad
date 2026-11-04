"""Fused MoE up → ReLU → down in Pallas (November Exercise 3)."""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from moe_pallas.routing import restore_token_order, sort_tokens


@dataclass(frozen=True)
class TileConfig:
    bt: int = 32
    # Full-H / full-D first. Set bh < H only for H-loop fallback.
    bh: int | None = None  # None => use full H
    reuse_token_tiles: int = 1  # Exp3: >1 => loop several k-tiles per program


def expert_prefix_sums(group_sizes: jnp.ndarray) -> jnp.ndarray:
    """s[e] = sum_{i<e} group_sizes[i]; length E+1 with s[E]=T."""
    return jnp.concatenate(
        [jnp.zeros((1,), dtype=group_sizes.dtype), jnp.cumsum(group_sizes)]
    )


def _prefer_interpret() -> bool:
    """CPU/GPU unit tests use interpret; TPU tries Mosaic first."""
    return jax.default_backend() != "tpu"


def _group_sizes_uniform(group_sizes) -> bool:
    """True when every expert has the same token count (BlockSpec-safe)."""
    try:
        return bool(jnp.all(group_sizes == group_sizes[0]))
    except Exception:
        return False


def resolve_fused_path(
    *,
    uniform_experts: bool,
    force_jax: bool = False,
    backend: str | None = None,
) -> str:
    """Host-side mirror of dispatch (for diagnostics / CSV labeling)."""
    backend = backend or jax.default_backend()
    if force_jax:
        return "jax_fallback"
    if backend != "tpu":
        return "interpret_dynamic" if not uniform_experts else "interpret_uniform"
    if uniform_experts:
        # Frozen balanced control label (CSV / docs); alias of mosaic uniform path.
        return "mosaic_uniform_control"
    return "mosaic_worklist"  # preferred non-uniform TPU path (falls back to jax)


def _fused_tile_compute(x_tile, wu, wd, g_tile):
    """Fused up → ReLU → down with f32 accumulate (Mosaic requirement).

    The intermediate activation stays inside this fused computation rather than
    being materialised as a full [T, H] HBM tensor (unlike two separate ragged_dots).
    """
    z = jax.lax.dot(x_tile, wu, preferred_element_type=jnp.float32)
    a = jnp.maximum(z, 0).astype(x_tile.dtype)
    y32 = jax.lax.dot(a, wd, preferred_element_type=jnp.float32)
    return (y32 * g_tile.astype(jnp.float32)[:, None]).astype(x_tile.dtype)


def _fused_body_dynamic(
    group_sizes_ref, pref_ref, x_ref, w_up_ref, w_down_ref, gate_ref, y_ref, *, bt: int, reuse: int
):
    """Interpret / CPU path: dynamic prefix indexing (not Mosaic-aligned)."""
    e = pl.program_id(0)
    k_block = pl.program_id(1)
    start = pref_ref[e]
    n = group_sizes_ref[e]
    wu = w_up_ref[e]
    wd = w_down_ref[e]

    def one_tile(k_local, _):
        k = k_block * reuse + k_local
        t0 = start + k * bt
        n_valid = jnp.minimum(bt, jnp.maximum(n - k * bt, 0))

        @pl.when(n_valid > 0)
        def _compute():
            x_tile = x_ref[pl.ds(t0, bt), :]
            g_tile = gate_ref[pl.ds(t0, bt)]
            y = _fused_tile_compute(x_tile, wu, wd, g_tile)
            valid = (jnp.arange(bt) < n_valid)[:, None]
            existing = y_ref[pl.ds(t0, bt), :]
            y_ref[pl.ds(t0, bt), :] = jnp.where(valid, y, existing)

        return None

    jax.lax.fori_loop(0, reuse, one_tile, None)


def _fused_moe_mosaic_uniform(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    group_sizes,
    *,
    bt: int,
    reuse: int,
):
    """Mosaic BlockSpec kernel for equal per-expert token counts.

    Frozen control (`mosaic_uniform_control`): BT=tpe, reuse=1, n_blocks=1
    on the balanced headline. Do not silently rewrite this path.

    BlockSpecs map each program to that expert's up/down weight blocks; the
    program processes its assigned token tile(s). With reuse=1 (control), one
    program ↔ one token tile. The intermediate activation remains inside the
    fused program rather than a full [T, H] HBM tensor.
    """
    T, D = x_sorted.shape
    E, _, H = w_up.shape
    tpe = int(T // E)
    n_tiles = (tpe + bt - 1) // bt
    n_blocks = (n_tiles + reuse - 1) // reuse
    block_tok = reuse * bt
    tpe_pad = n_blocks * block_tok

    x_e = x_sorted.reshape(E, tpe, D)
    g_e = gate_sorted.reshape(E, tpe, 1)
    if tpe_pad > tpe:
        x_e = jnp.pad(x_e, ((0, 0), (0, tpe_pad - tpe), (0, 0)))
        g_e = jnp.pad(g_e, ((0, 0), (0, tpe_pad - tpe), (0, 0)))

    try:
        from jax.experimental.pallas import tpu as pltpu

        compiler_params = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        )
    except Exception:
        compiler_params = None

    def body(x_ref, wu_ref, wd_ref, g_ref, y_ref):
        # Weight tiles indexed only by expert (e) — resident for this program.
        wu = wu_ref[0]
        wd = wd_ref[0]
        x_blk = x_ref[0]
        g_blk = g_ref[0, :, 0]

        def one_tile(k_local, _):
            t0 = k_local * bt
            x_tile = x_blk[pl.ds(t0, bt), :]
            g_tile = g_blk[pl.ds(t0, bt)]
            y_ref[0, pl.ds(t0, bt), :] = _fused_tile_compute(
                x_tile, wu, wd, g_tile
            )
            return None

        if reuse == 1:
            y_ref[0] = _fused_tile_compute(x_blk, wu, wd, g_blk)
        else:
            # Optional multi-tile loop; headline control uses reuse=1.
            jax.lax.fori_loop(0, reuse, one_tile, None)

    # in_specs: tokens/gate tile along kb; full expert weight matrices along e.
    call_kwargs = dict(
        out_shape=jax.ShapeDtypeStruct((E, tpe_pad, D), x_sorted.dtype),
        grid=(E, n_blocks),
        in_specs=[
            pl.BlockSpec(
                (1, block_tok, D), lambda e, kb: (e, kb * block_tok, 0)
            ),
            pl.BlockSpec((1, D, H), lambda e, kb: (e, 0, 0)),
            pl.BlockSpec((1, H, D), lambda e, kb: (e, 0, 0)),
            pl.BlockSpec(
                (1, block_tok, 1), lambda e, kb: (e, kb * block_tok, 0)
            ),
        ],
        out_specs=pl.BlockSpec(
            (1, block_tok, D), lambda e, kb: (e, kb * block_tok, 0)
        ),
        interpret=_prefer_interpret(),
    )
    if compiler_params is not None and not call_kwargs["interpret"]:
        call_kwargs["compiler_params"] = compiler_params

    y_e = pl.pallas_call(body, **call_kwargs)(x_e, w_up, w_down, g_e)
    return y_e[:, :tpe, :].reshape(T, D)


def build_tile_worklist(group_sizes, bt: int):
    """Host: compact useful tiles only. Returns expert_id, t0, n_valid (length W)."""
    sizes = np.asarray(group_sizes, dtype=np.int32)
    prefix = np.concatenate([[0], np.cumsum(sizes[:-1])]).astype(np.int32)
    eids, t0s, nvs = [], [], []
    for e, n in enumerate(sizes):
        n = int(n)
        if n <= 0:
            continue
        n_tiles = (n + bt - 1) // bt
        for k in range(n_tiles):
            t0 = int(prefix[e]) + k * bt
            n_valid = min(bt, n - k * bt)
            eids.append(e)
            t0s.append(t0)
            nvs.append(n_valid)
    return (
        np.asarray(eids, dtype=np.int32),
        np.asarray(t0s, dtype=np.int32),
        np.asarray(nvs, dtype=np.int32),
    )


def pack_worklist_activations(x_sorted, gate_sorted, t0s, n_valids, bt: int):
    """Pack [W, BT, D] / [W, BT, 1] via device vmap (fast on TPU).

    Pads x/g so dynamic_slice never goes OOB; zeros rows past n_valid so
    partial tiles cannot leak neighboring experts into the GEMM inputs.
    """
    x_sorted = jnp.asarray(x_sorted)
    gate_sorted = jnp.asarray(gate_sorted)
    t0s = jnp.asarray(t0s, dtype=jnp.int32)
    n_valids = jnp.asarray(n_valids, dtype=jnp.int32)
    D = x_sorted.shape[1]
    x_pad = jnp.pad(x_sorted, ((0, bt), (0, 0)))
    g_pad = jnp.pad(gate_sorted, ((0, bt),))

    def gx(t0, nv):
        tile = jax.lax.dynamic_slice(x_pad, (t0, 0), (bt, D))
        return jnp.where((jnp.arange(bt) < nv)[:, None], tile, 0)

    def gg(t0, nv):
        tile = jax.lax.dynamic_slice(g_pad, (t0,), (bt,))
        return jnp.where(jnp.arange(bt) < nv, tile, 0)

    x_tiles = jax.vmap(gx)(t0s, n_valids)
    g_tiles = jax.vmap(gg)(t0s, n_valids)[:, :, None]
    return x_tiles, g_tiles


def scatter_worklist_outputs(y_tiles, t0s, n_valids, T: int, D: int):
    """Scatter tiles back to [T, D] on device."""
    y_tiles = jnp.asarray(y_tiles)
    t0s = jnp.asarray(t0s, dtype=jnp.int32)
    n_valids = jnp.asarray(n_valids, dtype=jnp.int32)
    bt = y_tiles.shape[1]
    # Pad so dynamic_slice(t0, bt) is always in-bounds (last partial tile).
    y0 = jnp.zeros((T + bt, D), dtype=y_tiles.dtype)

    def body(i, y):
        t0 = t0s[i]
        nv = n_valids[i]
        tile = y_tiles[i]
        cur = jax.lax.dynamic_slice(y, (t0, 0), (bt, D))
        merged = jnp.where((jnp.arange(bt) < nv)[:, None], tile, cur)
        return jax.lax.dynamic_update_slice(y, merged, (t0, 0))

    return jax.lax.fori_loop(0, t0s.shape[0], body, y0)[:T]


def fused_moe_projections_worklist_device(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    expert_ids,
    t0s,
    n_valids,
    *,
    bt: int,
):
    """Device e2e given host worklist indices: pack → Mosaic → scatter."""
    x_tiles, g_tiles = pack_worklist_activations(
        x_sorted, gate_sorted, t0s, n_valids, bt
    )
    eids = jnp.asarray(expert_ids, dtype=jnp.int32)
    y_tiles = _fused_moe_mosaic_worklist_kernel(
        x_tiles, w_up[eids], w_down[eids], g_tiles
    )
    return scatter_worklist_outputs(
        y_tiles, t0s, n_valids, int(x_sorted.shape[0]), int(x_sorted.shape[1])
    )


def _fused_moe_mosaic_worklist_kernel(x_tiles, w_up_t, w_down_t, g_tiles):
    """Mosaic grid (W,) on pre-packed tiles + per-tile weight blocks."""
    W, bt, D = x_tiles.shape
    _, _, H = w_up_t.shape
    try:
        from jax.experimental.pallas import tpu as pltpu

        compiler_params = pltpu.CompilerParams(
            dimension_semantics=("parallel",)
        )
    except Exception:
        compiler_params = None

    def body(x_ref, wu_ref, wd_ref, g_ref, y_ref):
        y_ref[0] = _fused_tile_compute(
            x_ref[0], wu_ref[0], wd_ref[0], g_ref[0, :, 0]
        )

    call_kwargs = dict(
        out_shape=jax.ShapeDtypeStruct((W, bt, D), x_tiles.dtype),
        grid=(W,),
        in_specs=[
            pl.BlockSpec((1, bt, D), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, D, H), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, H, D), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, bt, 1), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bt, D), lambda i: (i, 0, 0)),
        interpret=_prefer_interpret(),
    )
    if compiler_params is not None and not call_kwargs["interpret"]:
        call_kwargs["compiler_params"] = compiler_params
    return pl.pallas_call(body, **call_kwargs)(
        x_tiles, w_up_t, w_down_t, g_tiles
    )


def _try_mosaic_worklist_direct_weights(
    x_tiles, w_up, w_down, g_tiles, expert_ids
):
    """Prefer indexing original [E] weights via worklist expert_id (no W copies)."""
    W, bt, D = x_tiles.shape
    E, _, H = w_up.shape
    # Mosaic-friendly eid buffer: [W, 128] with id in column 0.
    eid = jnp.zeros((W, 128), dtype=jnp.int32)
    eid = eid.at[:, 0].set(expert_ids.astype(jnp.int32))
    try:
        from jax.experimental.pallas import tpu as pltpu

        compiler_params = pltpu.CompilerParams(
            dimension_semantics=("parallel",)
        )
    except Exception:
        compiler_params = None

    def body(x_ref, wu_ref, wd_ref, g_ref, eid_ref, y_ref):
        e = eid_ref[0, 0]
        y_ref[0] = _fused_tile_compute(
            x_ref[0], wu_ref[e], wd_ref[e], g_ref[0, :, 0]
        )

    call_kwargs = dict(
        out_shape=jax.ShapeDtypeStruct((W, bt, D), x_tiles.dtype),
        grid=(W,),
        in_specs=[
            pl.BlockSpec((1, bt, D), lambda i: (i, 0, 0)),
            # Full expert tables — dynamic e inside kernel.
            pl.BlockSpec((E, D, H), lambda i: (0, 0, 0)),
            pl.BlockSpec((E, H, D), lambda i: (0, 0, 0)),
            pl.BlockSpec((1, bt, 1), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, 128), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((1, bt, D), lambda i: (i, 0, 0)),
        interpret=_prefer_interpret(),
    )
    if compiler_params is not None and not call_kwargs["interpret"]:
        call_kwargs["compiler_params"] = compiler_params
    return pl.pallas_call(body, **call_kwargs)(
        x_tiles, w_up, w_down, g_tiles, eid
    )


def fused_moe_projections_worklist(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    group_sizes,
    *,
    bt: int = 32,
    copy_weights: bool | None = None,
    return_meta: bool = False,
):
    """Non-uniform path: compact worklist + Mosaic (or raise).

    Host pack activations; try direct [E] weight index; else per-tile weight gather.
    If return_meta, also returns dict with W, weight_mode, pack arrays for e2e timing.
    """
    eids, t0s, nvs = build_tile_worklist(group_sizes, bt)
    W = int(eids.shape[0])
    if W == 0:
        y = jnp.zeros_like(x_sorted)
        return (y, {"W": 0, "weight_mode": "empty"}) if return_meta else y

    eids_j = jnp.asarray(eids)
    t0s_j = jnp.asarray(t0s)
    nvs_j = jnp.asarray(nvs)
    x_tiles, g_tiles = pack_worklist_activations(
        x_sorted, gate_sorted, t0s_j, nvs_j, bt
    )

    weight_mode = "direct"
    y_tiles = None
    if copy_weights is not True:
        try:
            y_tiles = _try_mosaic_worklist_direct_weights(
                x_tiles, w_up, w_down, g_tiles, eids_j
            )
            jax.block_until_ready(y_tiles)
        except Exception:
            y_tiles = None
            weight_mode = "gathered"

    if y_tiles is None or copy_weights is True:
        weight_mode = "gathered"
        y_tiles = _fused_moe_mosaic_worklist_kernel(
            x_tiles, w_up[eids_j], w_down[eids_j], g_tiles
        )

    y = scatter_worklist_outputs(
        y_tiles, t0s_j, nvs_j, int(x_sorted.shape[0]), int(x_sorted.shape[1])
    )
    if return_meta:
        return y, {
            "W": W,
            "weight_mode": weight_mode,
            "expert_ids": eids,
            "t0s": t0s,
            "n_valids": nvs,
            "x_tiles": x_tiles,
            "g_tiles": g_tiles,
            "y_tiles": y_tiles,
        }
    return y


def fused_moe_projections_worklist_e2e(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    group_sizes,
    *,
    bt: int = 32,
):
    """End-to-end: pack + kernel + scatter (for wall-clock timing)."""
    return fused_moe_projections_worklist(
        x_sorted, w_up, w_down, gate_sorted, group_sizes, bt=bt
    )


def fused_moe_projections_worklist_kernel_only(
    x_tiles, w_up_t, w_down_t, g_tiles
):
    """Timed Mosaic-only on pre-packed buffers (gathered-weight layout)."""
    return _fused_moe_mosaic_worklist_kernel(
        x_tiles, w_up_t, w_down_t, g_tiles
    )


def _fused_moe_jax(
    x_sorted,
    w_up,
    w_down,
    gate_sorted,
    group_sizes,
    *,
    bt: int,
    reuse_token_tiles: int = 1,
):
    """Fused expert loop with weight residency (skewed / Mosaic fallback).

    Step 3: per-expert tile bound ceil(n_e / BT), not global ceil(T / BT).
    """
    T, D = x_sorted.shape
    E = w_up.shape[0]
    prefix = expert_prefix_sums(group_sizes.astype(jnp.int32))
    reuse = max(1, int(reuse_token_tiles))
    x_pad = jnp.pad(x_sorted, ((0, bt), (0, 0)))
    g_pad = jnp.pad(gate_sorted, ((0, bt),))
    y_pad0 = jnp.zeros((T + bt, D), dtype=x_sorted.dtype)

    def expert_body(e, y):
        start = prefix[e]
        n = group_sizes[e].astype(jnp.int32)
        wu = w_up[e]
        wd = w_down[e]
        # Expert-local tile count (was global ceil(T/BT) — skewed no-op bomb).
        n_tiles_e = (n + bt - 1) // bt
        n_blocks = (n_tiles_e + reuse - 1) // reuse

        def tile_body(k, y):
            t0 = start + k * bt
            n_valid = jnp.minimum(bt, jnp.maximum(n - k * bt, 0))

            def do(y):
                x_tile = jax.lax.dynamic_slice(x_pad, (t0, 0), (bt, D))
                g_tile = jax.lax.dynamic_slice(g_pad, (t0,), (bt,))
                y_tile = _fused_tile_compute(x_tile, wu, wd, g_tile)
                valid = (jnp.arange(bt) < n_valid)[:, None]
                existing = jax.lax.dynamic_slice(y, (t0, 0), (bt, D))
                merged = jnp.where(valid, y_tile, existing)
                return jax.lax.dynamic_update_slice(y, merged, (t0, 0))

            return jax.lax.cond(n_valid > 0, do, lambda y: y, y)

        def block_body(kb, y):
            def local(k_local, y):
                return tile_body(kb * reuse + k_local, y)

            return jax.lax.fori_loop(0, reuse, local, y)

        return jax.lax.fori_loop(0, n_blocks, block_body, y)

    y_pad = jax.lax.fori_loop(0, E, expert_body, y_pad0)
    return y_pad[:T]


def fused_moe_projections(
    x_sorted,  # [T, D]
    w_up,  # [E, D, H]
    w_down,  # [E, H, D]
    gate_sorted,  # [T]
    group_sizes,  # [E]
    *,
    tile_cfg: TileConfig = TileConfig(),
    interpret: bool | None = None,
    force_jax: bool = False,
    uniform_experts: bool | None = None,
):
    """Timed `proj` path. Tokens already expert-sorted.

    `uniform_experts` should be a Python bool (host-side) when calling under
    `jax.jit` — Mosaic BlockSpecs need equal per-expert token counts.
    """
    T, D = x_sorted.shape
    E, D_u, H = w_up.shape
    assert D_u == D and w_down.shape == (E, H, D)
    bt = int(tile_cfg.bt)
    reuse = max(1, int(tile_cfg.reuse_token_tiles))
    if tile_cfg.bh is not None and tile_cfg.bh != H:
        raise NotImplementedError("H-loop fallback not wired in v1; use full H")

    group_sizes = group_sizes.astype(jnp.int32)

    if force_jax:
        return _fused_moe_jax(
            x_sorted,
            w_up,
            w_down,
            gate_sorted,
            group_sizes,
            bt=bt,
            reuse_token_tiles=reuse,
        )

    use_interpret = _prefer_interpret() if interpret is None else interpret
    if uniform_experts is None:
        uniform_experts = _group_sizes_uniform(group_sizes)
    uniform = bool(uniform_experts) and (T % E == 0)

    # TPU Mosaic: static BlockSpecs on uniform (balanced) experts — CONTROL.
    if uniform and not use_interpret:
        try:
            return _fused_moe_mosaic_uniform(
                x_sorted,
                w_up,
                w_down,
                gate_sorted,
                group_sizes,
                bt=bt,
                reuse=reuse,
            )
        except Exception:
            return _fused_moe_jax(
                x_sorted,
                w_up,
                w_down,
                gate_sorted,
                group_sizes,
                bt=bt,
                reuse_token_tiles=reuse,
            )

    # Non-uniform on TPU: compact worklist Mosaic when arrays are concrete
    # (host pack). Under jax.jit tracers, use tightened JAX residency loop.
    if not use_interpret:
        try:
            # Concrete check — worklist packing is host-side.
            _ = int(np.asarray(group_sizes).reshape(-1)[0])
            return fused_moe_projections_worklist(
                x_sorted,
                w_up,
                w_down,
                gate_sorted,
                group_sizes,
                bt=bt,
            )
        except Exception:
            return _fused_moe_jax(
                x_sorted,
                w_up,
                w_down,
                gate_sorted,
                group_sizes,
                bt=bt,
                reuse_token_tiles=reuse,
            )

    prefix = expert_prefix_sums(group_sizes)
    n_tiles = (T + bt - 1) // bt
    n_blocks = (n_tiles + reuse - 1) // reuse
    pad = bt
    x_pad = jnp.pad(x_sorted, ((0, pad), (0, 0)))
    g_pad = jnp.pad(gate_sorted, ((0, pad),))
    Tp = T + pad

    def kernel(*refs):
        _fused_body_dynamic(*refs, bt=bt, reuse=reuse)

    y_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((Tp, D), x_sorted.dtype),
        grid=(E, n_blocks),
        interpret=True,
    )(group_sizes, prefix, x_pad, w_up, w_down, g_pad)
    return y_pad[:T]


def moe_pallas(
    x,
    w_up,
    w_down,
    gate,
    sorted_order,
    group_sizes,
    *,
    tile_cfg: TileConfig = TileConfig(),
    interpret: bool | None = None,
    force_jax: bool = False,
    uniform_experts: bool | None = None,
):
    """Mirror moe_ragged for `full` scope."""
    if uniform_experts is None:
        try:
            s = np.asarray(group_sizes)
            uniform_experts = bool(s.size and np.all(s == s[0]))
        except Exception:
            uniform_experts = False
    x_s, g_s = sort_tokens(x, gate, sorted_order)
    y_s = fused_moe_projections(
        x_s,
        w_up,
        w_down,
        g_s,
        group_sizes,
        tile_cfg=tile_cfg,
        interpret=interpret,
        force_jax=force_jax,
        uniform_experts=uniform_experts,
    )
    return restore_token_order(y_s, sorted_order)


def fused_moe_projections_tiny_reference(
    x_sorted, w_up, w_down, gate_sorted, group_sizes
):
    """CPU/float32 oracle path: explicit expert loops for debugging indexing."""
    T, D = x_sorted.shape
    E = int(group_sizes.shape[0])
    y = jnp.zeros((T, D), dtype=x_sorted.dtype)
    start = 0
    for e in range(E):
        n = int(group_sizes[e])
        if n <= 0:
            continue
        xs = x_sorted[start : start + n]
        gs = gate_sorted[start : start + n]
        z = xs @ w_up[e]
        a = jnp.maximum(z, 0)
        ye = (a @ w_down[e]) * gs[:, None]
        y = y.at[start : start + n].set(ye)
        start += n
    return y
