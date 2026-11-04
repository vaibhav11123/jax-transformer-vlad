"""Smoke-test, correctness, same-session ragged vs Pallas A/B, append CSVs.

Timing scopes (CSV `scope` column):
  - proj  — projections + gate only (tokens already expert-sorted)
  - full  — sort + projections + restore (forward-pass claim)
  - sort  — sort + restore only (no GEMMs)

Same-session A/B: ragged and Pallas share one process/TPU session, identical
tensors and routing. Headline submission config: --kernel both --bt 32 --reuse 1
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from moe_pallas.pallas_kernel import (
    TileConfig,
    build_tile_worklist,
    fused_moe_projections,
    fused_moe_projections_worklist,
    fused_moe_projections_worklist_device,
    fused_moe_projections_worklist_kernel_only,
    moe_pallas,
    pack_worklist_activations,
    resolve_fused_path,
)
from moe_pallas.ragged_baseline import moe_ragged, ragged_projections
from moe_pallas.reference import moe_reference
from moe_pallas.routing import make_routing, restore_token_order, sort_tokens

RESULTS = Path(__file__).resolve().parent / "results" / "baseline.csv"
COMPARISON = Path(__file__).resolve().parent / "results" / "comparison.csv"
PROFILE_ROOT = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"

# Tiny correctness (CPU/TPU). Headline profile: E > D (assignment F > D).
CORRECT = dict(T=32, E=4, D=8, H=16, dtype=jnp.float32)
HEADLINE = dict(T=8192, E=256, D=128, H=512, dtype=jnp.bfloat16)
# CSV: Ex2-style names; include backend; run_id separates repeated appends.
FIELDS = [
    "run_id",
    "impl",
    "token_count",
    "expert_count",
    "model_dim",
    "hidden_dim",
    "E_gt_D",
    "dtype",
    "routing",
    "activation",
    "backend",
    "device_kind",
    "jax_version",
    "median_ms",
    "std_ms",
    "scope",
]
CMP_FIELDS = FIELDS + [
    "kernel",
    "bt",
    "reuse_token_tiles",
    "speedup_vs_ragged",
    "fused_path",
]
SCOPES = ("full", "proj", "sort")


def _device_meta():
    d0 = jax.devices()[0]
    return {
        "device_kind": getattr(d0, "device_kind", str(d0)),
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
    }


def smoke_ragged_dot(dtype=jnp.bfloat16):
    lhs = jnp.ones((6, 4), dtype=dtype)
    rhs = jnp.ones((2, 4, 3), dtype=dtype)
    sizes = jnp.array([2, 4], dtype=jnp.int32)
    out = jax.jit(jax.lax.ragged_dot)(lhs, rhs, sizes)
    out.block_until_ready()
    np.testing.assert_allclose(np.asarray(out), 4.0, rtol=0, atol=0)


def make_case(T, E, D, H, dtype, seed=0):
    keys = jax.random.split(jax.random.key(seed), 4)
    scale_up = jnp.asarray(D**-0.5, dtype=dtype)
    scale_down = jnp.asarray(H**-0.5, dtype=dtype)
    x = jax.random.normal(keys[0], (T, D), dtype=dtype)
    w_up = jax.random.normal(keys[1], (E, D, H), dtype=dtype) * scale_up
    w_down = jax.random.normal(keys[2], (E, H, D), dtype=dtype) * scale_down
    gate = jax.random.uniform(keys[3], (T,), minval=0.5, maxval=1.0, dtype=dtype)
    return x, w_up, w_down, gate


def check_correctness(distribution="balanced"):
    # TPU default matmul precision is not float32-exact vs dense einsum.
    # Restore afterward: "highest" breaks bf16 ragged_dot Mosaic on TPU.
    prev = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    try:
        cfg = CORRECT
        x, w_up, w_down, gate = make_case(**cfg, seed=1)
        expert_ids, order, sizes = make_routing(
            cfg["T"], cfg["E"], seed=2, distribution=distribution
        )
        got = moe_ragged(x, w_up, w_down, gate, order, sizes)
        exp = moe_reference(x, w_up, w_down, gate, expert_ids)
        got.block_until_ready()
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(exp), rtol=1e-4, atol=1e-4
        )
        y_p = moe_pallas(
            x, w_up, w_down, gate, order, sizes, tile_cfg=TileConfig(bt=8)
        )
        y_p.block_until_ready()
        np.testing.assert_allclose(
            np.asarray(y_p), np.asarray(got), rtol=1e-4, atol=1e-4
        )
    finally:
        jax.config.update("jax_default_matmul_precision", prev)
        jax.clear_caches()


def _median_ms(fn, warmup=10, repeats=50):
    # jax.block_until_ready handles pytrees (sort scope returns a tuple).
    for _ in range(warmup):
        jax.block_until_ready(fn())
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples)), float(np.std(samples))


def _sort_restore(x, gate, order):
    # Rearrangement only — no GEMMs. Restores x and gate to original order.
    x_s, g_s = sort_tokens(x, gate, order)
    x_back = restore_token_order(x_s, order)
    g_back = restore_token_order(g_s[:, None], order)[:, 0]
    return x_back, g_back


def time_case(cfg, distribution, scope="full"):
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution=distribution
    )
    # JIT the exact timed path (inputs closed over). Warm up before median.
    if scope == "full":
        run = jax.jit(
            lambda: moe_ragged(x, w_up, w_down, gate, order, sizes)
        )
    elif scope == "proj":
        x_s, g_s = sort_tokens(x, gate, order)
        run = jax.jit(
            lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes)
        )
    elif scope == "sort":
        run = jax.jit(lambda: _sort_restore(x, gate, order))
    else:
        raise ValueError(f"unknown scope: {scope}")

    jax.block_until_ready(run())  # compile + warm up; excluded from median
    med, std = _median_ms(run)
    meta = _device_meta()
    return {
        "impl": "ragged_dot",
        "token_count": cfg["T"],
        "expert_count": cfg["E"],
        "model_dim": cfg["D"],
        "hidden_dim": cfg["H"],
        "E_gt_D": int(cfg["E"] > cfg["D"]),
        "dtype": jnp.dtype(cfg["dtype"]).name,
        "routing": distribution,
        "activation": "relu",
        "backend": meta["backend"],
        "device_kind": meta["device_kind"],
        "jax_version": meta["jax_version"],
        "median_ms": med,
        "std_ms": std,
        "scope": scope,
    }


def _base_row(cfg, distribution, scope, kernel, tile_cfg, med, std, *, impl, fused_path=""):
    meta = _device_meta()
    return {
        "impl": impl,
        "token_count": cfg["T"],
        "expert_count": cfg["E"],
        "model_dim": cfg["D"],
        "hidden_dim": cfg["H"],
        "E_gt_D": int(cfg["E"] > cfg["D"]),
        "dtype": jnp.dtype(cfg["dtype"]).name,
        "routing": distribution,
        "activation": "relu",
        "backend": meta["backend"],
        "device_kind": meta["device_kind"],
        "jax_version": meta["jax_version"],
        "median_ms": med,
        "std_ms": std,
        "scope": scope,
        "kernel": kernel,
        "bt": tile_cfg.bt if kernel == "pallas" else "",
        "reuse_token_tiles": (
            tile_cfg.reuse_token_tiles if kernel == "pallas" else ""
        ),
        "speedup_vs_ragged": "",
        "fused_path": fused_path,
    }


def _time_worklist_pallas(cfg, distribution, scope, tile_cfg):
    """Skewed Mosaic: kernel-only (pre-packed) and optional end-to-end wall time."""
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution=distribution
    )
    x_s, g_s = sort_tokens(x, gate, order)
    bt = tile_cfg.bt
    eids, t0s, nvs = build_tile_worklist(sizes, bt)
    eids_j = jnp.asarray(eids)
    t0s_j = jnp.asarray(t0s)
    nvs_j = jnp.asarray(nvs)
    x_tiles, g_tiles = pack_worklist_activations(x_s, g_s, t0s_j, nvs_j, bt)
    w_up_t = w_up[eids_j]
    w_down_t = w_down[eids_j]

    # Kernel-only: jitted Mosaic on pre-packed gathered weights.
    run_k = jax.jit(
        lambda: fused_moe_projections_worklist_kernel_only(
            x_tiles, w_up_t, w_down_t, g_tiles
        )
    )
    try:
        jax.block_until_ready(run_k())
    except Exception as e:
        print(
            f"worklist Mosaic failed ({type(e).__name__}); "
            f"falling back to fused JAX"
        )
        return None  # caller falls back

    med_k, std_k = _median_ms(run_k)
    rows = []
    if scope == "proj":
        rows.append(
            _base_row(
                cfg,
                distribution,
                "proj",
                "pallas",
                tile_cfg,
                med_k,
                std_k,
                impl="pallas_fused",
                fused_path="mosaic_worklist_kernel",
            )
        )

        # E2E on device: worklist ints closed over; pack+kernel+scatter jitted.
        run_e = jax.jit(
            lambda: fused_moe_projections_worklist_device(
                x_s, w_up, w_down, g_s, eids_j, t0s_j, nvs_j, bt=bt
            )
        )
        jax.block_until_ready(run_e())
        med_e, std_e = _median_ms(run_e)
        rows.append(
            _base_row(
                cfg,
                distribution,
                "proj_e2e",
                "pallas",
                tile_cfg,
                med_e,
                std_e,
                impl="pallas_fused",
                fused_path="mosaic_worklist_e2e",
            )
        )

    if scope == "full":
        def _full():
            xs, gs = sort_tokens(x, gate, order)
            ys = fused_moe_projections_worklist_device(
                xs, w_up, w_down, gs, eids_j, t0s_j, nvs_j, bt=bt
            )
            return restore_token_order(ys, order)

        run_f = jax.jit(_full)
        jax.block_until_ready(run_f())
        med_f, std_f = _median_ms(run_f)
        rows.append(
            _base_row(
                cfg,
                distribution,
                "full",
                "pallas",
                tile_cfg,
                med_f,
                std_f,
                impl="pallas_fused",
                fused_path="mosaic_worklist_full",
            )
        )
    return rows


def time_case_kernel(
    cfg,
    distribution,
    scope,
    kernel: str,
    tile_cfg: TileConfig = TileConfig(),
    force_jax: bool = False,
):
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution=distribution
    )
    sizes_np = np.asarray(sizes)
    uniform = bool(sizes_np.size and np.all(sizes_np == sizes_np[0]))

    if kernel == "ragged":
        if scope == "proj":
            x_s, g_s = sort_tokens(x, gate, order)
            run = jax.jit(
                lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes)
            )
        else:
            run = jax.jit(
                lambda: moe_ragged(x, w_up, w_down, gate, order, sizes)
            )
        jax.block_until_ready(run())
        med, std = _median_ms(run)
        return _base_row(
            cfg,
            distribution,
            scope,
            kernel,
            tile_cfg,
            med,
            std,
            impl="ragged_dot",
            fused_path="",
        )

    if kernel != "pallas":
        raise ValueError(kernel)

    fused_path = resolve_fused_path(
        uniform_experts=uniform,
        force_jax=force_jax,
        backend=jax.default_backend(),
    )

    # Skewed TPU Mosaic worklist: special timing (kernel + e2e).
    if (
        not force_jax
        and not uniform
        and jax.default_backend() == "tpu"
        and tile_cfg.reuse_token_tiles == 1
        and scope in ("proj", "full")
    ):
        rows = _time_worklist_pallas(cfg, distribution, scope, tile_cfg)
        if rows is not None:
            return rows

    if scope == "proj":
        x_s, g_s = sort_tokens(x, gate, order)
        run = jax.jit(
            lambda: fused_moe_projections(
                x_s,
                w_up,
                w_down,
                g_s,
                sizes,
                tile_cfg=tile_cfg,
                force_jax=force_jax,
                uniform_experts=uniform,
            )
        )
    else:
        run = jax.jit(
            lambda: moe_pallas(
                x,
                w_up,
                w_down,
                gate,
                order,
                sizes,
                tile_cfg=tile_cfg,
                force_jax=force_jax,
                uniform_experts=uniform,
            )
        )

    used_jax = force_jax
    try:
        jax.block_until_ready(run())  # compile excluded
    except Exception as e:
        if force_jax:
            raise
        print(
            f"pallas Mosaic compile failed ({type(e).__name__}); "
            f"falling back to fused JAX residency path"
        )
        return time_case_kernel(
            cfg, distribution, scope, "pallas", tile_cfg, force_jax=True
        )

    # Under jit, non-uniform uses tightened JAX — label accordingly.
    if not uniform and jax.default_backend() == "tpu" and not force_jax:
        # Eager worklist may have failed into jit jax path.
        used_jax = True
        fused_path = "jax_fallback"
    if force_jax:
        used_jax = True
        fused_path = "jax_fallback"
    if uniform and not used_jax:
        fused_path = "mosaic_uniform_control"

    med, std = _median_ms(run)
    impl = "pallas_fused_jax" if used_jax else "pallas_fused"
    return _base_row(
        cfg,
        distribution,
        scope,
        kernel,
        tile_cfg,
        med,
        std,
        impl=impl,
        fused_path=fused_path,
    )


def append_row(row, path=RESULTS, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _profile_proj(cfg=HEADLINE, distribution="balanced"):
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution=distribution
    )
    x_s, g_s = sort_tokens(x, gate, order)
    run = jax.jit(
        lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes)
    )
    jax.block_until_ready(run())
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = PROFILE_ROOT / f"profile_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with jax.profiler.trace(str(out_dir)):
            for _ in range(5):
                jax.block_until_ready(run())
        print(f"profile wrote → {out_dir}")
    except Exception as e:
        print(f"profile skipped: {type(e).__name__}: {e}")


def _run_timing_grid(run_id):
    for dist in ("balanced", "skewed"):
        for scope in SCOPES:
            row = time_case(HEADLINE, dist, scope=scope)
            row["run_id"] = run_id
            append_row(row)
            print(
                f"{dist}/{scope}: median={row['median_ms']:.3f} ms "
                f"std={row['std_ms']:.3f} E>D={row['E_gt_D']}"
            )


def _run_comparison(
    run_id,
    *,
    cfg,
    kernels,
    bts,
    reuses,
    scopes=("proj", "full"),
    force_jax=False,
    tiny_warmup=False,
):
    """Same-session A/B: ragged vs pallas for each (dist, scope, bt, reuse)."""
    if tiny_warmup:
        # Compile-friendly smoke on CORRECT shapes before headline.
        check_correctness("balanced")

    for dist in ("balanced", "skewed"):
        for scope in scopes:
            ragged_row = None
            if "ragged" in kernels or "both" in kernels:
                ragged_row = time_case_kernel(
                    cfg, dist, scope, "ragged", TileConfig()
                )
                ragged_row["run_id"] = run_id
                append_row(ragged_row, COMPARISON, CMP_FIELDS)
                print(
                    f"{dist}/{scope}/ragged: {ragged_row['median_ms']:.3f} ms"
                )

            if "pallas" in kernels or "both" in kernels:
                for bt in bts:
                    for reuse in reuses:
                        tile_cfg = TileConfig(bt=bt, reuse_token_tiles=reuse)
                        prow = time_case_kernel(
                            cfg,
                            dist,
                            scope,
                            "pallas",
                            tile_cfg,
                            force_jax=force_jax,
                        )
                        prows = prow if isinstance(prow, list) else [prow]
                        for row in prows:
                            # Speedup vs same-scope ragged when available.
                            ref = ragged_row
                            if (
                                ref is not None
                                and row["scope"] != ref["scope"]
                                and row["scope"] == "proj"
                            ):
                                pass  # use proj ragged
                            if ref is not None and row["median_ms"] > 0:
                                # Match ragged scope when possible.
                                if row["scope"] == ref["scope"]:
                                    row["speedup_vs_ragged"] = (
                                        ref["median_ms"] / row["median_ms"]
                                    )
                                elif row["scope"] in ("proj", "proj_e2e") and ref["scope"] == "proj":
                                    row["speedup_vs_ragged"] = (
                                        ref["median_ms"] / row["median_ms"]
                                    )
                            row["run_id"] = run_id
                            append_row(row, COMPARISON, CMP_FIELDS)
                            sp = row["speedup_vs_ragged"]
                            sp_s = f"{sp:.3f}x" if sp != "" else "n/a"
                            print(
                                f"{dist}/{row['scope']}/pallas bt={bt} "
                                f"reuse={reuse} impl={row['impl']} "
                                f"path={row.get('fused_path','')}: "
                                f"{row['median_ms']:.3f} ms speedup={sp_s}"
                            )


def write_latency_figure(csv_path=COMPARISON, out_path=None):
    """One bar chart: same-session proj latency ragged vs best pallas."""
    out_path = out_path or (FIGURES / "latency.png")
    if not csv_path.exists():
        print(f"no comparison csv at {csv_path}; skip figure")
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skip figure")
        return

    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        print("empty comparison csv; skip figure")
        return
    # Prefer latest run_id, headline shapes, proj scope.
    run_id = rows[-1]["run_id"]
    subset = [
        r
        for r in rows
        if r["run_id"] == run_id
        and r["scope"] == "proj"
        and r.get("token_count") == str(HEADLINE["T"])
    ]
    if not subset:
        subset = [r for r in rows if r["run_id"] == run_id and r["scope"] == "proj"]
    if not subset:
        print("no proj rows for figure; skip")
        return

    labels = []
    vals = []
    for dist in ("balanced", "skewed"):
        rag = [r for r in subset if r["kernel"] == "ragged" and r["routing"] == dist]
        pal = [
            r
            for r in subset
            if r["kernel"] == "pallas" and r["routing"] == dist
        ]
        if rag:
            labels.append(f"{dist}\nragged")
            vals.append(float(rag[-1]["median_ms"]))
        if pal:
            # Best (lowest latency) pallas config in this session.
            best = min(pal, key=lambda r: float(r["median_ms"]))
            labels.append(
                f"{dist}\npallas\nbt={best.get('bt')}"
            )
            vals.append(float(best["median_ms"]))

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(vals)), vals, color=["#4C78A8", "#F58518"] * ((len(vals) + 1) // 2))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("median latency (ms)")
    ax.set_title(f"MoE proj latency — run_id={run_id}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"wrote figure → {out_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sessions",
        type=int,
        default=1,
        help="repeat the timing grid with a fresh run_id each time",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="best-effort jax.profiler.trace on balanced proj",
    )
    p.add_argument(
        "--kernel",
        choices=("ragged", "pallas", "both", "baseline"),
        default="both",
        help="both=same-session A/B (default); baseline=October ragged-only grid",
    )
    p.add_argument(
        "--bt",
        type=str,
        default="32",
        help="comma-separated BT values for Exp2 (default 32)",
    )
    p.add_argument(
        "--reuse",
        type=str,
        default="1",
        help="comma-separated reuse_token_tiles for Exp3 (default 1)",
    )
    p.add_argument(
        "--force-jax",
        action="store_true",
        help="time fused JAX residency path instead of pallas_call",
    )
    p.add_argument(
        "--tiny",
        action="store_true",
        help="time CORRECT shapes instead of HEADLINE (CPU-friendly)",
    )
    p.add_argument(
        "--figure",
        action="store_true",
        help="write figures/latency.png from comparison.csv",
    )
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="print routing / N_old vs N_new / dispatch path and exit",
    )
    args = p.parse_args(argv)

    meta = _device_meta()
    print(
        f"backend={meta['backend']} device={meta['device_kind']} "
        f"jax={meta['jax_version']} sessions={args.sessions} "
        f"kernel={args.kernel}"
    )
    if args.diagnose:
        from moe_pallas.diagnose_routing import diagnose

        diagnose()
        return

    smoke_ragged_dot()
    print("smoke_ragged_dot: ok")
    check_correctness("balanced")
    check_correctness("skewed")
    print("correctness: ok")

    # bf16 ragged_dot Mosaic needs default precision (not "highest" from checks).
    jax.config.update("jax_default_matmul_precision", "default")
    jax.clear_caches()

    if args.profile:
        _profile_proj()

    bts = [int(x) for x in args.bt.split(",") if x.strip()]
    reuses = [int(x) for x in args.reuse.split(",") if x.strip()]
    cfg = CORRECT if args.tiny else HEADLINE
    kernels = (
        ["ragged", "pallas"]
        if args.kernel == "both"
        else [args.kernel]
        if args.kernel != "baseline"
        else []
    )

    for _ in range(max(1, args.sessions)):
        run_id = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print(f"run_id={run_id}")
        if args.kernel == "baseline":
            _run_timing_grid(run_id)
        else:
            _run_comparison(
                run_id,
                cfg=cfg,
                kernels=kernels,
                bts=bts,
                reuses=reuses,
                force_jax=args.force_jax,
            )

    if args.figure or args.kernel == "both":
        write_latency_figure()


if __name__ == "__main__":
    main()
