"""Step 1 — routing / iteration-budget / dispatch-path diagnostics (no kernel opts)."""
from __future__ import annotations

import argparse

import numpy as np

from moe_pallas.pallas_kernel import TileConfig, resolve_fused_path
from moe_pallas.routing import make_routing


def iteration_budgets(group_sizes: np.ndarray, bt: int):
    sizes = np.asarray(group_sizes, dtype=np.int64)
    E = sizes.shape[0]
    T = int(sizes.sum())
    n_old = E * ((T + bt - 1) // bt)
    n_new = int(np.sum((sizes + bt - 1) // bt))
    return {
        "T": T,
        "E": E,
        "bt": bt,
        "N_old": n_old,
        "N_new": n_new,
        "ratio_old_over_new": (n_old / n_new) if n_new else float("inf"),
        "nonempty": int(np.sum(sizes > 0)),
        "zeros": int(np.sum(sizes == 0)),
        "min": int(sizes.min()) if sizes.size else 0,
        "median": float(np.median(sizes)) if sizes.size else 0.0,
        "max": int(sizes.max()) if sizes.size else 0,
        "expert0": int(sizes[0]) if sizes.size else 0,
        "expert0_share": float(sizes[0] / T) if T else 0.0,
    }


def diagnose(
    T: int = 8192,
    E: int = 256,
    seed: int = 4,
    bt: int = 32,
    distributions=("balanced", "skewed"),
):
    import jax

    backend = jax.default_backend()
    print(f"backend={backend} devices={jax.devices()}")
    for dist in distributions:
        _, _, sizes = make_routing(T, E, seed=seed, distribution=dist)
        sizes_np = np.asarray(sizes)
        uniform = bool(sizes_np.size and np.all(sizes_np == sizes_np[0]))
        path = resolve_fused_path(
            uniform_experts=uniform,
            force_jax=False,
            backend=backend,
        )
        stats = iteration_budgets(sizes_np, bt)
        print(f"\n=== {dist} (seed={seed}, BT={bt}) ===")
        print(
            f"nonempty={stats['nonempty']} zeros={stats['zeros']} "
            f"min={stats['min']} median={stats['median']:.1f} max={stats['max']}"
        )
        print(
            f"expert0={stats['expert0']} share={stats['expert0_share']:.3f} "
            f"path={path} uniform={uniform}"
        )
        print(
            f"N_old={stats['N_old']} N_new={stats['N_new']} "
            f"ratio={stats['ratio_old_over_new']:.1f}x"
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--T", type=int, default=8192)
    p.add_argument("--E", type=int, default=256)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--bt", type=int, default=32)
    args = p.parse_args(argv)
    diagnose(T=args.T, E=args.E, seed=args.seed, bt=args.bt)


if __name__ == "__main__":
    main()
