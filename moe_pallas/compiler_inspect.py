"""Inspect Pallas Mosaic dumps and ragged_dot StableHLO/HLO lowering.

Does not claim hardware MXU utilisation from IR alone.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp

from moe_pallas.benchmark import HEADLINE, make_case
from moe_pallas.pallas_kernel import TileConfig, fused_moe_projections
from moe_pallas.ragged_baseline import ragged_projections
from moe_pallas.routing import make_routing, sort_tokens

OUT_DIR = Path(__file__).resolve().parent / "results" / "compiler_inspect"
NOTES = OUT_DIR / "notes.md"


def _setup_headline():
    cfg = HEADLINE
    x, w_up, w_down, gate = make_case(**cfg, seed=3)
    _, order, sizes = make_routing(
        cfg["T"], cfg["E"], seed=4, distribution="balanced"
    )
    x_s, g_s = sort_tokens(x, gate, order)
    return x_s, w_up, w_down, g_s, sizes, cfg


def inspect_ragged_config():
    lines = ["## Ragged config / lowering\n"]
    flag = None
    try:
        flag = jax.config.jax_ragged_dot_use_ragged_dot_instruction
        lines.append(
            f"- `jax_ragged_dot_use_ragged_dot_instruction` = **{flag}**\n"
        )
    except Exception as e:
        lines.append(f"- could not read ragged_dot instruction flag: {e}\n")
        # try getattr on config
        for name in dir(jax.config):
            if "ragged" in name.lower():
                lines.append(f"- config attr `{name}` = {getattr(jax.config, name)}\n")
    return lines, flag


def dump_ragged_hlo(x_s, w_up, w_down, g_s, sizes):
    lines = ["## Ragged projections — StableHLO / HLO text\n"]
    fn = jax.jit(lambda: ragged_projections(x_s, w_up, w_down, g_s, sizes))
    # Lower to StableHLO
    try:
        lowered = fn.lower()
        stable = lowered.as_text(dialect="stablehlo")
        path = OUT_DIR / "ragged_proj.stablehlo.txt"
        path.write_text(stable)
        lines.append(f"- wrote `{path.name}` ({len(stable)} chars)\n")
        for pat, label in [
            (r"ragged_dot", "ragged_dot"),
            (r"chlo\.ragged_dot", "chlo.ragged_dot"),
            (r"stablehlo\.dot", "stablehlo.dot"),
            (r"dot_general", "dot_general"),
        ]:
            n = len(re.findall(pat, stable))
            lines.append(f"- StableHLO matches `{label}`: **{n}**\n")
    except Exception as e:
        lines.append(f"- StableHLO dump FAILED: {type(e).__name__}: {e}\n")
        stable = ""

    try:
        compiled = fn.lower().compile()
        # Best-effort HLO
        hlo = None
        for attr in ("as_text", "hlo_modules", "_executable"):
            pass
        try:
            hlo = compiled.as_text()
        except Exception:
            try:
                hlo = str(compiled.runtime_executable())
            except Exception as e2:
                lines.append(f"- compiled text unavailable: {e2}\n")
                hlo = ""
        if hlo:
            path = OUT_DIR / "ragged_proj.compiled.txt"
            path.write_text(hlo if isinstance(hlo, str) else str(hlo))
            lines.append(f"- wrote `{path.name}` ({len(path.read_text())} chars)\n")
            text = path.read_text()
            for pat, label in [
                (r"ragged.?dot", "ragged_dot-ish"),
                (r"fusion", "fusion"),
                (r"custom-call", "custom-call"),
            ]:
                n = len(re.findall(pat, text, flags=re.I))
                lines.append(f"- compiled matches `{label}`: **{n}**\n")
    except Exception as e:
        lines.append(f"- compile/HLO FAILED: {type(e).__name__}: {e}\n")
    return lines


def dump_pallas_mosaic(x_s, w_up, w_down, g_s, sizes, cfg):
    lines = ["## Pallas Mosaic dump (control)\n"]
    dump_root = OUT_DIR / "mosaic_dump"
    dump_root.mkdir(parents=True, exist_ok=True)
    # XLA flags for this process
    flags = [
        f"--xla_mosaic_dump_to={dump_root}",
        "--xla_enable_transpose_trace",
    ]
    prev = os.environ.get("XLA_FLAGS", "")
    os.environ["XLA_FLAGS"] = (prev + " " + " ".join(flags)).strip()
    lines.append(f"- XLA_FLAGS += `{' '.join(flags)}`\n")

    bt = cfg["T"] // cfg["E"]
    fn = jax.jit(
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
    try:
        y = fn()
        jax.block_until_ready(y)
        lines.append("- control kernel compiled and ran OK\n")
    except Exception as e:
        lines.append(f"- control run FAILED: {type(e).__name__}: {e}\n")

    # Collect dump files
    dump_files = sorted(dump_root.rglob("*")) if dump_root.exists() else []
    files = [p for p in dump_files if p.is_file()]
    lines.append(f"- mosaic dump files found: **{len(files)}** under `{dump_root.name}/`\n")
    for p in files[:40]:
        lines.append(f"  - `{p.relative_to(OUT_DIR)}` ({p.stat().st_size} B)\n")
    if len(files) > 40:
        lines.append(f"  - ... and {len(files) - 40} more\n")

    # Grep dumps for checklist keywords
    keywords = [
        "matmul",
        "dot",
        "transpose",
        "layout",
        "relayout",
        "vmem",
        "dma",
        "pad",
        "mxu",
        "vector",
    ]
    blob = ""
    for p in files[:80]:
        try:
            blob += p.read_text(errors="ignore")[:200_000]
        except Exception:
            pass
    lines.append("\n### Keyword hits in dump text (best-effort)\n")
    if not blob:
        lines.append("- no dump text readable (flag may be unsupported on this runtime)\n")
    else:
        for kw in keywords:
            n = len(re.findall(re.escape(kw), blob, flags=re.I))
            lines.append(f"- `{kw}`: {n}\n")

    # Also StableHLO of pallas call
    try:
        text = fn.lower().as_text(dialect="stablehlo")
        path = OUT_DIR / "pallas_proj.stablehlo.txt"
        path.write_text(text)
        lines.append(f"\n- wrote `{path.name}` ({len(text)} chars)\n")
        for pat, label in [
            (r"tpu", "tpu"),
            (r"custom_call", "custom_call"),
            (r"dot", "dot"),
        ]:
            lines.append(
                f"- Pallas StableHLO `{label}`: {len(re.findall(pat, text, re.I))}\n"
            )
    except Exception as e:
        lines.append(f"- Pallas StableHLO FAILED: {e}\n")

    os.environ["XLA_FLAGS"] = prev
    return lines


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"backend={jax.default_backend()} jax={jax.__version__} "
        f"device={jax.devices()[0]}"
    )
    jax.config.update("jax_default_matmul_precision", "default")

    parts = [
        f"# Compiler inspection\n\n"
        f"- backend: `{jax.default_backend()}`\n"
        f"- jax: `{jax.__version__}`\n"
        f"- device: `{jax.devices()[0]}`\n\n"
    ]
    cfg_lines, flag = inspect_ragged_config()
    parts.extend(cfg_lines)
    parts.append("\n")

    x_s, w_up, w_down, g_s, sizes, cfg = _setup_headline()
    parts.extend(dump_ragged_hlo(x_s, w_up, w_down, g_s, sizes))
    parts.append("\n")
    parts.extend(dump_pallas_mosaic(x_s, w_up, w_down, g_s, sizes, cfg))

    parts.append(
        "\n## Checklist status\n\n"
        "| Item | Status |\n|------|--------|\n"
        "| MXU matrix ops in Mosaic dump | see keyword hits / files |\n"
        "| Padding / tile dims | see dump |\n"
        "| Relayouts / transpose fusion | transpose_trace + keyword hits |\n"
        "| VMEM / spills | best-effort; may be invisible |\n"
        "| Ragged `chlo.ragged_dot` | see StableHLO counts |\n"
        f"| `jax_ragged_dot_use_ragged_dot_instruction` | `{flag}` |\n"
        "\n**Note:** Mosaic IR does not equal hardware MXU utilisation %.\n"
    )

    NOTES.write_text("".join(parts))
    print(NOTES.read_text())
    print(f"\nNotes → {NOTES}")


if __name__ == "__main__":
    main()
