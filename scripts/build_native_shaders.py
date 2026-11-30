#!/usr/bin/env python3
"""Compile the rexgpu-native shaders into the C++ headers next to them.

The native Vulkan plugin embeds its few compute and fragment shaders as SPIR-V
word arrays (src/graphics/native/*_spirv.h). This script is the one place that
records how each array is built. Run it after editing a shader:

    python3 scripts/build_native_shaders.py

and `--check` to verify that every header matches its shader source (used by the
`native_shaders_up_to_date` test when glslc and glslangValidator are installed).
Only the standard library is used.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

NATIVE_DIR = Path("src/graphics/native")


@dataclass(frozen=True)
class Variant:
    name: str
    defines: tuple[str, ...] = ()


@dataclass(frozen=True)
class Shader:
    source: str
    header: str
    # "glslc" or "glslangValidator"
    compiler: str
    stage: str
    extra_args: tuple[str, ...] = ()
    variants: tuple[Variant, ...] = field(default_factory=tuple)


_COLOR_RESOLVE_FORMATS = (
    ("Rgba8", ()),
    ("Rgb10a2", ("FORMAT_RGB10A2",)),
    ("Rg16f", ("FORMAT_RG16F",)),
    ("Rgba16f", ("FORMAT_RGBA16F",)),
    ("R32f", ("FORMAT_R32F",)),
)

# EDRAM ownership transfers between render targets of different formats or sample counts:
# source kind, source / destination multisampling and output kind (OUT_DEPTH writes stencil only
# with STENCIL_EXPORT; otherwise stencil comes from OUT_STENCILBIT passes). SRC_UINT reads a f16
# color source through a raw uint scratch image, OUT_COLOR_UINT writes a f16 color destination
# through one.
_EDRAM_TRANSFER_SOURCES = (("Color", ()), ("Depth", ("SRC_DEPTH",)))
_EDRAM_TRANSFER_OUTPUTS = (
    ("Color", ("OUT_COLOR",)),
    ("ColorUint", ("OUT_COLOR_UINT",)),
    ("Depth", ("OUT_DEPTH",)),
    ("DepthStencil", ("OUT_DEPTH", "STENCIL_EXPORT")),
    ("StencilBit", ("OUT_STENCILBIT",)),
)


def _edram_transfer_variants() -> tuple[Variant, ...]:
    variants = []
    for source, source_defines in _EDRAM_TRANSFER_SOURCES:
        for src_uint, src_uint_defines in (("", ()), ("Uint", ("SRC_UINT",))):
            # Depth sources keep their bits through the existing depth path.
            if source == "Depth" and src_uint:
                continue
            for src_ms, src_ms_defines in (("", ()), ("Ms", ("SRC_MS",))):
                for dst_ms, dst_ms_defines in (("", ()), ("DstMs", ("DST_MS",))):
                    for output, output_defines in _EDRAM_TRANSFER_OUTPUTS:
                        variants.append(
                            Variant(
                                f"kEdramTransfer{source}{src_uint}{src_ms}To{output}{dst_ms}",
                                source_defines
                                + src_uint_defines
                                + src_ms_defines
                                + dst_ms_defines
                                + output_defines,
                            )
                        )
    return tuple(variants)


SHADERS = (
    Shader(
        "edram_transfer.vert",
        "edram_transfer_vert_spirv.h",
        "glslc",
        "vertex",
        ("-O",),
        (Variant("kEdramTransferVertex"),),
    ),
    Shader(
        "edram_transfer.frag",
        "edram_transfer_spirv.h",
        "glslc",
        "fragment",
        ("-O",),
        _edram_transfer_variants(),
    ),
    Shader(
        "color_resolve.comp",
        "color_resolve_spirv.h",
        "glslc",
        "compute",
        ("-O",),
        tuple(
            variant
            for name, defines in _COLOR_RESOLVE_FORMATS
            for variant in (
                Variant(f"kColorResolve{name}", defines),
                Variant(f"kColorResolve{name}1x", defines + ("SINGLE_SAMPLE",)),
            )
        ),
    ),
    Shader(
        "depth_pack_rgba8.comp",
        "depth_pack_rgba8_spirv.h",
        "glslc",
        "compute",
        ("-O",),
        (Variant("kDepthPackRgba8"),),
    ),
    Shader(
        "depth_resolve.comp",
        "depth_resolve_spirv.h",
        "glslangValidator",
        "comp",
        (),
        (Variant("kDepthResolve"), Variant("kDepthResolveMsaa", ("MULTISAMPLE",))),
    ),
    Shader(
        "edram_depth_clear.frag",
        "edram_depth_clear_spirv.h",
        "glslangValidator",
        "frag",
        (),
        (
            Variant("kEdramDepthClear"),
            # RG16F and R32F targets take the word through an integer view of the
            # same image, so NaN bit patterns survive.
            Variant("kEdramDepthClearRg16fUint", ("CLEAR_UINT_RG16F",)),
            Variant("kEdramDepthClearR32fUint", ("CLEAR_UINT_R32F",)),
        ),
    ),
    Shader(
        "output_gamma.comp",
        "output_gamma_spirv.h",
        "glslangValidator",
        "comp",
        ("-g0",),
        (Variant("kOutputGamma"),),
    ),
)


def compile_command(shader: Shader, variant: Variant, source: Path, output: Path) -> list[str]:
    defines = [f"-D{d}" for d in variant.defines]
    if shader.compiler == "glslc":
        return [
            "glslc",
            f"-fshader-stage={shader.stage}",
            "--target-env=vulkan1.0",
            *shader.extra_args,
            *defines,
            str(source),
            "-o",
            str(output),
        ]
    return [
        "glslangValidator",
        "-V",
        *shader.extra_args,
        *defines,
        "-S",
        shader.stage,
        str(source),
        "-o",
        str(output),
    ]


def describe(shader: Shader, variant: Variant) -> str:
    args = compile_command(shader, variant, Path(shader.source), Path("out.spv"))
    return " ".join(args)


def compile_words(shader: Shader, variant: Variant, root: Path, scratch: Path) -> list[int]:
    output = scratch / f"{variant.name}.spv"
    command = compile_command(shader, variant, root / NATIVE_DIR / shader.source, output)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout}{result.stderr}")
    data = output.read_bytes()
    if len(data) % 4:
        raise RuntimeError(f"{output} is not a whole number of SPIR-V words")
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def render_header(shader: Shader, arrays: list[tuple[Variant, list[int]]]) -> str:
    lines = [
        f"// Generated by scripts/build_native_shaders.py from {shader.source}; do not edit.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace rex::graphics::native {",
    ]
    for variant, words in arrays:
        lines.append("")
        lines.append(f"// {describe(shader, variant)}")
        lines.append(f"inline constexpr uint32_t {variant.name}[] = {{")
        for i in range(0, len(words), 8):
            lines.append("    " + ", ".join(f"0x{w:08x}" for w in words[i : i + 8]) + ",")
        lines.append("};")
    lines.append("")
    lines.append("}  // namespace rex::graphics::native")
    lines.append("")
    return "\n".join(lines)


def build(root: Path) -> dict[Path, str]:
    headers: dict[Path, str] = {}
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for shader in SHADERS:
            arrays = [(v, compile_words(shader, v, root, scratch)) for v in shader.variants]
            headers[root / NATIVE_DIR / shader.header] = render_header(shader, arrays)
    return headers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile the rexgpu-native shader headers.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--check", action="store_true", help="fail if a header differs from its shader"
    )
    args = parser.parse_args(argv)
    missing = [tool for tool in ("glslc", "glslangValidator") if not shutil.which(tool)]
    if missing:
        print(f"missing shader compiler(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        headers = build(args.root)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    stale = []
    for path, text in headers.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        if args.check:
            stale.append(path)
        else:
            # Path.write_text takes newline= only from Python 3.10.
            with path.open("w", encoding="utf-8", newline="\n") as out:
                out.write(text)
            print(f"wrote {path.relative_to(args.root)}")
    if stale:
        for path in stale:
            print(
                f"{path.relative_to(args.root)} is out of date; "
                "run python3 scripts/build_native_shaders.py",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
