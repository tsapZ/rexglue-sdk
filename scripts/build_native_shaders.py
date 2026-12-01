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
    # Directory of the source, relative to the repository root; the generated
    # header is written beside it.
    directory: Path = NATIVE_DIR
    # Namespace of the generated SPIR-V word arrays.
    namespace: str = "rex::graphics::native"
    # Extra comment lines placed at the top of the generated header (licensing).
    license_header: tuple[str, ...] = ()


_COLOR_RESOLVE_FORMATS = (
    ("Rgba8", ()),
    ("Rgb10a2", ("FORMAT_RGB10A2",)),
    ("Rg16f", ("FORMAT_RG16F",)),
    ("Rgba16f", ("FORMAT_RGBA16F",)),
    ("R32f", ("FORMAT_R32F",)),
)

SHADERS = (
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
        "depth_to_r32f.comp",
        "depth_to_r32f_spirv.h",
        "glslangValidator",
        "comp",
        ("-g0",),
        (Variant("kDepthToR32f"), Variant("kDepthToR32fMsaa", ("MULTISAMPLE",))),
    ),
    Shader(
        "camera_motion.comp",
        "camera_motion_spirv.h",
        "glslangValidator",
        "comp",
        ("-g0",),
        (Variant("kCameraMotion"),),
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
    Shader(
        "sgsr2_convert.comp",
        "vulkan_spirv/sgsr2_convert_cs.h",
        "glslc",
        "compute",
        ("-O",),
        (Variant("kSgsr2Convert"),),
        Path("src/ui/shaders"),
        "rex::ui::vulkan::shaders",
        (
            "// Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2) shaders:",
            "// Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.",
            "// SPDX-License-Identifier: BSD-3-Clause",
        ),
    ),
    Shader(
        "sgsr2_upscale.comp",
        "vulkan_spirv/sgsr2_upscale_cs.h",
        "glslc",
        "compute",
        ("-O",),
        (
            Variant("kSgsr2UpscaleRgb10A2", ("OUT_IMAGE_FORMAT=rgb10_a2", "OUT_CLAMP")),
            Variant("kSgsr2UpscaleRgba8", ("OUT_IMAGE_FORMAT=rgba8", "OUT_CLAMP")),
            Variant("kSgsr2UpscaleRgba16f", ("OUT_IMAGE_FORMAT=rgba16f",)),
        ),
        Path("src/ui/shaders"),
        "rex::ui::vulkan::shaders",
        (
            "// Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2) shaders:",
            "// Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.",
            "// SPDX-License-Identifier: BSD-3-Clause",
        ),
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
    command = compile_command(shader, variant, root / shader.directory / shader.source, output)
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
        *shader.license_header,
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        f"namespace {shader.namespace} {{",
    ]
    for variant, words in arrays:
        lines.append("")
        lines.append(f"// {describe(shader, variant)}")
        lines.append(f"inline constexpr uint32_t {variant.name}[] = {{")
        for i in range(0, len(words), 8):
            lines.append("    " + ", ".join(f"0x{w:08x}" for w in words[i : i + 8]) + ",")
        lines.append("};")
    lines.append("")
    lines.append(f"}}  // namespace {shader.namespace}")
    lines.append("")
    return "\n".join(lines)


def build(root: Path) -> dict[Path, str]:
    headers: dict[Path, str] = {}
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for shader in SHADERS:
            arrays = [(v, compile_words(shader, v, root, scratch)) for v in shader.variants]
            headers[root / shader.directory / shader.header] = render_header(shader, arrays)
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
