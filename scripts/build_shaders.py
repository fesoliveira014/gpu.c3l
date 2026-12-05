#!/usr/bin/env python3
"""Compile every repository shader.

The shaders of examples/getting_started, test/c3sl, and test/shaders are c3sl
files, compiled with c3slc. The script also assembles the SPIR-V assembly
fixtures of test/shaders. The shared types of the shaders are C3 files, so no
schema step exists: the records of gpu/gpu.c3i and their GLSL twins in
include/shaders/generated/shader_abi.glsl are hand-written.

C3SL_ROOT names the c3sl checkout (the default is the submodule
lib/c3sl), and C3SLC names the compiler (the default is build/c3slc
in that checkout). Build c3slc first. Set SPIRV_AS to point at a specific
spirv-as binary.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

C3SL_ROOT = Path(os.environ.get("C3SL_ROOT", ROOT / "lib" / "c3sl"))
C3SL_SHADER_DIRS = [
    "examples/getting_started/shaders", "examples/shader_reload/shaders", "test/c3sl/shaders", "test/shaders",
]


def build_c3sl():
    c3slc = os.environ.get("C3SLC", str(C3SL_ROOT / "build" / "c3slc"))
    library = C3SL_ROOT / "lib" / "c3sl.c3l"
    for shader_dir in C3SL_SHADER_DIRS:
        source_dir = ROOT / shader_dir
        out_dir = source_dir / "generated"
        out_dir.mkdir(exist_ok=True)
        for shader in sorted(source_dir.glob("*.c3sl")):
            subprocess.run(
                [
                    c3slc, "-o", str(out_dir), "-I", str(library), "-I", str(ROOT / "gpu"),
                    "-I", str(source_dir), str(shader),
                ],
                check=True,
            )
            print(f"compiled {shader.relative_to(ROOT)} with c3slc")


def assemble_fixtures():
    sources = sorted((ROOT / "test" / "shaders").glob("*.spvasm"))
    if not sources:
        return
    spirv_as = shutil.which(os.environ.get("SPIRV_AS", "spirv-as"))
    if spirv_as is None:
        sys.exit("build_shaders: spirv-as not found (set SPIRV_AS or add it to PATH)")
    out_dir = ROOT / "test" / "src" / "shaders"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in sources:
        out = out_dir / (src.stem + ".spv")
        subprocess.run(
            [spirv_as, "--target-env", "vulkan1.3", str(src), "-o", str(out)],
            check=True,
        )
        print(f"assembled {out}")


def main():
    build_c3sl()
    assemble_fixtures()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
