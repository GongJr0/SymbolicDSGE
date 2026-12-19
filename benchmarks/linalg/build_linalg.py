# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Build bench_linalg.c three ways against the installed sdsge-openblas.

``baseline`` keeps the shipped thresholds, ``sdsge`` forces every threshold to
the hand-written loops, and ``blas`` forces every threshold to BLAS or LAPACK.
Compiler flags are setup.py's without OpenMP and LTO. Windows builds with
clang-cl, elsewhere ``$CC`` or ``cc``. The shipped threshold values are read
from the preprocessor for the same target and written to build.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import sdsge_openblas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMON = ROOT / "SymbolicDSGE" / "_ckernels" / "_common"
LINALG = COMMON / "sdsge_linalg.c"
BUILD = HERE / "build"
BUILD_INFO = BUILD / "build.json"
WINDOWS = os.name == "nt"
OVERRIDES = {"baseline": None, "sdsge": "INT64_MAX", "blas": "0"}
NAME = r"SDSGE_(?:BLAS|LAPACK)_\w+"


def exe_path(path: str) -> Path:
    return BUILD / f"bench_linalg_{path}{'.exe' if WINDOWS else ''}"


def _compile_flags() -> list[str]:
    sys.path.insert(0, str(ROOT))
    from setup import _compile_args

    return [f for f in _compile_args() if "openmp" not in f and "flto" not in f]


def _threshold_names() -> list[str]:
    src = LINALG.read_text(encoding="utf-8")
    defined = set(re.findall(rf"#\s*define\s+({NAME})", src))
    unguarded = defined - set(re.findall(rf"#\s*ifndef\s+({NAME})", src))
    if unguarded:
        raise SystemExit(f"thresholds without #ifndef: {sorted(unguarded)}")
    return sorted(defined)


def _shipped_values(cc: str, flags: list[str], includes: list[str]) -> dict:
    if WINDOWS:
        cmd = [cc, "/nologo", "/E", "/clang:-dM", *flags, *includes, str(LINALG)]
    else:
        cmd = [cc, "-E", "-dM", *flags, *includes, str(LINALG)]
    macros = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    values: dict[str, int | None] = {}
    for name, value in re.findall(rf"^#define ({NAME}) (.+)$", macros, re.M):
        values[name] = int(value) if value.strip().isdigit() else None
    return values


def build(cc: str) -> None:
    flags = _compile_flags()
    names = _threshold_names()
    lib_dir = sdsge_openblas.get_lib_dir()
    lib = sdsge_openblas.get_library()
    dirs = [str(COMMON), sdsge_openblas.get_include_dir()]
    sources = [str(HERE / "bench_linalg.c"), str(LINALG)]
    includes = [("/I" if WINDOWS else "-I") + d for d in dirs]
    BUILD.mkdir(exist_ok=True)

    for path, value in OVERRIDES.items():
        defines = [f"{n}={value}" for n in names] if value is not None else []
        if path == "blas":
            defines.append("SDSGE_BENCH_BLAS")
        if WINDOWS:
            obj_dir = BUILD / f"obj_{path}"
            obj_dir.mkdir(exist_ok=True)
            cmd = [
                cc, "/nologo", *flags, *includes,
                *(f"/D{d}" for d in defines),
                f"/Fo{obj_dir}{os.sep}", f"/Fe{exe_path(path)}", *sources,
                "/link", f"/LIBPATH:{lib_dir}", f"{lib}.lib",
            ]  # fmt: skip
        else:
            cmd = [
                cc, *flags, *includes, *(f"-D{d}" for d in defines),
                "-o", str(exe_path(path)), *sources,
                f"-L{lib_dir}", f"-l{lib}", f"-Wl,-rpath,{lib_dir}", "-lm",
            ]  # fmt: skip
        print(f"building {exe_path(path).name}", flush=True)
        subprocess.run(cmd, check=True)

    if WINDOWS:
        for dll in Path(lib_dir).glob("*.dll"):
            shutil.copy2(dll, BUILD)
    info = {
        "cc": cc,
        "flags": flags,
        "thresholds": _shipped_values(cc, flags, includes),
    }
    BUILD_INFO.write_text(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cc", default="clang-cl" if WINDOWS else os.environ.get("CC", "cc")
    )
    build(parser.parse_args().cc)


if __name__ == "__main__":
    main()
