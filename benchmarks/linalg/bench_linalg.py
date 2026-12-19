# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Time sdsge_linalg's hand-written loops, BLAS, and the shipped dispatch.

Each round runs the three builds from build_linalg.py in shuffled order, and
batches pool over rounds. Per kernel and size the table gives the median
per-call time on each path, ``sdsge/blas``, and ``base/best`` (baseline over
the faster path). Per kernel it gives the smallest work from which BLAS is
faster at every larger size.

``--load`` formats a saved run instead of timing.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from build_linalg import BUILD_INFO, HERE, LINALG, OVERRIDES, exe_path

PATHS = tuple(OVERRIDES)


def _run(path: str, args: argparse.Namespace) -> dict:
    cmd = [
        str(exe_path(path)),
        "--batches", str(args.batches),
        "--target-ns", str(args.target_ms * 1e6),
        *(["--sizes", ",".join(map(str, args.sizes))] if args.sizes else []),
        *args.kernels,
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    run: dict = {"meta": {}, "kernels": {}, "rows": []}
    for line in out.splitlines():
        if line.startswith("# kernel "):
            _, _, name, threshold = line.split()
            run["kernels"][name] = None if threshold == "-" else threshold
        elif line.startswith("# "):
            key, _, value = line[2:].partition(" ")
            run["meta"][key] = value
        elif line:
            name, n, work, check, *samples = line.split("\t")
            run["rows"].append(
                (name, int(n), int(work), float(check), [float(s) for s in samples])
            )
    return run


def collect(args: argparse.Namespace) -> dict:
    missing = [p for p in PATHS if not exe_path(p).exists()]
    if missing:
        raise SystemExit(f"missing builds {missing}; run build_linalg.py first")
    sources = (HERE / "bench_linalg.c", LINALG, LINALG.with_suffix(".h"))
    newest = max(s.stat().st_mtime for s in sources)
    stale = [p for p in PATHS if exe_path(p).stat().st_mtime < newest]
    if stale:
        raise SystemExit(f"builds {stale} predate their sources; rerun build_linalg.py")
    data: dict = {
        "rounds": args.rounds,
        "batches": args.batches,
        "target_ms": args.target_ms,
        "build": json.loads(BUILD_INFO.read_text()),
        "work": {},
        "check": {p: {} for p in PATHS},
        "samples": {p: {} for p in PATHS},
    }
    order = list(PATHS)
    for r in range(args.rounds):
        random.shuffle(order)
        for path in order:
            print(f"round {r + 1}/{args.rounds}: {path}", file=sys.stderr, flush=True)
            run = _run(path, args)
            data.update(run["meta"])
            data["kernels"] = run["kernels"]
            for name, n, work, check, samples in run["rows"]:
                data["work"].setdefault(name, {})[str(n)] = work
                data["check"][path].setdefault(name, {})[str(n)] = check
                data["samples"][path].setdefault(name, {}).setdefault(
                    str(n), []
                ).extend(samples)
    return data


def _crossover(works: list[int], wins: list[bool]) -> int | None:
    found = None
    for work, win in zip(reversed(works), reversed(wins)):
        if not win:
            break
        found = work
    return found


def _ns(x: float) -> str:
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def summarize(data: dict) -> str:
    lines = [
        f"# {data['config']}",
        f"# core {data['core']}; {data['rounds']} rounds x {data['batches']}"
        f" batches of >= {data['target_ms']} ms",
        f"# {data['build']['cc']} without LTO: the library build can inline sdsge"
        " calls, a small advantage these times leave out",
        "# times are median ns per call",
    ]
    head = (
        f"{'n':>5} {'work':>10} {'baseline':>10} {'sdsge':>10} {'blas':>10}"
        f" {'sdsge/blas':>10} {'base/best':>9} {'relerr':>8}"
    )
    for name, macro in data["kernels"].items():
        if macro is None:
            label = "candidate, not dispatched"
        else:
            value = data["build"]["thresholds"].get(macro)
            label = f"{macro} = {'never' if value is None else value}"
        lines += ["", f"{name}  ({label})", head]
        works, ratios = [], []
        for n, work in data["work"][name].items():
            b, s, l = (float(np.median(data["samples"][p][name][n])) for p in PATHS)
            ref = data["check"]["sdsge"][name][n]
            relerr = max(
                abs(data["check"][p][name][n] - ref) / max(1.0, abs(ref)) for p in PATHS
            )
            works.append(work)
            ratios.append(s / l)
            lines.append(
                f"{n:>5} {work:>10} {_ns(b):>10} {_ns(s):>10} {_ns(l):>10}"
                f" {s / l:>10.2f} {b / min(s, l):>9.2f} {relerr:>8.1e}"
            )
        cross = _crossover(works, [r > 1 for r in ratios])
        lines.append(f"BLAS faster from work {cross if cross is not None else 'never'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--kernels", nargs="+", default=[])
    parser.add_argument("--sizes", nargs="+", type=int, default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("bench_out/linalg"))
    parser.add_argument("--load", type=Path)
    args = parser.parse_args()

    if args.load is not None:
        data = json.loads(args.load.read_text())
    else:
        if args.rounds < 1 or args.batches < 1 or args.target_ms <= 0:
            parser.error("rounds, batches, and target-ms must be positive")
        data = collect(args)
        out = Path(__file__).resolve().parents[1] / args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / "linalg.json").write_text(json.dumps(data))
    table = summarize(data)
    print(table)
    if args.load is None:
        (out / "summary.txt").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
