#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *arguments]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    run("build_data.py")
    run("extract_benchmark_scores.py")
    run("embed.py", "--mode", "all")
    run("analyze_geometry.py")
    run("analyze_retrieval.py")


if __name__ == "__main__":
    main()
