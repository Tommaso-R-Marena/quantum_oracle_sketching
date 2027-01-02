# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Regenerate every CSV, figure and table.

The scripts do not depend on each other and run in parallel; the tables are
built last from their CSV files.

    python scripts/generate_all_figures.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import ROOT

FIGURE_SCRIPTS = (
    "verify_channel_error.py",
    "verify_sample_complexity.py",
    "verify_symmetric_sketch.py",
    "verify_sparse_strategies.py",
    "verify_walsh_learning.py",
    "verify_shadow_readout.py",
    "verify_noise_tradeoff.py",
    "analyze_hardware_run.py",
)
TABLE_SCRIPT = "generate_paper_tables.py"


def run(script: str) -> bool:
    """Run one script, print its output in one piece, and report success."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT / "src"), env.get("PYTHONPATH", "")) if p
    )
    start = time.perf_counter()
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    status = "ok" if done.returncode == 0 else f"FAILED ({done.returncode})"
    print(f"== {script}: {status}, {time.perf_counter() - start:.1f} s\n{done.stdout}{done.stderr}",
          flush=True)
    return done.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        ok = all(list(pool.map(run, FIGURE_SCRIPTS)))
    if not ok:
        print("Some scripts failed; tables were not rebuilt.")
        return 1
    return 0 if run(TABLE_SCRIPT) else 1


if __name__ == "__main__":
    sys.exit(main())
