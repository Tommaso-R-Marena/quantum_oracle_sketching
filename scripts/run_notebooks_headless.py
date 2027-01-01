# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Headless executor for notebooks/ that patches Colab-only cells.

    PYTHONPATH=src python scripts/run_notebooks_headless.py [--jobs 2] [name ...]

Strategy:
  1. Copy each notebook to ``results/notebooks_executed/<name>.ipynb``.
  2. Patch:
       - ``subprocess.run([..., 'pip', 'install', ...])`` cells -> no-op
         (the local venv already has everything installed editable).
       - ``MOUNT_DRIVE = True`` -> ``MOUNT_DRIVE = False`` so the Colab
         drive.mount path is skipped.
       - any ``getpass(...)`` IBM token prompt -> set IBM_TOKEN='' and
         force the AerSimulator path (best effort).
  3. Execute via nbclient with a long per-cell timeout.
  4. Also write a sibling .html file for browser viewing.

If a notebook fails, its traceback is captured in the executed .ipynb
(`allow_errors=True`); a one-line summary is printed and added to
``results/raw_data/notebook_run_log.txt``, and the exit code is 1.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter

NB_DIR = Path("notebooks")
OUT_DIR = Path("results/notebooks_executed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = Path("results/raw_data/notebook_run_log.txt")

# Per-cell timeout (s).
# Long enough for an honest run, short enough that a hang doesn't burn the
# whole session.  Heavy real-dataset / IBM-hardware notebooks may legitimately
# exceed this — the runner records the failure and moves on instead of
# blocking forever.
CELL_TIMEOUT = 300

INSTALL_NOOP_HEADER = (
    "# [patched]: in-notebook pip install skipped (local venv already has the package).\n"
)

# Stand-in for a subprocess.CompletedProcess so cells that later do
# `result.stdout` / `result.returncode` keep working.
INSTALL_NOOP_VALUE = (
    "type('_PatchedResult', (), "
    "{'stdout': b'', 'stderr': b'', 'returncode': 0})()"
)

# A self-contained importability shim injected at the top of any cell that
# manipulates sys.path or clones/installs the package. It guarantees ``qos``
# is importable both on Colab (after a clone) and in a local editable install
# WITHOUT performing any network clone or pip install. See Phase 2 (P1).
ENSURE_QOS_SHIM = (
    "# [patched: headless importability shim — no network clone/install]\n"
    "import sys as _sys, os as _os, importlib as _importlib\n"
    "def _ensure_qos_importable():\n"
    "    try:\n"
    "        _importlib.import_module('qos'); return\n"
    "    except ModuleNotFoundError:\n"
    "        pass\n"
    "    for _c in [_os.path.join(_os.getcwd(), 'src'),\n"
    "               _os.path.join(_os.getcwd(), 'quantum_oracle_sketching', 'src'),\n"
    "               '/content/quantum_oracle_sketching/src']:\n"
    "        if _os.path.isdir(_c) and _c not in _sys.path:\n"
    "            _sys.path.insert(0, _c)\n"
    "            try:\n"
    "                _importlib.import_module('qos'); return\n"
    "            except ModuleNotFoundError:\n"
    "                _sys.path.remove(_c)\n"
    "    raise RuntimeError(\"Cannot import 'qos'. Run: pip install -e '.[dev]' from repo root.\")\n"
    "_ensure_qos_importable()\n"
)

# Heuristic detectors. Quote-agnostic ([\"'] ) so both single- and
# double-quoted call styles are caught (the notebooks use double quotes).
RE_PIP_SUBPROC = re.compile(
    r"subprocess\.(?:run|check_call|check_output)\(\s*\[\s*sys\.executable\s*,\s*[\"']-m[\"']\s*,\s*[\"']pip[\"'][^)]*?\)\s*",
    re.M | re.S,
)
RE_PIP_BANG = re.compile(r"^\s*!pip\s+install[^\n]*", re.M)
RE_SHUTIL_RMTREE_REPO = re.compile(
    r"shutil\.rmtree\(\s*_repo\s*\)|if\s+os\.path\.isdir\(\s*_repo\s*\)\s*:\s*shutil\.rmtree\(\s*_repo\s*\)",
    re.M,
)
RE_PIP_INSTALL_GENERIC = re.compile(
    r"subprocess\.(?:run|check_call|check_output)\(\s*\[[^\]]*?[\"']pip[\"'][^\]]*?\][^)]*\)\s*", re.M | re.S
)
RE_GIT_CLONE = re.compile(
    r"subprocess\.(?:run|check_call|check_output)\(\s*\[[^\]]*?[\"']git[\"']\s*,\s*[\"']clone[\"'][^\]]*?\][^)]*\)\s*",
    re.M | re.S,
)
RE_PIP_UNINSTALL = re.compile(
    r"subprocess\.(?:run|check_call|check_output)\(\s*\[[^\]]*?[\"']uninstall[\"'][^\]]*?\][^)]*\)\s*",
    re.M | re.S,
)
RE_MOUNT_TRUE = re.compile(r"MOUNT_DRIVE\s*=\s*True")
RE_USE_HARDWARE_TRUE = re.compile(r"USE_HARDWARE\s*=\s*True")
# Headless: skip the ~30-min IMDb CV sweep (real_datasets_colab); resource-limited.
RE_SKIP_CV_FALSE = re.compile(r"SKIP_CV_SWEEP\s*=\s*False")
RE_FAST_MODE_FALSE = re.compile(r"FAST_MODE\s*=\s*False")
RE_DRIVE_MOUNT = re.compile(r"from\s+google\.colab\s+import\s+drive")
RE_GETPASS = re.compile(r"getpass\.getpass\(|from\s+getpass\s+import\s+getpass")
RE_COLAB_MAGIC = re.compile(r"^%load_ext\s+google\.colab.*$", re.M)
RE_COLAB_IMPORT = re.compile(r"^([ \t]*)(from\s+google\.colab\s+import\s+.+)$", re.M)
# A cell does sys.path manipulation tied to the repo src layout (Colab pattern).
RE_SYSPATH_TOUCH = re.compile(r"sys\.path\.(?:insert|append)\(|sys\.path\s*=")
# shutil.make_archive(...) is a Colab download convenience. Headless it can
# recurse (zipping a tree that contains its own growing output) and blow up
# the disk, so neutralize it to a harmless string expression.
RE_MAKE_ARCHIVE = re.compile(r"shutil\.make_archive\([^)]*\)", re.M | re.S)


def patch_source(src: str) -> tuple[str, list[str]]:
    """Return (patched_source, list_of_applied_patches).

    Strategy: replace only the *offending statements* (pip-install calls,
    repo-rmtree calls), never the whole cell -- because cells often mix
    install logic with imports / setup that we need to keep.
    """
    applied: list[str] = []
    new_src = src

    # 1) Replace each pip-install statement / line, preserving the rest of
    #    the cell so any imports or setup logic survives.
    #    NOTE: we replace with `None` (an expression) rather than `pass`
    #    (a statement) so that `result = subprocess.run(...)` stays valid
    #    Python after the substitution.
    if RE_PIP_SUBPROC.search(new_src):
        new_src = RE_PIP_SUBPROC.sub(INSTALL_NOOP_VALUE + "  # [patched: pip install skipped]\n", new_src)
        applied.append("pip subprocess -> None")
    if RE_PIP_BANG.search(new_src):
        new_src = RE_PIP_BANG.sub("# [patched: !pip install skipped]", new_src)
        applied.append("!pip -> comment")
    if RE_PIP_INSTALL_GENERIC.search(new_src):
        new_src = RE_PIP_INSTALL_GENERIC.sub(
            INSTALL_NOOP_VALUE + "  # [patched: pip install skipped]\n", new_src
        )
        applied.append("generic pip subprocess -> None")
    # Also no-op pip uninstall calls -- if a notebook tries to uninstall
    # the local editable install, downstream cells break.
    if RE_PIP_UNINSTALL.search(new_src):
        new_src = RE_PIP_UNINSTALL.sub(
            INSTALL_NOOP_VALUE + "  # [patched: pip uninstall skipped]\n", new_src
        )
        applied.append("pip uninstall -> None")
    # Also no-op git clone calls -- networked clones don't work in sandboxes
    # and (critically) a relative-path clone re-clones the repo into itself,
    # which can blow up the disk via repeated runs.
    if RE_GIT_CLONE.search(new_src):
        new_src = RE_GIT_CLONE.sub(
            INSTALL_NOOP_VALUE + "  # [patched: git clone skipped]\n", new_src
        )
        applied.append("git clone -> None")
    if RE_SHUTIL_RMTREE_REPO.search(new_src):
        new_src = RE_SHUTIL_RMTREE_REPO.sub(
            "None  # [patched: would have rm -rf the local repo clone]", new_src
        )
        applied.append("repo rmtree -> None")

    # Neutralize shutil.make_archive (Colab download helper; recursion risk).
    if RE_MAKE_ARCHIVE.search(new_src):
        new_src = RE_MAKE_ARCHIVE.sub(
            "'[patched: shutil.make_archive skipped]'", new_src
        )
        applied.append("make_archive -> skipped")

    # P3) Colab IPython magics (%load_ext google.colab.*) -> comment.
    if RE_COLAB_MAGIC.search(new_src):
        new_src = RE_COLAB_MAGIC.sub("# [patched: google.colab magic skipped]", new_src)
        applied.append("google.colab magic -> comment")

    # P5) `from google.colab import ...` -> guarded import (preserve indent).
    if RE_COLAB_IMPORT.search(new_src):
        def _guard(m: re.Match) -> str:
            indent, stmt = m.group(1), m.group(2)
            return (
                f"{indent}try:\n"
                f"{indent}    {stmt}\n"
                f"{indent}except ImportError:\n"
                f"{indent}    pass  # [patched: not on Colab]"
            )
        new_src = RE_COLAB_IMPORT.sub(_guard, new_src)
        applied.append("google.colab import -> try/except")

    # 2) Colab drive mount
    if RE_MOUNT_TRUE.search(new_src):
        new_src = RE_MOUNT_TRUE.sub("MOUNT_DRIVE = False  # patched (no Colab)", new_src)
        applied.append("MOUNT_DRIVE=False")

    # P2) Force USE_HARDWARE = False even when the notebook hard-codes True.
    if RE_USE_HARDWARE_TRUE.search(new_src):
        new_src = RE_USE_HARDWARE_TRUE.sub("USE_HARDWARE = False  # patched", new_src)
        applied.append("USE_HARDWARE=False")

    # Headless: force SKIP_CV_SWEEP=True so the heavy IMDb CV sweep is skipped
    # (it needs about 30 minutes of CPU time).
    if RE_SKIP_CV_FALSE.search(new_src):
        new_src = RE_SKIP_CV_FALSE.sub("SKIP_CV_SWEEP = True  # patched (headless)", new_src)
        applied.append("SKIP_CV_SWEEP=True")

    # Headless: force FAST_MODE=True in real_datasets_colab (full sweeps are multi-hour).
    if RE_FAST_MODE_FALSE.search(new_src):
        new_src = RE_FAST_MODE_FALSE.sub("FAST_MODE = True  # patched (headless)", new_src)
        applied.append("FAST_MODE=True")

    # P4) Rewrite Colab '/content/...' paths to a local results/notebooks_data/
    #     This catches both bare string literals and os.path.join('/content/', ...).
    if "'/content/" in new_src or '"/content/' in new_src:
        new_src = new_src.replace("'/content/", "'./results/notebooks_data/")
        new_src = new_src.replace('"/content/', '"./results/notebooks_data/')
        applied.append("/content/ -> ./results/notebooks_data/")

    # 4) Hard-fail if a getpass IBM token prompt would otherwise block.
    if RE_GETPASS.search(new_src):
        new_src = (
            "import os\n"
            "os.environ.setdefault('IBMQ_TOKEN', '')  # patched: no interactive prompt\n"
            "USE_HARDWARE = False  # patched: force AerSimulator path\n"
            + new_src
        )
        applied.append("disable IBM hardware prompt")

    # P1) If this cell clones/installs/manipulates sys.path for the package,
    #     prepend the importability shim so `qos` resolves from the local
    #     editable install (or the in-repo src/) with no network access.
    if (
        "git clone -> None" in applied
        or "pip subprocess -> None" in applied
        or "generic pip subprocess -> None" in applied
        or RE_SYSPATH_TOUCH.search(src)
    ):
        new_src = ENSURE_QOS_SHIM + new_src
        applied.append("_ensure_qos_importable() prepended")

    return new_src, applied


def execute_notebook(nb_path: Path) -> dict:
    """Patch and execute one notebook.  Returns metadata dict."""
    nb = nbformat.read(nb_path, as_version=4)
    patches: list[tuple[int, list[str]]] = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        new_src, applied = patch_source(cell.source)
        if applied:
            cell.source = new_src
            patches.append((i, applied))

    out_path = OUT_DIR / nb_path.name
    t0 = time.time()
    # Local sockets, each in its own folder: kernels started at the same time
    # can race for a TCP port.
    sockets = tempfile.TemporaryDirectory(prefix="qos-nb-")
    km = AsyncKernelManager(kernel_name="python3")
    if sys.platform != "win32":
        km.transport, km.ip = "ipc", str(Path(sockets.name) / "kernel")
    client = NotebookClient(
        nb,
        km=km,
        timeout=CELL_TIMEOUT,
        allow_errors=True,
        resources={"metadata": {"path": str(nb_path.parent.resolve())}},
    )
    err: str | None = None
    try:
        client.execute()
    except Exception as e:  # pragma: no cover -- surfaces kernel-level failures
        err = repr(e)
    sockets.cleanup()
    dt = time.time() - t0

    nbformat.write(nb, str(out_path))

    # Count cells with errors
    n_err = 0
    first_err = None
    for cell in nb.cells:
        if cell.cell_type == "code":
            for o in cell.get("outputs", []):
                if o.get("output_type") == "error":
                    n_err += 1
                    if first_err is None:
                        first_err = ":".join(o.get("traceback", [""])[-1:])[:200]

    # Export HTML
    html_path = OUT_DIR / (nb_path.stem + ".html")
    try:
        html_exporter = HTMLExporter()
        body, _ = html_exporter.from_notebook_node(nb)
        html_path.write_text(body)
    except Exception as e:  # pragma: no cover
        html_path.write_text(f"<html><body><pre>HTML export failed: {e}</pre></body></html>")

    return {
        "name": nb_path.name,
        "elapsed_s": round(dt, 1),
        "n_err": n_err,
        "first_err": first_err,
        "n_patched": len(patches),
        "exec_err": err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="notebook names without .ipynb (default: all)")
    parser.add_argument("--jobs", type=int, default=1, help="notebooks to run at the same time")
    args = parser.parse_args()
    nbs = sorted(NB_DIR.glob("*.ipynb"))
    if args.names:
        unknown = set(args.names) - {nb.stem for nb in nbs}
        if unknown:
            parser.error(f"no such notebook: {', '.join(sorted(unknown))}")
        nbs = [nb for nb in nbs if nb.stem in args.names]

    # Kernels start in notebooks/, so a relative PYTHONPATH would miss this
    # checkout and silently run an installed copy of the package.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(Path("src").resolve()), os.environ.get("PYTHONPATH", "")) if p
    )

    n_fail = 0
    log_lines = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for meta in pool.map(execute_notebook, nbs):
            failed = bool(meta["n_err"] or meta["exec_err"])
            n_fail += failed
            line = (
                f"{meta['name']:42s}  {'FAIL' if failed else 'OK':4s}  {meta['elapsed_s']:>6.1f}s  "
                f"patches={meta['n_patched']}  errors={meta['n_err']}"
            )
            if meta["first_err"] or meta["exec_err"]:
                line += f"  first_err={meta['first_err'] or meta['exec_err']!r}"
            print(line, flush=True)
            log_lines.append(line)

    if not args.names:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOG_FILE.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        print(f"log -> {LOG_FILE}")
    print(f"{len(nbs) - n_fail}/{len(nbs)} notebooks ran without cell errors.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
