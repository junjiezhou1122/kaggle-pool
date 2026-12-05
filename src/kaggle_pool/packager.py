"""Transparent code packager: converts a single .py, shell command, or multi-file project into a Kaggle kernel bundle."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
import zipfile
from typing import Optional

from kaggle_pool.models import AccelSpec

IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".DS_Store",
    "dist",
    "build",
}


def sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug or "kpool-job")[:50]


def build_shell_runner(shell_cmd: str) -> str:
    return (
        "import subprocess, sys\n"
        f"cmd = {shell_cmd!r}\n"
        'print(f"[kaggle-pool] Running shell command: {cmd}", flush=True)\n'
        "rc = subprocess.call(cmd, shell=True)\n"
        "if rc != 0:\n"
        "    sys.exit(rc)\n"
    )


def build_dir_bundle_runner(
    project_dir: Path,
    entrypoint: str,
    extra_args: list[str] | None = None,
    max_bundle_mb: float = 15.0,
) -> tuple[str, int, int]:
    """Zip all non-ignored files in `project_dir` and embed into a self-extracting runner.py."""
    buf = io.BytesIO()
    file_count = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(project_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(project_dir)
            if any(part in IGNORE_DIRS for part in rel.parts):
                continue
            if path.suffix in {".pyc", ".pyo"}:
                continue
            zf.write(path, arcname=str(rel))
            file_count += 1

    raw_bytes = buf.getvalue()
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > max_bundle_mb:
        raise ValueError(
            f"Project bundle is {size_mb:.2f} MB (limit {max_bundle_mb:.1f} MB). "
            "Upload large data/weights as a Kaggle Dataset and pass --dataset user/slug."
        )

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    argv = ["python3", entrypoint] + (extra_args or [])
    runner = (
        "import base64, io, os, subprocess, sys, zipfile\n"
        f"BUNDLE_B64 = {b64!r}\n"
        'workdir = "/kaggle/working/_kpool_src"\n'
        "os.makedirs(workdir, exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))) as zf:\n"
        "    zf.extractall(workdir)\n"
        "os.chdir(workdir)\n"
        f"cmd = {argv!r}\n"
        'print(f"[kaggle-pool] Extracted bundle ({len(os.listdir(workdir))} top-level items), running: {cmd}", flush=True)\n'
        "rc = subprocess.call(cmd)\n"
        "if rc != 0:\n"
        "    sys.exit(rc)\n"
    )
    return runner, file_count, len(raw_bytes)


def prepare_kernel_dir(
    staging_dir: Path,
    username: str,
    slug: str,
    title: str,
    accel: AccelSpec,
    source_path: Optional[Path] = None,
    shell_cmd: Optional[str] = None,
    entrypoint: Optional[str] = None,
    extra_args: list[str] | None = None,
    datasets: list[str] | None = None,
    internet: bool = True,
    private: bool = True,
    max_bundle_mb: float = 15.0,
) -> dict:
    """Create staging_dir containing runner.py (or .ipynb) and kernel-metadata.json."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    kernel_type = "script"
    code_file = "runner.py"
    bundle_info: dict = {}

    if shell_cmd is not None:
        (staging_dir / code_file).write_text(build_shell_runner(shell_cmd), encoding="utf-8")
        bundle_info = {"mode": "shell"}
    elif source_path is not None:
        if source_path.is_dir():
            entry = entrypoint or "main.py"
            if not (source_path / entry).exists():
                raise FileNotFoundError(
                    f"Entrypoint '{entry}' not found inside '{source_path}'. Specify --entry <script.py>."
                )
            runner_code, nfiles, nbytes = build_dir_bundle_runner(
                source_path, entry, extra_args=extra_args, max_bundle_mb=max_bundle_mb
            )
            (staging_dir / code_file).write_text(runner_code, encoding="utf-8")
            bundle_info = {"mode": "dir-bundle", "files": nfiles, "zip_bytes": nbytes, "entry": entry}
        elif source_path.suffix == ".ipynb":
            kernel_type = "notebook"
            code_file = source_path.name
            (staging_dir / code_file).write_bytes(source_path.read_bytes())
            bundle_info = {"mode": "notebook"}
        else:
            if extra_args:
                # Wrap single script so CLI args are forwarded cleanly
                src_text = source_path.read_text(encoding="utf-8")
                argv = ["python3", "_script.py"] + extra_args
                wrapped = (
                    "import subprocess, sys\n"
                    f"open('_script.py', 'w', encoding='utf-8').write({src_text!r})\n"
                    f"sys.exit(subprocess.call({argv!r}))\n"
                )
                (staging_dir / code_file).write_text(wrapped, encoding="utf-8")
            else:
                (staging_dir / code_file).write_bytes(source_path.read_bytes())
            bundle_info = {"mode": "script"}
    else:
        raise ValueError("Specify either a script/directory path or --sh <command>")

    metadata = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": str(private).lower(),
        "enable_gpu": str(accel.enable_gpu).lower(),
        "enable_tpu": str(accel.enable_tpu).lower(),
        "enable_internet": str(internet).lower(),
        "dataset_sources": datasets or [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (staging_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {"kernel_ref": f"{username}/{slug}", "code_file": code_file, "bundle": bundle_info}
