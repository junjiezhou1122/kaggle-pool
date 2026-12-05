"""Unit tests for kaggle-pool."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from kaggle_pool.config import (
    account_config_dir,
    ensure_account_in_config,
    load_config,
    load_jobs,
    read_account_username,
    save_default_config,
    upsert_job,
)
from kaggle_pool.models import AccelSpec, ManagedJob
from kaggle_pool.packager import (
    build_dir_bundle_runner,
    prepare_kernel_dir,
    sanitize_slug,
)


def test_accel_spec_parsing():
    gpu = AccelSpec.parse("t4x2")
    assert gpu.kind == "gpu"
    assert gpu.cli_value == "NvidiaTeslaT4"
    assert gpu.enable_gpu is True
    assert gpu.enable_tpu is False

    tpu = AccelSpec.parse("tpuv5e8")
    assert tpu.kind == "tpu"
    assert tpu.cli_value == "TpuV5E8"
    assert tpu.enable_tpu is True

    cpu = AccelSpec.parse("cpu")
    assert cpu.kind == "cpu"
    assert cpu.cli_value is None

    with pytest.raises(ValueError):
        AccelSpec.parse("rtx9999")


def test_dir_bundle_and_prepare(tmp_path: Path):
    proj = tmp_path / "myproj"
    (proj / "pkg").mkdir(parents=True)
    (proj / "pkg" / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (proj / "main.py").write_text("from pkg.helper import VALUE\nprint('VAL=', VALUE)\n", encoding="utf-8")
    (proj / ".git").mkdir()
    (proj / ".git" / "ignored.txt").write_text("nope", encoding="utf-8")

    runner, nfiles, nbytes = build_dir_bundle_runner(proj, "main.py")
    assert nfiles == 2
    assert nbytes > 0
    assert "BUNDLE_B64" in runner

    staging = tmp_path / "stage"
    prep = prepare_kernel_dir(
        staging_dir=staging,
        username="alice",
        slug=sanitize_slug("My Test Job!"),
        title="My Test Job",
        accel=AccelSpec.parse("t4x2"),
        source_path=proj,
        entrypoint="main.py",
        datasets=["alice/my-data"],
    )
    assert prep["kernel_ref"] == "alice/my-test-job"
    meta = json.loads((staging / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "alice/my-test-job"
    assert meta["enable_gpu"] == "true"
    assert meta["dataset_sources"] == ["alice/my-data"]
    assert (staging / "runner.py").exists()


def test_config_and_jobs_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_POOL_HOME", str(tmp_path))
    save_default_config()

    cdir = account_config_dir("acct1")
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "credentials.json").write_text('{"username": "u_test"}', encoding="utf-8")

    assert read_account_username("acct1") == "u_test"
    assert ensure_account_in_config("acct1") is True
    assert ensure_account_in_config("acct1") is False
    assert "acct1" in [a.name for a in load_config().accounts]

    job = ManagedJob(
        job_id="j1",
        account="acct1",
        username="u_test",
        kernel_ref="u_test/kpool-j1",
        accelerator="T4x2",
        source="train.py",
        status="RUNNING",
    )
    upsert_job(job)
    assert load_jobs()["j1"].kernel_ref == "u_test/kpool-j1"
