"""Core multi-account Kaggle batch compute orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Optional

from kaggle_pool.config import (
    account_has_creds,
    load_config,
    load_jobs,
    read_account_username,
    upsert_job,
)
from kaggle_pool.kaggle_driver import (
    check_account_health,
    find_kaggle_bin,
    get_kernel_logs,
    get_kernel_status,
    pull_kernel_output,
    push_kernel,
)
from kaggle_pool.models import AccelSpec, ManagedJob
from kaggle_pool.packager import prepare_kernel_dir, sanitize_slug

TERMINAL_STATUSES = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}


def submit_job(
    accel: AccelSpec,
    source_path: Optional[Path] = None,
    shell_cmd: Optional[str] = None,
    entrypoint: Optional[str] = None,
    extra_args: list[str] | None = None,
    job_name: Optional[str] = None,
    pinned_account: Optional[str] = None,
    datasets: list[str] | None = None,
    timeout_s: Optional[int] = None,
    internet: Optional[bool] = None,
    private: Optional[bool] = None,
    wait: bool = False,
    poll_interval: Optional[float] = None,
    output_dir: Optional[Path] = None,
    quiet: bool = False,
) -> dict[str, Any]:
    cfg = load_config()
    eff_internet = cfg.defaults.internet if internet is None else internet
    eff_private = cfg.defaults.private if private is None else private
    eff_timeout = cfg.defaults.timeout_s if timeout_s is None else timeout_s
    eff_poll = cfg.defaults.poll_interval if poll_interval is None else poll_interval

    enabled = [a.name for a in cfg.accounts if a.enabled]
    candidates = [pinned_account] if pinned_account else enabled
    if not candidates:
        return {"ok": False, "error": "No accounts configured. Run `kpool account import main`."}

    base_name = job_name or (source_path.stem if source_path else "kpool-sh")
    ts = time.strftime("%m%d-%H%M%S")
    slug = sanitize_slug(f"kpool-{base_name}-{ts}")
    job_id = job_name or slug
    title = f"kpool {base_name} {ts}"

    attempts: list[dict[str, Any]] = []
    chosen_job: Optional[ManagedJob] = None
    bundle_meta: dict[str, Any] = {}

    for acct in candidates:
        if not account_has_creds(acct):
            attempts.append({"account": acct, "ok": False, "error": "no credentials"})
            continue
        username = read_account_username(acct)
        if not username:
            attempts.append({"account": acct, "ok": False, "error": "missing username in credentials"})
            continue

        staging = Path(tempfile.mkdtemp(prefix="kpool-stage-"))
        try:
            prep = prepare_kernel_dir(
                staging_dir=staging,
                username=username,
                slug=slug,
                title=title,
                accel=accel,
                source_path=source_path,
                shell_cmd=shell_cmd,
                entrypoint=entrypoint,
                extra_args=extra_args,
                datasets=datasets,
                internet=eff_internet,
                private=eff_private,
                max_bundle_mb=cfg.defaults.max_bundle_mb,
            )
            bundle_meta = prep["bundle"]
            if not quiet:
                print(
                    f"[kaggle-pool] [{acct} ({username})] Pushing {prep['kernel_ref']} on {accel.canonical} ({bundle_meta.get('mode')})...",
                    file=sys.stderr,
                    flush=True,
                )
            res = push_kernel(
                account=acct,
                staging_dir=staging,
                accel=accel,
                timeout_s=eff_timeout,
                ssl_retries=cfg.defaults.ssl_retries,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        attempts.append({"account": acct, "ok": bool(res.get("ok")), "error": res.get("error")})
        if res.get("ok"):
            chosen_job = ManagedJob(
                job_id=job_id,
                account=acct,
                username=username,
                kernel_ref=f"{username}/{slug}",
                accelerator=accel.canonical,
                source=str(source_path) if source_path else f"sh:{shell_cmd}",
                status="QUEUED",
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                output_dir=str(output_dir) if output_dir else None,
            )
            upsert_job(chosen_job)
            break

        if not quiet:
            print(
                f"[kaggle-pool] [{acct}] Push failed: {res.get('error')}",
                file=sys.stderr,
                flush=True,
            )
        if not res.get("quota_or_limit"):
            # Still continue to next account if multiple are configured
            continue

    if not chosen_job:
        return {"ok": False, "error": "All accounts failed to submit job.", "attempts": attempts}

    final_status = "QUEUED"
    logs_text = ""
    pulled = False

    if wait:
        if not quiet:
            print(
                f"[kaggle-pool] Waiting for {chosen_job.kernel_ref} (polling every {eff_poll:.0f}s)...",
                file=sys.stderr,
                flush=True,
            )
        last_seen = ""
        while True:
            st = get_kernel_status(
                chosen_job.account, chosen_job.kernel_ref, ssl_retries=cfg.defaults.ssl_retries
            )
            cur = st.get("status", "UNKNOWN")
            if cur != last_seen:
                last_seen = cur
                chosen_job.status = cur
                upsert_job(chosen_job)
                if not quiet:
                    print(f"[kaggle-pool] [{time.strftime('%H:%M:%S')}] Status: {cur}", file=sys.stderr, flush=True)
            if cur in TERMINAL_STATUSES:
                final_status = cur
                break
            time.sleep(eff_poll)

        ok_log, logs_text = get_kernel_logs(
            chosen_job.account, chosen_job.kernel_ref, ssl_retries=cfg.defaults.ssl_retries
        )
        if output_dir and final_status == "COMPLETE":
            pulled, _ = pull_kernel_output(
                chosen_job.account,
                chosen_job.kernel_ref,
                output_dir,
                ssl_retries=cfg.defaults.ssl_retries,
            )

    return {
        "ok": True if (not wait or final_status == "COMPLETE") else False,
        "job_id": chosen_job.job_id,
        "account": chosen_job.account,
        "kernel_ref": chosen_job.kernel_ref,
        "accelerator": chosen_job.accelerator,
        "bundle": bundle_meta,
        "status": final_status,
        "pulled": pulled,
        "output_dir": str(output_dir) if output_dir else None,
        "logs": logs_text,
        "attempts": attempts,
    }


def resolve_job(job_id_or_ref: str) -> ManagedJob:
    jobs = load_jobs()
    if job_id_or_ref in jobs:
        return jobs[job_id_or_ref]
    for j in jobs.values():
        if j.kernel_ref == job_id_or_ref:
            return j
    raise KeyError(f"Job '{job_id_or_ref}' not found in local registry. Run `kpool ps` to list jobs.")


def list_jobs_with_refresh(refresh: bool = False) -> list[ManagedJob]:
    jobs = list(load_jobs().values())
    if not refresh or not jobs:
        return jobs
    cfg = load_config()
    to_check = [j for j in jobs if j.status not in TERMINAL_STATUSES]
    if not to_check:
        return jobs
    with ThreadPoolExecutor(max_workers=min(6, len(to_check))) as ex:
        futs = {
            ex.submit(get_kernel_status, j.account, j.kernel_ref, cfg.defaults.ssl_retries): j
            for j in to_check
        }
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                st = fut.result()
                if st.get("ok"):
                    j.status = st["status"]
                    upsert_job(j)
            except Exception:
                pass
    return list(load_jobs().values())


def run_doctor() -> dict[str, Any]:
    cfg = load_config()
    kbin = find_kaggle_bin()
    import subprocess as _sp

    try:
        r = _sp.run([kbin, "--version"], capture_output=True, text=True, timeout=10)
        ver = (r.stdout or r.stderr).strip() if r.returncode == 0 else "error"
    except Exception as exc:
        ver = f"error: {exc}"

    names = [a.name for a in cfg.accounts if a.enabled]
    checks: list[dict[str, Any]] = []
    if names:
        with ThreadPoolExecutor(max_workers=min(8, len(names))) as ex:
            futs = {ex.submit(check_account_health, n, cfg.defaults.ssl_retries): n for n in names}
            by_name = {futs[f]: f.result() for f in as_completed(futs)}
        checks = [by_name[n] for n in names]

    return {"kaggle_cli": ver, "accounts": checks}
