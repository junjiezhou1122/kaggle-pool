"""Configuration, per-account KAGGLE_CONFIG_DIR isolation, and persistent job registry."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Optional

import yaml

from kaggle_pool.models import AccountConfig, ManagedJob, PoolConfig, PoolDefaults


def pool_home() -> Path:
    override = os.environ.get("KAGGLE_POOL_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "kaggle-pool"


def config_path() -> Path:
    return pool_home() / "config.yaml"


def jobs_path() -> Path:
    return pool_home() / "jobs.json"


def accounts_dir() -> Path:
    return pool_home() / "accounts"


def account_config_dir(account: str) -> Path:
    return accounts_dir() / account


def account_has_creds(account: str) -> bool:
    d = account_config_dir(account)
    return (d / "credentials.json").exists() or (d / "kaggle.json").exists()


def read_account_username(account: str) -> Optional[str]:
    d = account_config_dir(account)
    for fname in ("credentials.json", "kaggle.json"):
        p = d / fname
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("username"):
                    return str(data["username"])
            except Exception:
                pass
    return None


def discover_disk_accounts() -> list[AccountConfig]:
    adir = accounts_dir()
    if not adir.exists():
        return []
    found: list[AccountConfig] = []
    for idx, child in enumerate(sorted(adir.iterdir()), start=1):
        if child.is_dir() and (
            (child / "credentials.json").exists() or (child / "kaggle.json").exists()
        ):
            found.append(AccountConfig(name=child.name, priority=idx, enabled=True))
    return found


def load_config() -> PoolConfig:
    cpath = config_path()
    if not cpath.exists():
        return PoolConfig(defaults=PoolDefaults(), accounts=discover_disk_accounts())

    raw = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
    d_raw = raw.get("defaults") or {}
    defaults = PoolDefaults(
        internet=bool(d_raw.get("internet", True)),
        private=bool(d_raw.get("private", True)),
        poll_interval=float(d_raw.get("poll_interval", 15.0)),
        timeout_s=int(d_raw.get("timeout_s", 0)),
        ssl_retries=int(d_raw.get("ssl_retries", 3)),
        max_bundle_mb=float(d_raw.get("max_bundle_mb", 15.0)),
    )

    accounts: list[AccountConfig] = []
    for idx, a in enumerate(raw.get("accounts") or [], start=1):
        if isinstance(a, str):
            accounts.append(AccountConfig(name=a, priority=idx, enabled=True))
        elif isinstance(a, dict) and a.get("name"):
            accounts.append(
                AccountConfig(
                    name=str(a["name"]),
                    priority=int(a.get("priority", idx)),
                    enabled=bool(a.get("enabled", True)),
                )
            )
    if not accounts:
        accounts = discover_disk_accounts()
    accounts.sort(key=lambda a: (a.priority, a.name))
    return PoolConfig(defaults=defaults, accounts=accounts)


def save_default_config(force: bool = False) -> Path:
    cpath = config_path()
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cpath.exists() and not force:
        return cpath
    accts = discover_disk_accounts()
    data = {
        "defaults": {
            "internet": True,
            "private": True,
            "poll_interval": 15,
            "timeout_s": 0,
            "ssl_retries": 3,
            "max_bundle_mb": 15,
        },
        "accounts": [
            {"name": a.name, "priority": a.priority, "enabled": a.enabled} for a in accts
        ]
        or [{"name": "main", "priority": 1, "enabled": True}],
    }
    cpath.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cpath


def ensure_account_in_config(name: str) -> bool:
    cpath = config_path()
    if not cpath.exists():
        save_default_config()
    raw = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
    accts = raw.get("accounts") or []
    existing = {
        (a if isinstance(a, str) else a.get("name"))
        for a in accts
        if isinstance(a, (str, dict))
    }
    if name in existing:
        return False
    accts.append({"name": name, "priority": len(accts) + 1, "enabled": True})
    raw["accounts"] = accts
    cpath.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return True


def load_jobs() -> dict[str, ManagedJob]:
    jpath = jobs_path()
    if not jpath.exists():
        return {}
    try:
        raw = json.loads(jpath.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    out: dict[str, ManagedJob] = {}
    for jid, item in raw.items():
        if isinstance(item, dict):
            out[jid] = ManagedJob(
                job_id=item.get("job_id", jid),
                account=item.get("account", "main"),
                username=item.get("username", ""),
                kernel_ref=item.get("kernel_ref", ""),
                accelerator=item.get("accelerator", "CPU"),
                source=item.get("source", ""),
                status=item.get("status", "UNKNOWN"),
                created_at=item.get("created_at", ""),
                output_dir=item.get("output_dir"),
            )
    return out


def save_jobs(jobs: dict[str, ManagedJob]) -> None:
    jpath = jobs_path()
    jpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = jpath.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({k: asdict(v) for k, v in jobs.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.chmod(tmp, 0o600)
    tmp.replace(jpath)


def upsert_job(job: ManagedJob) -> None:
    jobs = load_jobs()
    jobs[job.job_id] = job
    save_jobs(jobs)
