"""Low-level wrapper around Kaggle CLI 2.x with per-account KAGGLE_CONFIG_DIR isolation."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Optional

from kaggle_pool.config import (
    account_config_dir,
    account_has_creds,
    read_account_username,
)
from kaggle_pool.models import AccelSpec

TRANSIENT_NET_MARKERS = (
    "UNEXPECTED_EOF_WHILE_READING",
    "SSLEOFError",
    "SSLError",
    "ConnectionResetError",
    "RemoteDisconnected",
    "ProxyError",
    "Connection aborted",
    "ReadTimeout",
)

QUOTA_OR_CONCURRENCY_MARKERS = (
    "quota",
    "maximum",
    "concurrent",
    "limit",
    "429",
    "verify your phone",
    "phone verification",
    "too many",
)


def find_kaggle_bin() -> str:
    found = shutil.which("kaggle")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "kaggle"
    if candidate.exists():
        return str(candidate)
    return "kaggle"


def is_transient_net_error(text: str) -> bool:
    return any(m in text for m in TRANSIENT_NET_MARKERS)


def is_quota_or_limit_error(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in QUOTA_OR_CONCURRENCY_MARKERS)


def build_account_env(account: str) -> dict[str, str]:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    if local_bin not in parts:
        env["PATH"] = local_bin + os.pathsep + env.get("PATH", "")
    cdir = account_config_dir(account)
    cdir.mkdir(parents=True, exist_ok=True)
    env["KAGGLE_CONFIG_DIR"] = str(cdir)
    return env


def run_kaggle(
    account: str,
    args: list[str],
    ssl_retries: int = 3,
    timeout: float = 60.0,
) -> tuple[int, str, str]:
    env = build_account_env(account)
    kbin = find_kaggle_bin()
    last_rc, last_out, last_err = 1, "", ""
    for attempt in range(ssl_retries + 1):
        try:
            r = subprocess.run(
                [kbin] + args,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            last_rc, last_out, last_err = r.returncode, r.stdout or "", r.stderr or ""
            if last_rc == 0:
                return last_rc, last_out, last_err
            if is_transient_net_error(last_out + "\n" + last_err) and attempt < ssl_retries:
                time.sleep(3)
                continue
            return last_rc, last_out, last_err
        except subprocess.TimeoutExpired:
            last_rc, last_out, last_err = -1, "", f"kaggle command timed out after {timeout:.0f}s"
            if attempt < ssl_retries:
                time.sleep(3)
                continue
            return last_rc, last_out, last_err
    return last_rc, last_out, last_err


def check_account_health(account: str, ssl_retries: int = 2) -> dict[str, Any]:
    if not account_has_creds(account):
        return {"name": account, "ok": False, "username": None, "error": "no credentials.json / kaggle.json"}
    username = read_account_username(account)
    rc, out, err = run_kaggle(account, ["kernels", "list", "--mine", "--page-size", "1"], ssl_retries=ssl_retries)
    if rc == 0:
        return {"name": account, "ok": True, "username": username, "error": None}
    msg = (err or out).strip().splitlines()
    return {"name": account, "ok": False, "username": username, "error": (msg[-1] if msg else f"rc={rc}")[:160]}


def push_kernel(
    account: str,
    staging_dir: Path,
    accel: AccelSpec,
    timeout_s: int = 0,
    ssl_retries: int = 3,
) -> dict[str, Any]:
    cmd = ["kernels", "push", "-p", str(staging_dir)]
    if accel.cli_value:
        cmd.extend(["--accelerator", accel.cli_value])
    if timeout_s > 0:
        cmd.extend(["-t", str(timeout_s)])
    rc, out, err = run_kaggle(account, cmd, ssl_retries=ssl_retries, timeout=120.0)
    combined = (out + "\n" + err).strip()
    if rc == 0:
        return {"ok": True, "output": combined}
    return {
        "ok": False,
        "error": combined[-300:] or f"rc={rc}",
        "quota_or_limit": is_quota_or_limit_error(combined),
    }


def get_kernel_status(account: str, kernel_ref: str, ssl_retries: int = 2) -> dict[str, Any]:
    rc, out, err = run_kaggle(account, ["kernels", "status", kernel_ref], ssl_retries=ssl_retries)
    combined = (out + "\n" + err).strip()
    if rc != 0:
        return {"ok": False, "status": "ERROR", "raw": combined[-240:]}
    # Example: `user/slug has status "KernelWorkerStatus.COMPLETE"` or `"running"`
    m = re.search(r'has status "([^"]+)"', combined)
    raw_st = m.group(1) if m else combined
    norm = raw_st.split(".")[-1].upper()
    return {"ok": True, "status": norm, "raw": combined}


def get_kernel_logs(account: str, kernel_ref: str, ssl_retries: int = 2) -> tuple[bool, str]:
    rc, out, err = run_kaggle(account, ["kernels", "logs", kernel_ref], ssl_retries=ssl_retries, timeout=60.0)
    if rc == 0:
        return True, out
    return False, (err or out).strip()


def pull_kernel_output(
    account: str,
    kernel_ref: str,
    dest_dir: Path,
    ssl_retries: int = 2,
) -> tuple[bool, str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    rc, out, err = run_kaggle(
        account,
        ["kernels", "output", kernel_ref, "-p", str(dest_dir)],
        ssl_retries=ssl_retries,
        timeout=300.0,
    )
    if rc == 0:
        return True, out.strip()
    return False, (err or out).strip()


def import_default_credentials(account: str) -> Path:
    """Import ~/.kaggle/credentials.json or ~/.kaggle/kaggle.json into isolated account dir."""
    src: Optional[Path] = None
    for base in (Path.home() / ".kaggle", Path.home() / ".config" / "kaggle"):
        for fname in ("credentials.json", "kaggle.json"):
            cand = base / fname
            if cand.exists():
                src = cand
                break
        if src:
            break
    if not src:
        raise FileNotFoundError(
            "No default Kaggle credentials found in ~/.kaggle/credentials.json or ~/.kaggle/kaggle.json."
        )
    dest_dir = account_config_dir(account)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    dest.write_bytes(src.read_bytes())
    os.chmod(dest, 0o600)
    return dest


def save_account_credentials(
    account: str,
    *,
    username: Optional[str] = None,
    key: Optional[str] = None,
    token: Optional[str] = None,
    kaggle_json: Optional[dict] = None,
) -> Path:
    """Persist Kaggle credentials (0600) into an isolated account directory."""
    import json as _json
    import re as _re

    if not _re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$", account or ""):
        raise ValueError("Invalid account name (use letters, digits, -, _)")

    doc: dict = {}
    if isinstance(kaggle_json, dict) and kaggle_json:
        doc = dict(kaggle_json)
    else:
        if username:
            doc["username"] = username.strip()
        if key:
            doc["key"] = key.strip()
        if token:
            doc["key"] = token.strip() if "username" in doc and not key else doc.get("key")
            if not doc.get("key"):
                doc["token"] = token.strip()

    if not doc.get("key") and not doc.get("token"):
        raise ValueError("Kaggle credentials require 'key' (with 'username') or 'token'")
    if doc.get("key") and not doc.get("username"):
        raise ValueError("Kaggle API key requires 'username'")

    dest_dir = account_config_dir(account)
    dest_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    fname = "kaggle.json" if doc.get("username") and doc.get("key") else "credentials.json"
    dest = dest_dir / fname
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(_json.dumps(doc), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(dest)
    return dest
