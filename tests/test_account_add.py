"""Tests for kaggle-pool isolated account add (0600 persistence)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import pytest

from kaggle_pool.config import account_has_creds, load_config, read_account_username
from kaggle_pool.kaggle_driver import save_account_credentials


def test_save_account_credentials_0600(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_POOL_HOME", str(tmp_path))

    dest = save_account_credentials("acc2", username="demo_user", key="deadbeef12345678")
    assert dest.exists()
    assert stat.S_IMODE(os.stat(dest).st_mode) == 0o600
    assert account_has_creds("acc2") is True
    assert read_account_username("acc2") == "demo_user"

    doc = json.loads(dest.read_text(encoding="utf-8"))
    assert doc["username"] == "demo_user"
    assert doc["key"] == "deadbeef12345678"

    cfg = load_config()
    assert any(a.name == "acc2" for a in cfg.accounts)


def test_save_account_credentials_rejects_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_POOL_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="Invalid account name"):
        save_account_credentials("../bad", username="u", key="k")
    with pytest.raises(ValueError, match="requires 'username'"):
        save_account_credentials("acc3", key="onlykey")
