"""Data models for kaggle-pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Map friendly names -> (kind, kaggle --accelerator value, enable_gpu, enable_tpu)
ACCEL_ALIASES: dict[str, tuple[str, Optional[str], bool, bool]] = {
    "T4X2": ("gpu", "NvidiaTeslaT4", True, False),
    "T4": ("gpu", "NvidiaTeslaT4", True, False),
    "GPU": ("gpu", "NvidiaTeslaT4", True, False),
    "NVIDIATESLAT4": ("gpu", "NvidiaTeslaT4", True, False),
    "TPUV5E8": ("tpu", "TpuV5E8", False, True),
    "V5E8": ("tpu", "TpuV5E8", False, True),
    "TPU": ("tpu", "TpuV5E8", False, True),
    "CPU": ("cpu", None, False, False),
}


@dataclass(frozen=True)
class AccelSpec:
    kind: str  # "gpu" | "tpu" | "cpu"
    cli_value: Optional[str] = None
    enable_gpu: bool = False
    enable_tpu: bool = False

    @property
    def canonical(self) -> str:
        if self.kind == "gpu":
            return "T4x2"
        if self.kind == "tpu":
            return "TPUv5e8"
        return "CPU"

    @classmethod
    def parse(cls, raw: str) -> "AccelSpec":
        key = raw.strip().upper().replace("-", "").replace("_", "")
        if key in ACCEL_ALIASES:
            kind, cli_val, gpu, tpu = ACCEL_ALIASES[key]
            return cls(kind=kind, cli_value=cli_val, enable_gpu=gpu, enable_tpu=tpu)
        raise ValueError(f"Unknown accelerator '{raw}'. Supported: t4x2 (gpu), tpuv5e8 (tpu), cpu")


@dataclass
class AccountConfig:
    name: str
    priority: int = 10
    enabled: bool = True


@dataclass
class PoolDefaults:
    internet: bool = True
    private: bool = True
    poll_interval: float = 15.0
    timeout_s: int = 0
    ssl_retries: int = 3
    max_bundle_mb: float = 15.0


@dataclass
class PoolConfig:
    defaults: PoolDefaults = field(default_factory=PoolDefaults)
    accounts: list[AccountConfig] = field(default_factory=list)


@dataclass
class ManagedJob:
    job_id: str
    account: str
    username: str
    kernel_ref: str
    accelerator: str
    source: str
    status: str = "SUBMITTED"
    created_at: str = ""
    output_dir: Optional[str] = None
