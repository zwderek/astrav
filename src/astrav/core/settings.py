"""Profile-aware runtime settings loaded via ``importlib.resources`` and env vars.

Resolves the active profile from explicit ``init_kwargs`` or ``ASTRAV_PROFILE``
without mutable class attributes or CWD-dependent YAML paths.
"""

from __future__ import annotations

import os
from decimal import Decimal
from importlib import resources
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

ProfileName = Literal["local_wsl2", "cloud_postgres", "hpc_slurm"]
VALID_PROFILES: frozenset[str] = frozenset({"local_wsl2", "cloud_postgres", "hpc_slurm"})


def _load_profile_yaml(profile: str) -> dict[str, Any]:
    """Load packaged YAML defaults from ``astrav/configs/<profile>.yaml``."""
    if profile not in VALID_PROFILES:
        msg = f"Unknown ASTRA-V profile {profile!r}; expected one of {sorted(VALID_PROFILES)}."
        raise ValueError(msg)
    config_file = resources.files("astrav").joinpath("configs", f"{profile}.yaml")
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        msg = f"Expected mapping in packaged config {profile}.yaml."
        raise TypeError(msg)
    return dict(raw)


class _PackagedYamlSettingsSource(PydanticBaseSettingsSource):
    """Pydantic settings source backed by packaged profile YAML files."""

    def __init__(self, settings_cls: type[BaseSettings], profile: str) -> None:
        super().__init__(settings_cls)
        self._data = _load_profile_yaml(profile)

    def get_field_value(
        self,
        field: FieldInfo,
        field_name: str,
    ) -> tuple[Any, str, bool]:
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


class StorageSettings(BaseModel):
    """Storage and state backend configuration."""

    model_config = ConfigDict(allow_inf_nan=False)

    artifact_uri: str = "file://./runs"
    state_backend: Literal["sqlite", "postgres", "slurm"] = "sqlite"
    sqlite_path: str = "./runs/astrav.db"
    database_url: str | None = None
    cache_dir: str = "./data/cache"
    cache_max_gb: float = Field(default=25.0, gt=0.0)


class ComputeSettings(BaseModel):
    """Memory ceilings, thread bounds, and Plane B sandbox backend."""

    model_config = ConfigDict(allow_inf_nan=False)

    polars_max_threads: int = Field(default=4, ge=1, le=64)
    duckdb_memory_limit: str = "2GB"
    duckdb_sweep_memory_limit: str = "4GB"
    sandbox_backend: Literal["local_venv", "docker_airgap", "apptainer_hpc"] = "docker_airgap"
    sandbox_image: str = "astrav-sandbox:local"
    max_workers: int = Field(default=1, ge=1, le=256)


class AgentSettings(BaseModel):
    """LLM model IDs, prompt cache TTL, loop bounds, and USD circuit breakers."""

    model_config = ConfigDict(allow_inf_nan=False)

    tier2a_model: str = "google:gemini-2.5-flash"
    tier2b_model: str = "google:gemini-2.5-flash"
    tier3_model: str = "anthropic:claude-sonnet-4-6"
    anthropic_cache_ttl: Literal["5m"] = "5m"
    max_referee_loops: int = Field(default=1, ge=0, le=1)
    daily_budget_usd: Decimal = Field(default=Decimal("10.00"), ge=Decimal("0"))
    per_candidate_cost_limit_usd: Decimal = Field(default=Decimal("0.30"), ge=Decimal("0"))
    request_limit: int = Field(default=3, ge=1, le=10)
    tool_calls_limit: int = Field(default=4, ge=0, le=16)
    output_tokens_limit: int = Field(default=4096, ge=256, le=32768)


class SurveySettings(BaseModel):
    """Archive harvesting concurrency and truncation guards."""

    model_config = ConfigDict(allow_inf_nan=False)

    gaia_max_concurrent_jobs: int = Field(default=3, ge=1, le=5)
    default_maxrec: int = Field(default=2000, ge=1, le=100_000)
    timeout_s: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)


class TelemetrySettings(BaseModel):
    """Zero-RAM local JSONL tracing and optional OTLP export."""

    model_config = ConfigDict(allow_inf_nan=False)

    jsonl_enabled: bool = True
    otlp_endpoint: str | None = None


class McpSettings(BaseModel):
    """Hardened optional FastMCP facade settings."""

    model_config = ConfigDict(allow_inf_nan=False)

    default_transport: Literal["stdio", "http"] = "stdio"
    bind_host: str = "127.0.0.1"
    bind_port: int = Field(default=8765, ge=1, le=65535)
    offline_only: bool = False


class AstraSettings(BaseSettings):
    """Root configuration model for Project ASTRA-V."""

    model_config = SettingsConfigDict(
        env_prefix="ASTRAV_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    profile: ProfileName = "local_wsl2"
    storage: StorageSettings = Field(default_factory=StorageSettings)
    compute: ComputeSettings = Field(default_factory=ComputeSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    surveys: SurveySettings = Field(default_factory=SurveySettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    mcp: McpSettings = Field(default_factory=McpSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        init_profile: Any = None
        if isinstance(init_settings, InitSettingsSource):
            init_profile = init_settings.init_kwargs.get("profile")
        profile = str(init_profile or os.getenv("ASTRAV_PROFILE") or "local_wsl2")
        yaml_source = _PackagedYamlSettingsSource(settings_cls, profile=profile)
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_source,
            file_secret_settings,
        )
