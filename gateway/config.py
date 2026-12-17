"""Two kinds of settings:

* Settings: process-level, from GATEWAY_* env vars (URLs, limits, timeouts).
* GatewayConfig: providers, public models and routing rules, from a YAML file
  (providers.yaml), so a provider is added without touching code.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GATEWAY_", extra="ignore")

    config_path: Path = Path("providers.yaml")
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql://gateway:gateway@localhost:5432/gateway"
    # Dev only: this key is created at startup if it does not exist yet.
    bootstrap_api_key: str | None = None

    cache_ttl_seconds: int = 3600
    default_rpm: int = 600
    default_daily_tokens: int = 2_000_000

    breaker_failure_threshold: int = 5
    breaker_open_seconds: float = 30.0
    # For streams: how long to wait for the first chunk before trying the next provider.
    first_token_timeout: float = 10.0

    rag_top_k: int = 4
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_upload_bytes: int = 10 * 1024 * 1024


class ProviderConfig(BaseModel):
    base_url: str
    # Name of the env var with the key; None for providers without auth (the mock).
    api_key_env: str | None = None
    timeout: float = 30.0
    connect_timeout: float = 2.0

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    @property
    def enabled(self) -> bool:
        return self.api_key_env is None or bool(self.api_key)


class Target(BaseModel):
    provider: str
    model: str


class Price(BaseModel):
    """USD per 1M tokens."""

    input: float = 0.0
    output: float = 0.0


class AutoRouting(BaseModel):
    """model="auto": short and simple prompts go to `cheap`, the rest to `strong`."""

    cheap: str
    strong: str
    short_prompt_tokens: int = 400
    complex_keywords: list[str] = Field(default_factory=list)


class EmbeddingConfig(BaseModel):
    provider: str
    model: str
    dim: int = 384


class GatewayConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    # Public model name -> ordered fallback chain.
    models: dict[str, list[Target]]
    auto: AutoRouting
    embeddings: EmbeddingConfig
    prices: dict[str, Price] = Field(default_factory=dict)

    @model_validator(mode="after")
    def references_exist(self) -> Self:
        for name, chain in self.models.items():
            if not chain:
                raise ValueError(f"model {name!r} has an empty chain")
            for target in chain:
                if target.provider not in self.providers:
                    raise ValueError(f"model {name!r} uses unknown provider {target.provider!r}")
        for tier in (self.auto.cheap, self.auto.strong):
            if tier not in self.models:
                raise ValueError(f"auto routing points to unknown model {tier!r}")
        if self.embeddings.provider not in self.providers:
            raise ValueError("embeddings use an unknown provider")
        return self

    def price(self, model: str) -> Price:
        return self.prices.get(model, Price())


def load_config(path: Path) -> GatewayConfig:
    with path.open(encoding="utf-8") as f:
        return GatewayConfig.model_validate(yaml.safe_load(f))


@lru_cache
def get_settings() -> Settings:
    return Settings()
