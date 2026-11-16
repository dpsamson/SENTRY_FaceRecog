"""Configuration loading and validation helpers."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

_SECRET_KEYS = re.compile(r"(password|token|secret|api_key|database_url)", re.I)
_VALID_MODES = ("mock", "real")


class ConfigError(ValueError):
    """Raised for invalid or unsafe configuration."""


def _reject_secrets(data, path="") -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            here = f"{path}.{key}" if path else str(key)
            if _SECRET_KEYS.search(str(key)) and value not in (None, ""):
                raise ConfigError(f"Secret-like value in tracked config: {here}")
            _reject_secrets(value, here)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            _reject_secrets(item, f"{path}[{i}]")


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> dict:
    """Load an entry config and merge its `include` files. Rejects secrets."""
    path = Path(path)
    config = _read_yaml(path)
    for name in config.pop("include", []):
        include = (path.parent / name).resolve()
        if path.parent.resolve() not in include.parents:
            raise ConfigError(f"Include escapes config directory: {name}")
        for key, value in _read_yaml(include).items():
            if key in config:
                raise ConfigError(f"Conflicting config key '{key}' from {name}")
            config[key] = value
    mode = config.get("backend_mode")
    if mode not in _VALID_MODES:
        raise ConfigError(f"backend_mode must be one of {_VALID_MODES}, got {mode!r}")
    _reject_secrets(config)
    return config
