from pathlib import Path

import pytest

from face_recognition.utils import ConfigError, load_config

ENTRY = Path(__file__).resolve().parents[2] / "configs" / "entry.example.yaml"


def test_example_config_loads_and_merges():
    cfg = load_config(ENTRY)
    assert cfg["backend_mode"] == "mock"
    for key in ("model", "cameras", "preprocessing", "policy"):
        assert key in cfg


def test_secret_value_rejected(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("backend_mode: mock\ndevice_token: abc123\n")
    with pytest.raises(ConfigError):
        load_config(f)


def test_invalid_mode_rejected(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("backend_mode: auto\n")
    with pytest.raises(ConfigError):
        load_config(f)


def test_include_path_escape_rejected(tmp_path):
    sub = tmp_path / "cfg"
    sub.mkdir()
    (tmp_path / "evil.yaml").write_text("x: 1\n")
    f = sub / "c.yaml"
    f.write_text("backend_mode: mock\ninclude:\n  - ../evil.yaml\n")
    with pytest.raises(ConfigError):
        load_config(f)


def test_conflicting_keys_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("k: 1\n")
    (tmp_path / "b.yaml").write_text("k: 2\n")
    f = tmp_path / "c.yaml"
    f.write_text("backend_mode: mock\ninclude:\n  - a.yaml\n  - b.yaml\n")
    with pytest.raises(ConfigError):
        load_config(f)
