from pathlib import Path

from face_recognition.__main__ import main

CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "entry.example.yaml")


def test_mock_mode_starts(capsys):
    assert main(["--config", CONFIG, "--backend-mode", "mock"]) == 0
    assert "mock mode ready" in capsys.readouterr().out


def test_real_mode_refused(capsys):
    assert main(["--config", CONFIG, "--backend-mode", "real"]) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_missing_config_fails(capsys):
    assert main(["--config", "nope.yaml", "--backend-mode", "mock"]) == 1
    assert "CONFIG ERROR" in capsys.readouterr().err
