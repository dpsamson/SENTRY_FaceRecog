"""Entry point: python -m face_recognition --config <file> --backend-mode mock"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .inference import run_synthetic_demo
from .utils import ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face_recognition",
        description="SENTRY face module. Emits candidate evidence only; "
        "never grants access. Mock mode needs no weights, camera, or network.",
    )
    p.add_argument("--config", default="configs/entry.example.yaml", help="Entry config file")
    p.add_argument(
        "--backend-mode",
        choices=["mock", "real"],
        default="mock",
        help="Select explicitly; real mode is refused until approved contracts exist",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.backend_mode == "real":
        print(
            "REFUSED: real backend mode is blocked until approved task/template/observation "
            "contracts, device authentication and privacy approval are in place.",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1

    if config["backend_mode"] != args.backend_mode:
        print("CONFIG ERROR: --backend-mode does not match config backend_mode", file=sys.stderr)
        return 1

    summary = run_synthetic_demo(config)
    print(f"face_recognition {__version__}: mock mode ready (device {config.get('device_id')}).")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
