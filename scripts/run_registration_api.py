"""Launch the LAN Registration HTTP API for the Flutter Desktop App.

Reads `REGISTRATION_API_KEY`, `BACKEND_BASE_URL`, `BACKEND_DEVICE_KEY`, and `PRODUCER_ID`
from `.env` (or environment). Fails closed if any required key is missing.

Usage:
    .\.venv\Scripts\python.exe scripts\run_registration_api.py
    .\.venv\Scripts\python.exe scripts\run_registration_api.py --host 0.0.0.0 --port 8767
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from face_recognition.backend_v1 import SentryBackendV1Client
from face_recognition.registration_api import (
    DEFAULT_CONFIG,
    RegistrationApiRuntime,
    create_registration_api_server,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SENTRY LAN Registration API for Flutter Desktop App.")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0 for LAN/Wi-Fi)")
    p.add_argument("--port", type=int, default=None, help="Bind port (default: REGISTRATION_API_PORT or 8767)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="Entry config YAML path")
    return p


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(ROOT / ".env")
    args = build_parser().parse_args(argv)

    api_key = os.environ.get("REGISTRATION_API_KEY", "").strip()
    backend_url = os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:8765").strip()
    device_key = os.environ.get("BACKEND_DEVICE_KEY", "").strip()
    producer_id = os.environ.get("PRODUCER_ID", "demo-face-cam-01").strip()
    port = args.port or int(os.environ.get("REGISTRATION_API_PORT", "8767") or 8767)

    if not api_key:
        print("ERROR: REGISTRATION_API_KEY is not set in .env (fail-closed).", file=sys.stderr)
        return 2
    if not device_key:
        print("ERROR: BACKEND_DEVICE_KEY is not set in .env (fail-closed).", file=sys.stderr)
        return 2

    backend = SentryBackendV1Client(
        base_url=backend_url,
        device_key=device_key,
        producer_id=producer_id,
        mock_mode=True,
    )
    runtime = RegistrationApiRuntime(
        backend_client=backend,
        api_key=api_key,
        config_path=args.config,
        mock_mode=True,
    )
    server = create_registration_api_server(args.host, port, runtime=runtime)
    print(f"SENTRY Registration API listening on http://{args.host}:{port}", flush=True)
    print(f"Reporting enrollment results (fail-closed) to {backend_url} as {producer_id}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nRegistration API stopped cleanly.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
