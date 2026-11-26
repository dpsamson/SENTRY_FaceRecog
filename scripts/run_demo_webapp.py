"""Launch the SENTRY single-page hybrid demo webapp (Synthetic + Live Webcam).

Usage:
    .\.venv\Scripts\python.exe scripts/run_demo_webapp.py
    .\.venv\Scripts\python.exe scripts/run_demo_webapp.py --port 8765 --no-browser

All encrypted templates, consent records, and mock display-name lookups are
stored OUTSIDE the Git repository (default: %LOCALAPPDATA%\\SENTRY_Face_Demo).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

from face_recognition.demo_webapp.backend import DemoRuntime, create_demo_server, load_dotenv_if_present


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the SENTRY local hybrid demo webapp.")
    p.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    p.add_argument("--runtime-dir", type=Path, default=None, help="Private store root (must be outside Git)")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv_if_present()
    runtime = DemoRuntime(runtime_dir=args.runtime_dir)
    server = create_demo_server(args.host, args.port, runtime=runtime)
    url = f"http://{args.host}:{args.port}"
    print(f"SENTRY Face Demo Webapp running at {url}")
    print("Mode: Synthetic Demo (always ready) + Live Webcam (when .onnx weights are configured)")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
