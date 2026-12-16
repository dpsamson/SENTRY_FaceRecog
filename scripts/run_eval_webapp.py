"""Launch the standalone SENTRY Real-Data Evaluation Studio webapp.

Runs completely isolated from the deployed SENTRY service and demo webapp:
  - Default URL:    http://127.0.0.1:8768
  - Temp storage:   %LOCALAPPDATA%\\SENTRY_Eval_Studio (AES-256-GCM encrypted, outside Git)
  - Paper exports:  outputs/paper_eval/ (sanitized SVGs, 2x PNGs, JSON & CSVs — zero PII)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from face_recognition.eval_webapp.backend import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_EXPORT_DIR,
    EvalRuntime,
    create_eval_server,
    load_dotenv_if_present,
)


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present(ROOT / ".env")
    parser = argparse.ArgumentParser(description="SENTRY Real-Data Evaluation Studio (Paper Chart Generator)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8768, help="HTTP port (default: 8768)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Entry YAML config path")
    parser.add_argument("--runtime-dir", default=None, help="Private encrypted eval storage dir (outside Git)")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR), help="Paper bundle export directory")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args(argv)

    rt = EvalRuntime(
        runtime_dir=args.runtime_dir,
        export_dir=args.export_dir,
        config_path=args.config,
    )
    server = create_eval_server(args.host, args.port, runtime=rt)
    url = f"http://{args.host}:{args.port}/"
    st = rt.status()

    print("=" * 68)
    print("  SENTRY Real-Data Evaluation Studio (Paper Chart Generator)")
    print("=" * 68)
    print(f"  URL:           {url}")
    print(f"  Engine:        {'READY' if st['ready'] else 'NOT READY'} ({st['status_message']})")
    print(f"  Policy:        accept={st['policy']['accept_threshold']} / reject={st['policy']['reject_threshold']} (locked)")
    print(f"  Temp Storage:  {st['runtime_dir']}  (AES-256-GCM, outside Git)")
    print(f"  Export Folder: {st['export_dir']}")
    print("  Press Ctrl+C to stop.")
    print("=" * 68, flush=True)

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Evaluation Studio...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
