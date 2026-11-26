"""Thin CLI wrapper delegating to `face_recognition.__main__.main` (Phase 7).

Usage:
    python scripts/run_recognition.py --config configs/entry.example.yaml --backend-mode mock
"""
from __future__ import annotations

import sys

from face_recognition.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
