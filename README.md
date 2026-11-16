# SENTRY face recognition module

Produces **candidate evidence** for backend verification. It never grants access.
Phase 1 (environment setup) only: package, configs and a mock-mode entry point.

## Setup (Windows PowerShell)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest tests
```

## Run

```powershell
.\.venv\Scripts\python.exe -m face_recognition --help
.\.venv\Scripts\python.exe -m face_recognition --config configs/entry.example.yaml --backend-mode mock
```

Mock mode needs no weights, camera or network. `--backend-mode real` is refused
until approved contracts, device authentication and privacy approval exist.

## Rules
- Synthetic data first. No real participant data without signed consent and a consent ID.
- No images, crops, embeddings, templates or private manifests in Git (see `.gitignore`).
- No secrets in tracked config. Copy `.env.example` to `.env` (ignored) for local values.
- Edit only this module directory.

## Status
Real model, detector, thresholds and preprocessing values are intentionally `null` in `configs/` until set.
