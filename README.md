# SENTRY Facial Recognition Module

Produces **candidate biometric evidence** for backend verification. It never
grants access, never connects to PostgreSQL, and never sends raw images or
embeddings to Flutter apps.

## Status & Scope (Phase 11 Handoff)

* **Delivered (Mock / Synthetic Scope):** Phases **1–11** including **Phase 5A
  (new-user face registration)**, verified against contract candidate
  `CANDIDATE-2026-10-30.2` on CPU with synthetic fixtures and injected mocks.
* **Explicitly Blocked (Real / Live Scope):**
  * Real FastAPI HTTPS/WSS transport (`--backend-mode real`, `HttpsFacePort`) — **BLOCKED** pending B03/B04/B09 (approved contracts, device auth).
  * Real participant enrollment & live webcam registration — **BLOCKED** pending B05 (purpose-specific consent, privacy custodian sign-off, owner template API).
  * Physical camera & gate passage integration — **BLOCKED** pending B07 (camera calibration, independent passage integration).

## Setup (Windows PowerShell)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q tests
```

## Quick Start (Mock / Synthetic Mode)

```powershell
# Task-bound synthetic recognition cycle (no weights, camera, or network)
.\.venv\Scripts\python.exe -m face_recognition --config configs/entry.example.yaml --backend-mode mock
.\.venv\Scripts\python.exe scripts/run_recognition.py --config configs/entry.example.yaml --backend-mode mock

# Phase 5: Controlled synthetic enrollment (U001-U007)
.\.venv\Scripts\python.exe scripts/enroll_faces.py --mode synthetic --backend-mode mock

# Phase 5A: Guided new-user registration (U008, AES-256-GCM local store)
.\.venv\Scripts\python.exe scripts/register_face.py --mode synthetic --user-code U008 --consent-ref synthetic-fixture --backend-mode mock

# Phase 6 & 10: Calibration / evaluation + p50/p95 CPU latency profiling
.\.venv\Scripts\python.exe scripts/evaluate_model.py --mode synthetic --split calibration --policy configs/recognition_policy.yaml
.\.venv\Scripts\python.exe scripts/evaluate_model.py --mode synthetic --split evaluation --policy configs/recognition_policy.yaml
```

## Module Documentation (Runbooks)

* [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md) — Dataset capture notes, custody, and split policy.
* [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md) — Pretrained model setup, checksums, and licenses (`buffalo_l` / `w600k_r50.onnx`: MIT code, **non-commercial research only** weights; YuNet detector weights kept outside Git).
* [docs/ENROLLMENT_WORKFLOW.md](docs/ENROLLMENT_WORKFLOW.md) — Phase 5 controlled enrollment & Phase 5A new-user registration (AES-256-GCM store, rules R1–R10, backend API-change request checklist).
* [docs/RECOGNITION_PIPELINE.md](docs/RECOGNITION_PIPELINE.md) — Phase 7 task-bound capture, timing/expiry invariants, dropped frames, and camera reconnect behavior.
* [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md) — Phase 8 `FACE` / `HEARTBEAT` / `WS-01` contracts, `Outbox` retries, and `HttpsFacePort` seam.
* [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) — Exact test commands, coverage matrix, and blocked live items.

## Privacy & Safety Rules

* **No real capture without verified consent:** `CONSENT_REGISTRY_PATH` and `PRIVATE_TEMPLATE_ROOT` must live outside Git. `webcam` mode refuses `synthetic-fixture`.
* **No secrets or biometrics in Git:** Copy `.env.example` to `.env` (gitignored). Never commit images, crops, `.onnx` weights, `.enc` templates, or keys.
* **Known limitations:** Synthetic vectors validate code paths only; liveness/anti-spoofing is not implemented; placeholder thresholds (`thresholds_calibrated: false`) must be tuned on consented calibration data before live deployment.
