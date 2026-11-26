# Testing Guide & Handoff Evidence (Phase 11)

Implementation runbook for testing and verifying the SENTRY facial recognition
module (`ai_services/face_recognition/`). Canonical requirements live in
`UPDATED_FACE_RECOGNITION_DEVELOPMENT.md`, `04_TESTING_AND_SUBMISSION.md`, and
`06_API_STATUS_AND_BLOCKERS.md`.

## Declared Verification Scope

* **Verified scope:** **Synthetic / mock development scope** (`READY_FOR_MOCK_DEVELOPMENT`,
  contract candidate `CANDIDATE-2026-10-30.2`, CPU runtime, no network, no camera,
  no real participant media).
* **Explicitly BLOCKED / NOT RUN:**
  * Real FastAPI HTTPS/WSS integration (`BLOCKED` — B03/B04/B09: unapproved business contracts & device auth).
  * Real participant enrollment/template storage (`BLOCKED` — B05: purpose-specific consent, privacy custodian sign-off, and owner-controlled template API).
  * Live physical camera / gate actuation tests (`BLOCKED` — B07: camera calibration, device scopes, and independent passage integration).
  * Optional `onnx` graph-generation tests (`SKIPPED` — 3 tests in `test_arcface_onnx.py` and `test_onnx_embedder.py` require optional `dev` dependency `onnx`).

## Environment Setup (Windows PowerShell)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

## Exact Tested Commands

### 1. Full Automated Test Suite

```powershell
# All unit, contract, and cross-module mock integration tests
.\.venv\Scripts\python.exe -m pytest -q tests

# By test layer
.\.venv\Scripts\python.exe -m pytest -v tests/unit
.\.venv\Scripts\python.exe -m pytest -v tests/contract
.\.venv\Scripts\python.exe -m pytest -v tests/integration
```

### 2. Phase CLI Targets (Synthetic / Mock Mode)

```powershell
# Phase 1 — CLI help (no weights, camera, or network)
.\.venv\Scripts\python.exe -m face_recognition --help

# Phase 5 — Controlled synthetic enrollment (U001-U007 + withdrawal)
.\.venv\Scripts\python.exe scripts/enroll_faces.py --mode synthetic --backend-mode mock --withdraw U005

# Phase 5A — Guided new-user registration (U008, AES-256-GCM local store)
.\.venv\Scripts\python.exe scripts/register_face.py --mode synthetic --user-code U008 --consent-ref synthetic-fixture --backend-mode mock

# Phase 6 & 10 — Calibration & frozen-policy evaluation + p50/p95 CPU latency
.\.venv\Scripts\python.exe scripts/evaluate_model.py --mode synthetic --split calibration --policy configs/recognition_policy.yaml
.\.venv\Scripts\python.exe scripts/evaluate_model.py --mode synthetic --split evaluation --policy configs/recognition_policy.yaml

# Phase 7 & 8 — Task-bound synthetic recognition cycle -> MockFacePort
.\.venv\Scripts\python.exe -m face_recognition --config configs/entry.example.yaml --backend-mode mock
.\.venv\Scripts\python.exe scripts/run_recognition.py --config configs/entry.example.yaml --backend-mode mock
```

## Test Coverage Summary

| Suite | File(s) | What Is Verified |
|---|---|---|
| Phase 1 (Setup/Config) | `tests/unit/test_cli.py`, `tests/unit/test_config.py` | Config merging, secret rejection, include-escape guard, mock startup, real-mode refusal |
| Phase 2–3 (Dataset/Preproc) | `tests/test_validate_dataset.py`, `tests/unit/test_detection.py`, `tests/unit/test_alignment.py`, `tests/unit/test_preprocessing.py` | Negative fixtures (`tests/fixtures/bad_*.json`), zero/multiple-face handling, quality gates, deterministic 112x112 alignment |
| Phase 4 (Embeddings) | `tests/unit/test_embeddings.py`, `tests/unit/test_arcface_onnx.py`, `tests/unit/test_onnx_embedder.py` | 512-D L2-normalized vectors, checksum/spec enforcement, fail-closed NaN/Inf/shape checks |
| Phase 5 (Enrollment) | `tests/unit/test_enrollment.py`, `tests/unit/test_templates.py` | Mapping validation (`^U[0-9]{3,8}$`), non-biometric staging, idempotent retries, versioning, withdrawal surviving restart |
| Phase 5A (Registration) | `tests/unit/test_template_store.py`, `tests/unit/test_registration.py` | AES-256-GCM encryption/wrong-key failure, consent gate, pose bins, spacing, outlier drop, duplicate check, probe verification, T26/T32/U007 |
| Phase 6 & 10 (Matching/Eval) | `tests/unit/test_matching.py`, `tests/unit/test_evaluation.py` | Distinct-user ranking, threshold/margin edges, empty/revoked/unavailable gallery, pairwise FAR/FRR, open-set denominators, p50/p95 latency |
| Phase 7 (Capture/Inference) | `tests/unit/test_capture_and_inference.py` | Bounded ring buffer, disconnect/reconnect state clearing, degraded lane (no fabricated events), repeated task idempotency, interleaved lanes, expiry |
| Phase 8 (Contract) | `tests/unit/test_events.py`, `tests/unit/test_backend_mock.py`, `tests/unit/test_outbox.py`, `tests/contract/test_face_contract.py` | Draft 2020-12 JSON Schema + FormatChecker, `202/200/403/409/410/422/503`, HEARTBEAT (`correlation_id: null`), `HttpsFacePort` refusal, `WS-01` fallback |
| Phase 9 (Cross-Module) | `tests/integration/test_cross_module_workflows.py` | T01 car entry/exit, T04 moto RFID entry/exit, T22 U007 V007→V008 + overlap refusal, T05 hard mismatch, T02/T26 unknown/multiple, T27/T29 interleaved/expired, T32 withdrawal |

## Known Limitations

1. **Synthetic protocol-only metrics:** Synthetic vectors validate code paths and invariants only; they do not establish real-world biometric accuracy.
2. **Small sample size:** Seven baseline participants (`U001`–`U007`) cannot support broad population accuracy claims.
3. **No liveness / anti-spoofing (R10):** Prompted poses in supervised registration are a weak mitigation only.
4. **Uncalibrated placeholder thresholds:** Values in `configs/recognition_policy.yaml` and `configs/registration.yaml` (`thresholds_calibrated: false`) must be calibrated on consented held-out calibration sessions before live deployment.
