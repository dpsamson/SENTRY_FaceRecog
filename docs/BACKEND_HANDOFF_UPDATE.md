# Face Recognition Team — Backend Handoff Integration Update (Contract 1.1.0)

* **Date:** 2026-12-01
* **Branch:** `feat/yolov11-arcface`
* **Target Contract:** SENTRY Backend API Handoff — **Contract `1.1.0`** (frozen at `1.0.0` on `2026-11-28`; `README_face.md` & `openapi.yaml`)
* **Operating Mode:** **Mock mode** (until consent & privacy approval; `template_id` strictly prefixed with `mock-`, zero biometric media/vectors/scores sent to backend)
* **Test Status:** **`330 passed, 3 skipped`** (`pytest -q tests`, including end-to-end Contract `1.1.0` stub-HTTP tests)

---

## 1. Route-by-Route Implementation Status (All 5 Frozen Routes)

Implemented in `src/face_recognition/backend_v1.py` and wired into a runnable polling worker in `scripts/run_backend_worker.py`:

| # | Backend Route | Method | Implementation | Contract 1.1.0 Compliance |
|---|---|---|---|---|
| 1 | `/api/v1/face-service/work` | `GET` | `SentryBackendV1Client.poll_work()` | Parses `{ok, data: {items, poll_after_seconds}, error, meta}`, extracts `attempt_id`, `checkpoint_id`, `lane_id`, `direction`, `vehicle_type`, `trigger.{source_id, event_id}`, `opened_at`, `expires_at`, `receipt_closes_at`. |
| 2 | `/api/v1/lanes/events` | `POST` | `build_r4_face_observation()` + `submit_face_observation()` | Sends flat `R4FaceObservation` (`kind: "face"`, `schema_version: "1.0.0"`, `additionalProperties: false`). Maps internal 5-state statuses to `MATCH` / `NO_MATCH` / `MULTIPLE`. Sends `score: null` in mock mode with `score_type: "cosine_similarity"`. Accepts `202`. |
| 3 | `/api/v1/face-service/enrollments` | `GET` | `SentryBackendV1Client.poll_enrollments()` | Polls admin-started registration tasks (`enrollment_id`, `consent_reference`, `state`, `started_at`, `expires_at`) at `poll_after_seconds`. |
| 4 | `/api/v1/face-service/enrollments/{enrollment_id}/result` | `POST` | `build_enrollment_result()` + `submit_enrollment_result()` | Strictly enforces **FIX-02 C5** rules: `processing` (no template/reason), `completed` (`template_id` starting with `mock-` + `template_version`, no `reason_code`), `failed`/`rejected` (`reason_code`, no template). |
| 5 | `/api/v1/devices/heartbeats` | `POST` | `build_v1_heartbeat()` + `send_heartbeat()` | Sends every 60 s with `schema_version: "1.0.0"`, `event_type: "device_heartbeat"`, `correlation_id: null`, auto-managed `data.boot_id` (UUID), monotonic `data.sequence_number` (≥ 1), `status`, `uptime_seconds`, and `model_version` (`additionalProperties: false`). Accepts `202`. |

---

## 2. Agreement, Privacy & Error-Handling Controls Verified

* **Device Authentication:** Every request sends `Authorization: Bearer <BACKEND_DEVICE_KEY>`. The key is read from local gitignored `.env` (`BACKEND_DEVICE_KEY`) and is never logged or exposed in `repr()`.
* **Envelope & Error Branching:** All responses are parsed into `ApiResponse` (`ok`, `data`, `error_code`, `detail_code`, `request_id`, `contract_version`, `idempotent_replay`). Logic branches strictly on `error.code` and `error.details[0].code` — never on `error.message`.
* **`503 SERVICE_UNAVAILABLE` Safety:** Flagged as uncertain (`ApiResponse.is_uncertain_503`); the worker does not blindly replay state-changing writes and instead re-reads backend state on the next poll.
* **Evidence-Only & Biometric Privacy:** The face service never makes access decisions, never emits gate commands, and never transmits raw frames, face crops, embeddings, or scores (in mock mode) to the backend. Local templates remain AES-256-GCM encrypted outside Git.
* **Latency Budget Fit:** Measured end-to-end CPU inference on fine-tuned **YOLOv11-face + ArcFace (`w600k_r50`)** is **`p50 = 246.1 ms`**, **`p95 = 341.2 ms`** across 226 real held-out frames — well within the backend's 3-second `receipt_closes_at` window.

---

## 3. Files Added / Updated

* `src/face_recognition/backend_v1.py` — Contract 1.1.0 HTTP client (`urllib.request`, zero new dependencies) + strict OpenAPI payload builders and validators.
* `scripts/run_backend_worker.py` — Polling worker CLI for joint testing against `http://127.0.0.1:8765` (supports `--once` single-pass smoke check).
* `tests/contract/test_backend_v1_contract.py` — Unit + live stub-HTTP contract tests covering all 5 routes, `401`/`503` handling, FIX-02 C5 rules, `additionalProperties: false`, and key secrecy.
* `.env.example` — Added `BACKEND_BASE_URL`, `BACKEND_DEVICE_KEY`, and `PRODUCER_ID`.
* `docs/API_INTEGRATION.md` — Documented the 5 Contract 1.1.0 routes and worker run commands.

---

## 4. How to Run Joint Smoke Test (Local Dev Stack)

1. Start the backend dev server (`http://127.0.0.1:8765`) and issue a device key for `demo-face-cam-01`.
2. Add to the face service's local `.env`:
   ```env
   BACKEND_BASE_URL=http://127.0.0.1:8765
   BACKEND_DEVICE_KEY=<rotated-device-key>
   PRODUCER_ID=demo-face-cam-01
   ```
3. Run a single heartbeat + work/enrollment poll pass:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_backend_worker.py --once
   ```
   *(Note: if running the face demo webapp at the same time as the dev backend on port `8765`, start the demo webapp with `--port 8766`.)*

---

## 5. Resolved Clarifications (Contract 1.2.1 — Updated 2026-12-14)

All 3 clarifications from the Backend team have been implemented in `backend_v1.py`, `registration_api.py`, and `scripts/run_backend_worker.py`:

1. **`score` on `POST /api/v1/lanes/events`:**
   * **`MATCH`:** Always carries a numeric `score` in `[-1.0, 1.0]` (`0.99` placeholder in mock mode, with `score_type: "cosine_similarity"`) plus `attempt_id` from the work item.
   * **`NO_MATCH` / `MULTIPLE`:** Sends `score: null` and `subject_ref: null`.
2. **`subject_ref` on `MATCH`:**
   * Always sends the exact enrollment `template_id` (`mock-...` in mock mode) persisted during enrollment activation — never `user_id` or `user_code`.
3. **Polling (`GET /api/v1/face-service/work` & `/enrollments`):**
   * Confirmed 2-second polling (`poll_after_seconds`) is fully supported; WebSocket `/api/v1/ws/device` is optional and skipped for now.
