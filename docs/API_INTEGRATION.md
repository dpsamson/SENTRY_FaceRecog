# API integration (Phase 8) — mock only

Status: **PROVISIONAL CANDIDATE-2026-10-30.2**. No FACE/TASK/HEARTBEAT/WS-01 handler
exists in the backend yet. Nothing here talks to a network or database. Real mode is
refused (`create_backend("real")` and `HttpsFacePort` both raise `BackendNotApprovedError`).

| Piece | File | What it does |
|---|---|---|
| FACE & HEARTBEAT events | `events.py` | Builds and validates candidate `face_observation` and `device_heartbeat` (§7.10, `correlation_id: null`). Scope fields come from the assigned task. No images or embeddings |
| Mock backend & HTTPS seam | `backend_client.py` | `MockFacePort` (TASK polling, FACE `202/200/403/409/410/422/503`, HEARTBEAT `202/200/403/409/422/503`), `HttpsAdapterConfig` + `HttpsFacePort` (validated TLS/token seam, disabled until approved) |
| WS-01 notice client | `backend_client.py` | `TaskAndInvalidationClient` + `MockNoticeStream`: receives small `capture_task` and `template_invalidation` notices, deduplicates `event_id`, ignores stale versions, blocks biometric fields, and falls back to REST polling on disconnect (`1008`/`1012`) or `resync_required` |
| Delivery queue | `outbox.py` | Bounded queue. Retries send the **original** event unchanged (same `event_id`, UTC `occurred_at`, model/policy versions). Backoff with jitter. Stops at task deadline. Permanent errors are never retried |
| Fixture IDs | `synthetic.py` | Synthetic UUID mapping (U001..U007, V001..V008). Fixtures only |
| Contract tests | `tests/contract/test_face_contract.py` | Draft 2020-12 JSON Schema + UUID/date-time FormatChecker + semantic, retry, HEARTBEAT, HTTPS seam, and WS-01 tests |

## Rules Enforced by Tests

* A receipt (`state: observation_received`) is **not** a decision and carries no permission.
* A timeout after the backend accepted an event is resolved by re-sending the exact same event (`200` replay), never a new event ID.
* Non-matched results (`unknown`, `uncertain`, `no_face`, `multiple_faces`) carry null `user_id` and `face_template_id`.
* U007 is one identity across V007 and V008. Each car has its own task, trigger, and correlation ID.
* Exit never creates a face task (`direction` must be `entry`).
* Heartbeats carry `correlation_id: null`, `boot_id`, `sequence_number`, and safe health status only.
* WebSocket notices never carry images, embeddings, or personal data; disconnect triggers immediate fallback to `assigned_tasks()` polling.

## Validating Against Real Schema Files

```python
from face_recognition.backend_client import candidate_face_validator
validate = candidate_face_validator(r"<implementation>\contracts\events\v1")
port = MockFacePort("face-entry-01", tasks, clock, validate=validate)
```

## Remaining Blockers Before Live Switch

Real HTTPS/WSS transport remains disabled until blockers **B03 / B04 / B05 / B07 / B09**
are closed (approved HTTP/WS contracts, device key provisioning, TLS/time verification,
privacy custodian sign-off, and official user/template UUID mapping).


---

## Backend Handoff — Frozen Contract 1.1.0 (`backend_v1.py`)

Implemented in `src/face_recognition/backend_v1.py` and `scripts/run_backend_worker.py` against the backend team's frozen OpenAPI 1.1.0 handoff (`guide/handoff_backend/openapi.yaml`):

| Route | Method | Client Method | Notes |
|---|---|---|---|
| `/api/v1/face-service/work` | `GET` | `poll_work()` | Polls open entry attempts (`poll_after_seconds: 2`); WebSocket fallback `/api/v1/ws/device` (`sentry.live.v1`, topic `face_work`). |
| `/api/v1/lanes/events` | `POST` | `submit_face_observation()` | Flat `R4FaceObservation` (`kind: "face"`, `match_status`: `MATCH`/`NO_MATCH`/`MULTIPLE`, `score: null` in mock mode, `202 Accepted`). |
| `/api/v1/face-service/enrollments` | `GET` | `poll_enrollments()` | Polls admin-started registration tasks. |
| `/api/v1/face-service/enrollments/{enrollment_id}/result` | `POST` | `submit_enrollment_result()` | Enforces FIX-02 C5 (`processing`, `completed` with `mock-...` `template_id` + `template_version`, or `failed`/`rejected` with `reason_code`). |
| `/api/v1/devices/heartbeats` | `POST` | `send_heartbeat()` | Sends every 60 s with `boot_id` (UUID) and monotonic `sequence_number` (`202 Accepted`). |

### Running Against the Local Backend Dev Server

1. Set `BACKEND_BASE_URL=http://127.0.0.1:8765`, `BACKEND_DEVICE_KEY=<device-key>`, and `PRODUCER_ID=demo-face-cam-01` in `.env` (never commit `.env`).
2. Run a single-pass smoke check:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_backend_worker.py --once
   ```
3. If running the local demo webapp at the same time as the backend dev server (which also binds `127.0.0.1:8765`), run the demo webapp on port `8766`:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_demo_webapp.py --port 8766
   ```
