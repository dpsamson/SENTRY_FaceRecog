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
