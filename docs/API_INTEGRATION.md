# API integration (Phase 8) — mock only

Status: **PROVISIONAL CANDIDATE-2026-10-30.2**. No FACE/TASK handler exists in the backend yet.
Nothing here talks to a network or database. Real mode is refused (`create_backend("real")`).

| Piece | File | What it does |
|---|---|---|
| FACE event + task rules | `events.py` | Builds and validates the candidate FACE event. Scope fields (gate, lane, trigger, correlation) are copied from the assigned task. No images or embeddings |
| Mock backend | `backend_client.py` | `MockFacePort`: task polling and FACE delivery. 202 first, 200 exact replay, 409 changed body, 403 wrong task/lane/producer, 410 expired, 422 invalid, 503 outage |
| Delivery queue | `outbox.py` | Bounded queue. Retries send the **original** event bytes. Backoff with jitter. Stops at the task deadline. Permanent errors are never retried |
| Fixture IDs | `synthetic.py` | Synthetic UUID mapping (U001..U007, V001..V008). Fixtures only |

Rules that tests enforce:
- A receipt (`state: observation_received`) is **not** a decision and carries no permission.
- A timeout after the backend accepted an event is resolved by re-sending the same event (200 replay), never a new event ID.
- Non-matched results (`unknown`, `uncertain`, `no_face`, `multiple_faces`) carry null `user_id` and `face_template_id`.
- U007 is one identity across V007 and V008. Each car has its own task, trigger and correlation ID.
- Exit never creates a face task (`direction` must be `entry`).

Validating against the owner's real schema files (once you have the implementation checkout):

```python
from face_recognition.backend_client import candidate_face_validator
validate = candidate_face_validator(r"<implementation>\contracts\events\v1")
port = MockFacePort("face-entry-01", tasks, clock, validate=validate)
```

Not done yet: HEARTBEAT events, a durable on-disk outbox, and the real HTTPS adapter (blocked until
approved contracts, device authentication and privacy approval exist).
