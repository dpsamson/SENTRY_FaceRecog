# Recognition Pipeline (Phase 7 — Task-Bound Capture & Inference)

Implementation runbook for Phase 7 of the SENTRY facial recognition module.
Canonical specifications live in `UPDATED_FACE_RECOGNITION_DEVELOPMENT.md` and
`02_INTEGRATION_CONTRACTS.md`.

## End-to-End Flow

```text
Assigned Entry Task (BackendPort.assigned_tasks)
  └─> Validate task (entry-only, correlation_id, trigger_event_id, gate/lane, expires_at)
        └─> Bind to lane FrameSource & clear stale buffer (reset_buffer)
              └─> Capture up to policy.frame_budget frames (UTC occurred_at + monotonic timer)
                    └─> Phase 3: detect_faces -> assess_quality -> align_face (112x112 BGR)
                          └─> Phase 4: embedder.embed -> 512-D L2-normalized vector
                                └─> Phase 6: FaceMatcher.match_frames (multi-frame consistency)
                                      └─> Phase 8: build_face_event -> Outbox -> BackendPort
```

## Key Invariants

* **Entry only:** `validate_task` rejects any non-`entry` direction. Exits never dispatch a face task.
* **Exact correlation:** `gate_id`, `lane_id`, `direction`, `trigger_event_id`, and `correlation_id` are copied from the assigned task and never guessed from the latest observation.
* **Exactly one observation per task:** Completed `correlation_id`s are tracked so repeated task polling returns `already_completed` without emitting duplicate FACE events.
* **Timing:** Frame capture timestamps use UTC (`occurred_at`), preserved unchanged across `Outbox` retries. Local processing duration (`processing_duration_ms`) uses a monotonic clock.
* **Deadline expiry:** Tasks past `expires_at` before capture, during capture, or before emission are abandoned safely (`status="expired"`) with no event emitted.

## Dropped Frames and Camera Reconnect Behavior

* **Bounded capture buffer:** `SyntheticFrameSource` uses a fixed-size `deque(maxlen=max_buffer_frames)`. When full, the oldest frame is dropped and `dropped_frames` increments so memory stays bounded.
* **Task boundary reset:** `source.reset_buffer()` is called at the start of every task so no stale frame from an earlier subject or lane is reused.
* **Disconnect mid-task (`CameraDisconnectedError`):**
  1. Any partial frames/embeddings collected before the disconnect are **immediately cleared** (never mixed with post-reconnect frames).
  2. The lane is marked **degraded** (`pipeline.degraded_lanes`).
  3. The pipeline attempts `source.reconnect()` up to `max_reconnect_attempts` (default `1`).
  4. If reconnect succeeds and a fresh frame arrives, the degraded flag clears and capture proceeds cleanly.
  5. If reconnect fails, the task is abandoned safely (`status="camera_degraded"`, `degraded=True`) and **no fabricated face count or similarity score is emitted**.

## Commands

```powershell
# Run the synthetic mock recognition cycle (no weights, camera, or network)
.\.venv\Scripts\python.exe -m face_recognition --config configs/entry.example.yaml --backend-mode mock
.\.venv\Scripts\python.exe scripts/run_recognition.py --config configs/entry.example.yaml --backend-mode mock

# Run Phase 7 unit tests
.\.venv\Scripts\python.exe -m pytest -v tests/unit/test_capture_and_inference.py
```
