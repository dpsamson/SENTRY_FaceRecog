# SENTRY Face Registration API — Handoff for Flutter Desktop Team

This API lets the **Flutter Desktop App** (using whichever local/USB camera is available on the registration workstation) send live captured registration frames directly to the **Face Recognition Service** over LAN/Wi-Fi (or Tailscale / Cloudflare Tunnel), while keeping raw face images strictly off the SENTRY Backend.

> **UI Scope Note:** Registration is **live camera only** (no Synthetic testing mode, and no exclusive IP Camera mode). The Desktop App should simply enumerate the cameras currently available on the device and let the operator select one from a dropdown.

---

## 1. End-to-End Architecture

```mermaid
sequenceDiagram
    participant Desk as Flutter Desktop App (Selected Local Camera)
    participant Back as SENTRY Backend (Contract 1.1.0)
    participant Face as Face Service Registration API (:8767)

    Desk->>Back: 1. Admin clicks Start Enrollment (creates enrollment_id)
    Back-->>Desk: enrollment_id (UUID) + consent_reference
    Desk->>Face: 2. POST /api/v1/registration/start {enrollment_id, user_code, consent_ref}
    Face->>Back: POST /api/v1/face-service/enrollments/{id}/result {status: "processing"}
    Back-->>Face: 200 OK (fail-closed if Backend offline!)
    Face-->>Desk: registration_id + required 7 angles (5+ frames each)
    loop While capturing from selected camera
        Desk->>Face: 3. POST /api/v1/registration/frame {registration_id, image_base64}
        Face-->>Desk: {accepted, pose_bin, pose_bin_counts, lighting, face_box, ready_to_finalize}
    end
    Desk->>Face: 4. POST /api/v1/registration/finalize {registration_id}
    Face-->>Desk: {status: "ready_for_verification", samples_kept, outliers_dropped}
    Desk->>Face: 5. POST /api/v1/registration/verify {registration_id, probe_images_base64}
    Face->>Back: POST /api/v1/face-service/enrollments/{id}/result {status: "completed", template_id: "mock-...", template_version: "1"}
    Back-->>Face: 200 OK (go-sign confirmed!)
    Face-->>Desk: {verified: true, template_id, template_version, backend: {state: "completed"}}
```

* **Privacy boundary:** Raw webcam images stay strictly between the ICT Desktop App and the Face Service (discarded from RAM immediately after embedding). The SENTRY Backend receives **only** `{status, template_id, template_version}` (or `reason_code`).
* **Fail-closed:** If the SENTRY Backend is offline or rejects a transition (`401`/`409`/`503`), the Registration API refuses to start or complete registration.

---

## 2. Connection & Authentication

* **Same Wi-Fi / LAN:** `http://<face-server-lan-ip>:8767`
* **Different network / remote:** Expose port `8767` via **Tailscale** or **Cloudflare Tunnel** (`https://...`) — zero code changes required.
* **Header required on every request:**
  ```http
  Authorization: Bearer <REGISTRATION_API_KEY>
  Content-Type: application/json
  ```
* Every response has the envelope `{"ok": true|false, "data": ..., "error": null|{code, message}}`.

---

## 3. Endpoints (7)

### 1. `GET /api/v1/registration/health`
Check readiness and retrieve current pose requirements (`min_samples: 35`, `min_per_pose: 5`, `max_per_pose: 10`, 7 angles for live capture; `min_samples: 7`, `min_per_pose: 1` for photo upload).

### 2. `POST /api/v1/registration/start`
Request (`capture_mode` is optional: `"live"` default for webcam capture, or `"photo_upload"` when the admin uploads multi-angle photos):
```json
{
  "enrollment_id": "aaadb432-3869-41af-99c9-be2b398a11eb",
  "user_code": "U001",
  "consent_ref": "consent-u001-2026",
  "operator_ref": "ict-admin-01",
  "capture_mode": "live"
}
```
Response (`200`):
```json
{
  "ok": true,
  "data": {
    "registration_id": "8f3a...",
    "enrollment_id": "aaadb432-3869-41af-99c9-be2b398a11eb",
    "user_code": "U001",
    "state": "capturing",
    "min_samples": 35,
    "target_samples": 45,
    "max_samples": 70,
    "min_per_pose": 5,
    "max_per_pose": 10,
    "required_pose_bins": ["frontal", "slight_left", "far_left", "slight_right", "far_right", "up", "down"],
    "backend": { "enrollment_id": "aaadb432-...", "state": "processing", "request_id": "..." }
  },
  "error": null
}
```

### 3. `POST /api/v1/registration/frame`
Send JPEG frames from the ICT laptop webcam (accepts raw base64 or `data:image/jpeg;base64,...`). Any angle order is accepted; the closest face is automatically selected if bystanders are present.
```json
{
  "registration_id": "8f3a...",
  "image_base64": "/9j/4AAQSkZJRgABAQ..."
}
```
Response (`200`):
```json
{
  "ok": true,
  "data": {
    "accepted": true,
    "reason": null,
    "pose_bin": "frontal",
    "accepted_count": 12,
    "min_samples": 35,
    "max_samples": 70,
    "min_per_pose": 5,
    "pose_bin_counts": { "frontal": 6, "slight_left": 6 },
    "covered_pose_bins": ["frontal", "slight_left"],
    "missing_pose_bins": ["far_left", "slight_right", "far_right", "up", "down"],
    "ready_to_finalize": false,
    "face_box": [180.0, 95.0, 220.0, 260.0],
    "other_face_boxes": [],
    "closest_face_selected": false,
    "frame_size": [640, 480],
    "live_pose": { "yaw": 0.012, "pitch": 0.541 },
    "lighting": { "status": "good", "mean_intensity": 134.2, "clipped_fraction": 0.0, "message": "Lighting: Good (134/255)" }
  },
  "error": null
}
```
* **Lighting UI hint:** `lighting.status` is `"good"` (green), `"low_light"` (amber warning), or `"too_dark"` / `"too_bright"` (red).

### 3B. `POST /api/v1/registration/upload_photos` *(Batch Multi-Angle Photo Upload)*
When `capture_mode` is `"photo_upload"`, the admin can upload a batch of multi-angle photos (at least **1 photo per required angle** across the 7 angles) in a single request instead of sending frames one-by-one:
```json
{
  "registration_id": "8f3a...",
  "images_base64": ["/9j/4AAQ...", "/9j/4AAQ...", "..."]
}
```
Response (`200`) returns per-photo acceptance/angle/lighting results plus overall `pose_bin_counts`, `missing_pose_bins`, and `ready_to_finalize`. All quality gates, outlier filtering, duplicate checks, and AES-256-GCM encryption still apply identically.

### 4. `POST /api/v1/registration/finalize`
Call once `ready_to_finalize` is `true` (all 7 angles have ≥ 5 frames). Runs outlier filtering & duplicate checks; if rejected, automatically reports `rejected` to SENTRY Backend.
```json
{ "registration_id": "8f3a..." }
```

### 5. `POST /api/v1/registration/verify`
Capture 2 fresh frontal probe frames from the webcam and send them to confirm self-match, encrypt the template locally (AES-256-GCM), and report `completed` (`template_id`, `template_version`) to the SENTRY Backend.
```json
{
  "registration_id": "8f3a...",
  "probe_images_base64": ["/9j/4AAQ...", "/9j/4AAQ..."]
}
```

### 6. `POST /api/v1/registration/cancel`
Cancels an active session, wipes in-memory biometrics, and reports `failed` (`CANCELLED_BY_OPERATOR`) to the SENTRY Backend.
```json
{ "registration_id": "8f3a..." }
```
