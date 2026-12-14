# SENTRY Facial Recognition — Admin Settings Specification (Desktop App Handoff)

> **Team:** Facial Recognition AI Service (`src/face_recognition`)  
> **Pipeline:** Fine-tuned YOLOv11-face (`yolov11n-face-finetuned.onnx`) + InsightFace `2d106det.onnx` (5-point landmarks) + ArcFace `w600k_r50.onnx` (512-D cosine similarity).  
> **Wire Contract:** Backend Contract `1.1.0` (`POST /api/v1/lanes/events`, `GET /api/v1/face-service/work`, `GET/POST /api/v1/face-service/enrollments`, `60 s` heartbeat).  
> **Current Config Behavior:** The Face service loads local YAML (`configs/recognition_policy.yaml`, `configs/preprocessing.yaml`, `configs/registration.yaml`) and local `.env` at startup. Backend config pull/push is currently **unimplemented**, so changes require a service restart until a settings delivery endpoint is agreed upon with Backend.

---

## 1. Proposed Admin-Editable Settings

| Setting Name | Type | Default Value | Min / Max or Allowed Values | Live or Restart | Sync Direction (Service ↔ Backend) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Match accept threshold** (`policy.accept_threshold`) | `float` | `0.65` | `0.40` – `0.85` (step `0.01`; must be `> reject_threshold`) | **Restart** | **Service reads local YAML** *(future: pull from Backend)* | Cosine similarity cutoff for `MATCH`. Currently uncalibrated placeholder (`thresholds_calibrated: false`); **must be calibrated on held-out sessions** before campus rollout. |
| **Match reject threshold** (`policy.reject_threshold`) | `float` | `0.45` | `0.20` – `0.65` (step `0.01`; must be `< accept_threshold`) | **Restart** | **Service reads local YAML** *(future: pull from Backend)* | Cosine similarity cutoff below which a probe is `NO_MATCH` (`unknown`). Scores between `reject_threshold` and `accept_threshold` become `uncertain` (`NO_MATCH` on R4 wire). |
| **Runner-up margin** (`policy.runner_up_margin`) | `float` | `0.08` | `0.02` – `0.25` (step `0.01`) | **Restart** | **Service reads local YAML** *(future: pull from Backend)* | Minimum cosine similarity gap (`top1 - top2`) required to avoid ambiguous matches between two enrolled users. |
| **Face detector confidence** (`detection.score_threshold`) | `float` | `0.50` | `0.30` – `0.85` (step `0.05`) | **Restart** | **Service reads local YAML** | Minimum YOLOv11-face bounding-box confidence score. |
| **Minimum face size** (`quality.min_face_px`) | `int` (px) | `60` | `40` – `160` px | **Restart** | **Service reads local YAML** | Smaller side of detected face box required to pass the quality gate. |
| **Blur threshold** (`quality.blur_min_laplacian_var`) | `float` | `30.0` | `10.0` – `100.0` | **Restart** | **Service reads local YAML** | Minimum Laplacian variance on 112×112 face crop (rejects motion-blurred frames). |
| **Lighting min / max** (`quality.exposure_mean_min` / `exposure_mean_max`) | `int` (`0–255`) | `45` / `215` | Min `20–90` / Max `180–245` (`min < max`) | **Restart** | **Service reads local YAML** | Rejects severely underexposed (`too_dark`) or glare-blown (`too_bright`) faces. |
| **Max head tilt** (`quality.max_roll_deg`) | `int` (deg) | `40` | `15` – `45` degrees | **Restart** | **Service reads local YAML** | Maximum head roll allowed before rejecting; tilted faces within limit are auto-straightened by 5-point Umeyama alignment. |
| **Gate frame budget** (`policy.frame_budget`) | `int` | `5` | `1` – `15` frames | **Restart** | **Service reads local YAML** | Max frames evaluated per entry attempt within the 3 s `receipt_closes_at` window. |
| **Consistent frames required** (`policy.min_consistent_frames`) | `int` | `2` | `1` – `5` frames (`<= frame_budget`) | **Restart** | **Service reads local YAML** | Minimum agreeing frames required before emitting `MATCH`. |
| **Registration min / max per angle** (`registration.min_samples_per_pose_bin` / `max_samples_per_pose_bin`) | `int` | `5` / `10` | Min `1–10` / Max `2–15` (`min <= max`) | **Restart** | **Service reads local YAML** | Across the 7 required angles (`35` min – `70` max total frames per registration). |
| **Registration session timeout** (`registration.session_timeout_seconds`) | `float` (s) | `120.0` | `60.0` – `300.0` seconds | **Restart** | **Service reads local YAML** | Auto-expires an unfinished registration session and wipes in-memory biometrics. |
| **Gate camera transport** (`CAMERA_TRANSPORT`) | `enum` | `"isapi"` | `"isapi"`, `"rtsp"` | **Restart** | **Local deployment `.env`** *(never sent to Backend)* | `"isapi"` = on-demand Hikvision HTTP snapshot (recommended for gate); `"rtsp"` = continuous TCP stream. |
| **Gate camera host & channel** (`HIKVISION_HOST`, `HIKVISION_CHANNEL`) | `string` / `enum` | `""` / `"102"` | Valid LAN IP/host; channel `"101"` (main) or `"102"` (sub) | **Restart** | **Local deployment `.env`** *(never sent to Backend)* | Only for the gate Hikvision camera. Registration uses the workstation's local webcam selector, not Hikvision. |
| **Heartbeat interval** (`heartbeat_interval_s`) | `int` (s) | `60` | `15` – `90` seconds | **Restart** | **Service CLI / startup** | Must remain `< 180 s` backend offline timeout. |

---

## 2. Face-Specific Operational Answers

### A. Match Thresholds
* Matching uses **L2-normalized 512-D Cosine Similarity** in `[-1.0, +1.0]` (**never** displayed or treated as a percentage probability).
* `accept_threshold` (`0.65`) and `reject_threshold` (`0.45`) are currently **uncalibrated starting placeholders** (`thresholds_calibrated: false`). After formal multi-session + unknown-volunteer calibration, the calibrated values should be frozen and versioned via `threshold_config_version`.

### B. Liveness Detection (On or Off?)
* **Not implemented (`false` — no admin toggle).**
* As documented in `src/face_recognition/registration.py` (`Known limitation R10`), active/passive liveness and anti-spoofing are **not implemented**. Guided 7-angle pose capture during supervised ICT registration is a weak mitigation only. **Do not expose a "Liveness On/Off" switch** in the Desktop Settings UI, as it would falsely imply anti-spoofing protection that does not exist.

### C. Settings Tied to the Consent & Privacy Agreement
* **Mock mode vs. Real mode (`mock_mode: true`):** Strictly governed by formal consent and privacy approval (currently locked to **mock mode**: enrollment `template_id` must start with `mock-`, and `score: null` is sent on `R4FaceObservation`). An admin **cannot** flip this in the UI without privacy-custodian sign-off.
* **Consent verification (`consent_ref`):** Mandatory before every registration session (`POST /api/v1/registration/start` fails closed if Backend is offline or consent is missing/revoked). Cannot be disabled in Settings.
* **Withdrawal / Revocation (`T32`):** Withdrawing consent permanently deletes the encrypted template file (`templates/<user_code>/v<N>.enc`), leaves a non-biometric revocation record so revocation survives restarts, and invalidates the live matcher cache immediately.
* **Zero biometrics to Backend:** Raw camera frames, face crops, and 512-D embeddings **never** leave the Face service or reach the SENTRY Backend.

---

## 3. What an Admin Must NEVER Change

| Immutable Item | Reason / Guardrail |
| :--- | :--- |
| **Consent requirement & `T32` withdrawal/revocation enforcement** | Legal/privacy requirement; registration must always fail closed without verified consent and Backend confirmation. |
| **Mock-mode privacy gate (`mock-` template prefix, `score: null` in mock mode)** | Controlled only by formal Project Owner / privacy-custodian approval, never a desktop admin toggle. |
| **Biometric custody boundary (no images/embeddings sent to Backend or Git)** | Raw frames are discarded from RAM after embedding; templates are AES-256-GCM encrypted strictly outside Git. |
| **Evidence-only / non-authorizing role** | Face service never grants gate access, never issues gate commands, and never modifies vehicle/user authorizations. |
| **Contract `1.1.0` schemas & enums (`R4FaceObservation`: `MATCH` / `NO_MATCH` / `MULTIPLE`, `score_type: "cosine_similarity"`)** | Frozen integration contract with central SENTRY Backend. |
| **Model weights & SHA-256 checksums (`yolov11n-face-finetuned.onnx`, `2d106det.onnx`, `w600k_r50.onnx`)** | Verified via SHA-256 at startup; must only be updated through controlled model releases, never hand-edited in Settings. |
| **Similarity metric (`cosine_similarity`) & 112×112 ArcFace alignment template** | Changing preprocessing breaks compatibility with all existing encrypted templates. |
| **Secrets & credentials (`BACKEND_DEVICE_KEY`, `REGISTRATION_API_KEY`, `HIKVISION_PASS`, `TEMPLATE_STORE_KEY_REF`)** | Deployment-controlled environment secrets — never stored in YAML, never returned in plaintext by any Settings API, and never logged. |
| **Device identity (`PRODUCER_ID`, `checkpoint_id`, `lane_id`, entry-only scope)** | Bound to Backend device key authorization; exit lanes omit facial recognition. |
