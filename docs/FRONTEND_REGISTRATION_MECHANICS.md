# SENTRY Facial Recognition Registration — Mechanics & Features Handoff (Frontend Team)

This guide explains the **user experience, capture mechanics, live visual feedback, and rules** for the Facial Recognition Registration flow so the Frontend / Flutter Desktop team can wire their UI cleanly to the Face Service Registration API.

> For exact JSON request/response schemas and endpoint URLs, see the companion API contract: **[DESKTOP_REGISTRATION_API.md](./DESKTOP_REGISTRATION_API.md)**.

---

## 1. High-Level Flow & System Boundaries

* **Live Camera + Admin Multi-Angle Photo Upload (No Synthetic Mode):** The frontend registration screen supports **two real capture methods** — **Live Camera** (recommended) and **Admin Photo Upload** (uploading pre-taken multi-angle photos of the user). Do **not** include any Synthetic Demo mode, synthetic pose simulator, or `synthetic-fixture` testing controls in the frontend UI.
* **Dynamic Camera Selector (No Exclusive IP Camera Mode):** Do **not** build a separate "IP Camera" mode or toggle. Instead, enumerate only the **cameras currently available on the workstation** (built-in webcam, external USB webcam, etc.) and show a single **Camera Selector dropdown** so the operator can pick from whatever cameras are detected:
  * If **1 camera** is detected → select it automatically.
  * If **2+ cameras** are detected → let the operator switch cleanly between them before or during capture.
  * If **0 cameras** are detected → show a clear *"No camera available"* state and disable Start.
* **Direct media path:** Captured frames are sent **directly** from the Frontend App to the **Face Service Registration API** (`:8767`) over LAN/Wi-Fi (or Tailscale / Cloudflare Tunnel).
* **Zero biometrics on SENTRY Backend:** Raw images and embeddings are **never** sent to or stored by the SENTRY Backend — raw frames are discarded from RAM immediately after embedding.
* **Backend as the "Go Sign" (Fail-Closed):**
  1. Frontend asks SENTRY Backend to start an enrollment → receives `enrollment_id` (UUID) + `consent_ref`.
  2. Frontend runs registration against the Face Service API using that `enrollment_id`.
  3. Face Service reports `processing` → `completed` (`template_id`, `template_version`) — or `rejected`/`failed` — to SENTRY Backend.
  4. If the SENTRY Backend is offline or returns `503`, the Face Service **fails closed** (refuses to start or activate).

---

## 2. The 4-Step Registration Wizard (UX Mechanics)

Keep the UI progressive — only show the primary action for the current step so operators aren't overwhelmed.

### Step 1 — Camera Selection, Profile & Consent
* **Camera Selector:** Automatically list all cameras available on the device (built-in or connected USB cameras) in a single dropdown — no separate IP Camera or Synthetic mode toggles.
* **Inputs:** `enrollment_id` (from Backend), `user_code` (format `U001`–`U99999999`), `consent_ref`, `operator_ref`.
* **Action:** Call `POST /api/v1/registration/start`.
* **What happens:** Face Service notifies SENTRY Backend (`status: "processing"`), opens a 120-second in-memory capture session, and returns the exact capture targets (`min_samples`, `max_samples`, `min_per_pose`, `max_per_pose`, `required_pose_bins`).

### Step 2 — Free-Order Multi-Angle Capture (7 Angles)
* **Required Angles (7):**
  1. `frontal` — Look straight at the camera
  2. `slight_left` — Turn head slightly left
  3. `far_left` — Turn head further left
  4. `slight_right` — Turn head slightly right
  5. `far_right` — Turn head further right
  6. `up` — Tilt chin slightly up
  7. `down` — Tilt chin slightly down
* **No Forced Order:** Users do **not** have to follow a rigid sequence. They can move their head naturally in any order, and every valid frame is automatically classified into its matching angle bin.
* **Per-Angle Quotas:**
  * **Live Camera (`capture_mode: "live"`):** **5 min** to **10 max** frames per angle (`35` min – `70` max total) at ~24 fps auto-capture.
  * **Admin Photo Upload (`capture_mode: "photo_upload"`):** **1+ photo** per required angle (`7` min total across all 7 angles, no frame-spacing delay). Upload either one-by-one via `/frame` or as a batch via `POST /api/v1/registration/upload_photos` — the response flags any rejected photo (e.g. blurry, too dark, missing angle) so the admin can replace just that angle.
  * **UI Checklist Behavior:** Display the 7 angle chips showing `count / min_per_pose+` (`5+` in live mode, `1+` in photo-upload mode). Turn a chip **green (`✓ count`)** as soon as it meets its minimum. Gently list only the remaining missing angles in the prompt banner.
* **Hands-Free 24 fps Auto-Capture:**
  * Capture webcam frames at ~24 fps (every `~42 ms`) as JPEG (`quality ~0.85`) and POST to `/api/v1/registration/frame`.
  * **Important concurrency rule:** Serialize requests (keep a `busy` flag so the next frame is only sent after the previous response returns) — never flood parallel HTTP calls.
  * Provide an **Auto-Capture toggle** (on by default), a **Manual Capture** button, and a **Cancel** button.
* **Unlocking Step 3:**
  * Unlock **"Proceed to Step 3"** as soon as `ready_to_finalize === true` (all 7 angles have ≥ 5 frames and `accepted_count >= 35`).
  * Allow the user to keep capturing extra frames up to `max_samples` (70) or click Proceed immediately; auto-advance to Step 3 once `accepted_count >= max_samples`.

### Step 3 — Consistency, Outlier & Duplicate Check
* **Action:** Stop auto-capture and call `POST /api/v1/registration/finalize`.
* **What happens on the Face Service:**
  * Drops outlier frames (e.g., if another person briefly stepped in front of the camera).
  * Checks the candidate template against all existing encrypted templates to flag duplicate/already-enrolled identities.
* **UI Result:**
  * If `status === "ready_for_verification"` → advance to **Step 4** (show `samples_kept` and `outliers_dropped`).
  * If `status === "rejected"` → Face Service automatically reports `rejected` to SENTRY Backend; show `reason` to the operator and return to Step 1.

### Step 4 — Fresh Probe Verification & Encrypted Activation
* **Prompt:** *"Look straight at the camera and click Verify & Save."*
* **Action:** Capture **2 fresh frontal frames** from the webcam and call `POST /api/v1/registration/verify`.
* **What happens on the Face Service:**
  * Verifies that the live person matches the newly built template (and has sufficient margin over any other enrolled user).
  * Encrypts the 512-D ArcFace mean vector + up to 5 pose exemplars locally using **AES-256-GCM** outside Git, wipes all raw frames from RAM, and reports `status: "completed"` (`template_id`, `template_version`) to the SENTRY Backend.
* **UI Result:**
  * If `verified === true` → show **Registration Complete** confirmation (user is now active for gate entry!).
  * If `verified === false` → keep session open on Step 4, display `reason`, and let the operator retry the frontal probe.

---

## 3. Built-In Smart Features & Visual Feedback to Render

Every `POST /api/v1/registration/frame` response includes rich live feedback so the Frontend can guide the user in real time:

### A. Closest-Face Auto-Selection (Bystander Protection)
* Powered by **YOLOv11-face** + **InsightFace `2d106det`** (5-point landmarks) + **ArcFace `w600k_r50`**.
* If bystanders walk behind the subject, the Face Service automatically selects the **closest face** (largest bounding-box area `width × height`) for registration and probe verification.
* **Canvas Overlay Guidelines** (scale coordinates using `frame_size: [width, height]`):
  * `face_box` (closest/target face): draw in **solid green (`#22c55e`)** when `accepted: true`, or **solid amber (`#f59e0b`)** when `accepted: false`.
  * `other_face_boxes` (background faces): draw in **dashed gray (`#94a3b8`)**.
  * When `closest_face_selected === true`, display a subtle note: *"Closest face selected"*.

### B. Live Lighting Quality Indicator (`lighting`)
Good, even lighting during registration directly improves gate recognition accuracy. Render `lighting` as a color-coded pill right above or beside the camera feed:

| `lighting.status` | Face Brightness (`0–255`) | Recommended Badge Color | Meaning |
|---|---|---|---|
| `"good"` | `85 – 215` | **Green** | Ideal even lighting for registration |
| `"low_light"` | `45 – 84` | **Amber** | Warning — frames still accepted, but advise brighter lighting |
| `"too_dark"` | `< 45` | **Red** | Rejected by quality gate — user must move to brighter light |
| `"too_bright"` | `> 215` or `> 35%` glare | **Red** | Rejected by quality gate — reduce direct light / glare |

### C. Server-Side Quality & Rejection Reasons (`accepted: false`)
The Frontend does **not** need to implement blur, exposure, or pose math — just display a friendly hint based on `reason`:

| `reason` | Suggested User Hint |
|---|---|
| `no_face` | "No face detected — center your face in the camera." |
| `face_covered` | "Face covering / mask detected — please remove mask (eyeglasses are allowed)." |
| `blurry` | "Hold steady — frame is blurry." |
| `too_dark` | "Too dark — move to a brighter area." |
| `too_bright` / `exposure_clipped` | "Too bright / glare — reduce direct light on your face." |
| `face_too_small` | "Move closer to the camera." |
| `face_cut_off` | "Keep your whole face inside the frame." |
| `pose_roll` | "Straighten your head slightly." *(Tilts up to `40°` are automatically straightened by 5-point Umeyama alignment!)* |
| `pose_yaw` / `pose_pitch` | "Angle too extreme — turn slightly back toward the camera." |
| `pose_bin_full` | "This angle already has 10/10 frames — turn to a remaining angle." |
| `duplicate_frame` / `frame_spacing_too_short` | *(Ignore silently during auto-capture — normal at 24 fps.)* |
| `session_timeout` | "Session timed out (120 s) — please restart registration." |

### D. Optional Collapsible Technical Drawer
* Keep raw pose numbers (`live_pose.yaw`, `live_pose.pitch`) and receipt JSON tucked inside an expandable **"Technical Details"** drawer (collapsed by default) so the main registration screen stays clean.
* Current pose thresholds for reference:
  * Yaw: `slight ≥ 0.12`, `far ≥ 0.24`
  * Pitch: `up ≤ 0.51`, `down ≥ 0.61`

---

## 4. Security, Cancellation & Error Handling Rules

1. **Auth Header:** Send `Authorization: Bearer <REGISTRATION_API_KEY>` on every call. Never hardcode or log this key in UI logs.
2. **Cancel Button:** Always call `POST /api/v1/registration/cancel` if the operator aborts mid-session (wipes in-memory biometrics and marks the Backend enrollment `failed` with `CANCELLED_BY_OPERATOR`).
3. **Never Save Raw Photos:** Do not persist captured webcam JPEGs to local disk on the ICT laptop.
4. **Error Codes to Handle:**
   * `401 AUTHENTICATION_REQUIRED` — check `REGISTRATION_API_KEY`.
   * `422 REQUEST_INVALID` — invalid payload, undecodable frame, or expired/unknown `registration_id`.
   * `503 SERVICE_UNAVAILABLE` / `BACKEND_UNAVAILABLE` — SENTRY Backend is offline or returned an uncertain outcome; **do not auto-retry blindly** — refresh enrollment state from the Backend first.
5. **Withdrawn Users (`T32`):** Once a user withdraws consent, their encrypted template is permanently deleted while their `user_code` keeps a non-biometric revocation record so it cannot be silently reused without a new audit trail.
