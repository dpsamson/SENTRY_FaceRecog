# Enrollment Workflow (Phase 5 — Controlled Enrollment)

Implementation runbook for Phase 5 of the SENTRY facial recognition module.
Canonical requirements live in the shared handoff documents (`00_START_HERE.md`,
`02_INTEGRATION_CONTRACTS.md`, `06_API_STATUS_AND_BLOCKERS.md`) and
`UPDATED_FACE_RECOGNITION_DEVELOPMENT.md`. This runbook documents the actual
module implementation and commands; it does not replace those specifications.

## Status and Boundaries

* **Mode:** **Synthetic / mock only** (`mode="synthetic"`, `--backend-mode mock`).
* **Real enrollment:** **Refused (`EnrollmentNotApprovedError`)** until
  purpose-specific consent, privacy custodian approval, and an owner-approved
  backend enrollment/template storage contract exist (blocker B05).
* **No database or HTTP mutation:** This module never connects to PostgreSQL,
  never invents an enrollment HTTP endpoint, and never sends raw images or
  embedding vectors through `EnrollmentPort` or to Flutter apps.
* **Phase 5A (new-user face registration):** Guided registration (`registration.py`,
  `template_store.py`, `scripts/register_face.py`) will build on top of these
  same `EnrollmentPort` and `TemplatePort` interfaces.

## Module Components

| File | Responsibility |
|---|---|
| `src/face_recognition/enrollment.py` | `EnrollmentService`, `EnrollmentSample`, `EnrollmentResult`, `EnrollmentPort`, `MockEnrollmentPort` |
| `src/face_recognition/templates.py` | `TemplatePort`, `TemplateRecord`, `InMemoryTemplateStore` (versioning, revocation, snapshot/restore) |
| `scripts/enroll_faces.py` | Synthetic enrollment CLI (built-in U001–U007 cohort or `--manifest` synthetic `face-private-1` manifest) |
| `tests/unit/test_enrollment.py` | Unit and CLI tests for enrollment, refusal, idempotency, re-enrollment, and withdrawal |
| `tests/unit/test_templates.py` | Unit tests for template immutability, spec compatibility, versioning, and revocation |

## Approvals and Identity Mapping

* Participant codes follow `^U[0-9]{3,8}$`: `U001`–`U007` are the baseline
  cohort, and new user codes (e.g., `U008`) are assigned by the owner/backend,
  never invented by the face module.
* `U007` owns two vehicles (`V007`, `V008`) but always has **one** face identity
  and **one** active template.
* Every enrollment requires an explicit `user_map` binding `user_code` → UUID.
  In synthetic mode this uses `face_recognition.synthetic.user_uuid(...)`.
  Synthetic UUIDs are fixtures only and can never be promoted to official IDs.
* Every `EnrollmentSample` must satisfy:
  * `split == "enrollment"` (calibration and evaluation splits are refused)
  * `"enrollment" in approved_usage_scope`
  * `source_kind == "synthetic"` (in synthetic mode)
  * non-empty `approval_ref`, consistent across all samples in the batch
  * unique non-empty `image_id`
  * `EmbeddingSpec` compatible with the store's pinned spec
  * finite `quality` in `[0.0, 1.0]`; samples below `min_quality` are excluded
    and at least `min_samples` usable samples are required.

## Controlled Preparation and Staging Flow

Order of effects is strictly **fail-closed**:

1. **Validate** mapping, revocation status, and every sample's split, scope,
   provenance, uniqueness, spec compatibility, and quality.
2. **Idempotency check:** compute deterministic `operation_id` from
   `(user_code, sorted(image_ids), model_version, preprocessing_version)`. If
   already activated in the store, return `state="already_enrolled"` without
   creating a duplicate.
3. **Aggregate:** compute the quality-weighted mean of usable embeddings and
   L2-normalize to a unit vector (`l2_normalize`).
4. **Stage metadata:** submit **non-biometric local metadata only** through
   `EnrollmentPort.stage(operation_id, metadata)`. `MockEnrollmentPort` rejects
   any raw arrays, bytes, or forbidden biometric keys (`vector`, `embedding`,
   `image`, etc.).
5. **Require acknowledgment:** only after `EnrollmentPort` returns a matching
   `operation_id` and `state="enrollment_staged"` does `EnrollmentService`
   activate the `TemplateRecord` in `TemplatePort`. If staging fails or times
   out after acceptance, nothing is activated locally; retrying the same batch
   reuses `operation_id` idempotently.

## Re-enrollment and Versioning

* Enrolling a new approved sample set for an existing non-revoked user creates
  `version = latest_version + 1` with a new `template_id`.
* The previous version is marked `superseded` only when the new version is
  activated after owner acknowledgment, and `cache_version` increments so
  downstream matching drops stale caches.
* Older or equal version numbers and reused `template_id` values are refused.

## Withdrawal and Deletion

1. **Local block first:** `EnrollmentService.withdraw(user_code, approval_ref)`
   calls `store.revoke_user(user_code)` immediately, deleting the user's active
   vector from memory, marking history entries `revoked`, and incrementing
   `cache_version`.
2. **Owner acknowledgment:** stages a non-biometric withdrawal record through
   `EnrollmentPort.stage_withdrawal(...)`.
   * On success: returns a non-biometric receipt with `state="revoked_acknowledged"`.
   * On transient outage/timeout: the user **remains blocked locally**, and the
     receipt returns `state="revoked_ack_pending"` so the call can be retried.
3. **Persistence across restart:** `InMemoryTemplateStore.snapshot()` /
   `restore()` preserves `revoked_users` and strips any revoked user's vector
   even if a stale snapshot contained one. Revoked users cannot be re-enrolled
   without a new owner-approved workflow.
4. **Backups and deletion ledger:** physical media disposal and backup purge
   ledgers remain with owner operations under Phase 4 controls.

## Commands

Run from the module root (`e:\SENTRY Face Recog`):

```powershell
# Inspect CLI options
.\.venv\Scripts\python.exe scripts/enroll_faces.py --help
.\.venv\Scripts\python.exe scripts/register_face.py --help

# Phase 5: built-in synthetic U001-U007 enrollment demo (mock port)
.\.venv\Scripts\python.exe scripts/enroll_faces.py --mode synthetic --backend-mode mock

# Phase 5: demonstrate withdrawal of a synthetic user
.\.venv\Scripts\python.exe scripts/enroll_faces.py --mode synthetic --backend-mode mock --withdraw U005

# Phase 5: enroll from a synthetic face-private-1 manifest
.\.venv\Scripts\python.exe scripts/enroll_faces.py --mode synthetic --manifest tests/fixtures/dataset_manifest.synthetic.json --backend-mode mock

# Phase 5A: register a new synthetic user (U008) end-to-end
.\.venv\Scripts\python.exe scripts/register_face.py --mode synthetic --user-code U008 --consent-ref synthetic-fixture --backend-mode mock

# Run Phase 5 & 5A unit tests
.\.venv\Scripts\python.exe -m pytest tests/unit/test_enrollment.py tests/unit/test_templates.py tests/unit/test_template_store.py tests/unit/test_registration.py
```

---

## Phase 5A — New-User Face Registration

Phase 5A adds supervised new-user registration on top of Phases 3–5 so a new
user (for example `U008`) can register their face embedding for later entry
recognition without creating user accounts, granting access, or emitting FACE
observation events.

### Components

| File | Responsibility |
|---|---|
| `src/face_recognition/template_store.py` | `LocalProtectedTemplateStore` (AES-256-GCM encrypted `templates/<user_code>/v<N>.enc` + non-biometric `index.json`), implementing `EnrollmentPort` and `TemplatePort` |
| `src/face_recognition/registration.py` | `RegistrationService`, `RegistrationConfig`, `ConsentRegistry` (`InMemoryConsentRegistry`, `FileConsentRegistry`), pose-bin classifier, consistency/duplicate checks, probe verification, and withdrawal |
| `configs/registration.yaml` | Configurable sample counts, pose bins, spacing, timeout, and explicitly marked uncalibrated placeholder thresholds |
| `scripts/register_face.py` | Thin CLI supporting `--mode synthetic` and `--mode webcam` (guided OpenCV window) |
| `tests/unit/test_template_store.py` | AES-256-GCM round trip, wrong-key failure, `staged_demo` vs `active` mode separation, spec mismatch, superseding, and revocation across restart |
| `tests/unit/test_registration.py` | Pose bins, spacing/duplicate-frame rejection, outlier dropping, duplicate-identity flagging, probe verification, cancel/timeout, privacy, and scenarios (T26, T32, U007/V007+V008) |

### Storage and Encryption Rules

* Templates are stored outside any Git repository under `PRIVATE_TEMPLATE_ROOT`:
  * `templates/<user_code>/v<N>.enc` — AES-256-GCM encrypted payload bound via AAD to `(user_code, template_version, model_version, preprocessing_version, dimension)`.
  * `index.json` — non-biometric metadata only (never vectors, images, or keys).
* The 256-bit key is referenced via `TEMPLATE_STORE_KEY_REF` (`env:<VAR>` or `file:<PATH>`) and never committed.
* `staged_demo` templates load only when `demo_mode=True` is explicitly selected; real mode (`demo_mode=False`) accepts only `active` templates with non-null official `user_id` and `face_template_id`.
* Raw frames and aligned crops live in memory only and are discarded immediately after embedding.

### Known Limitation (R10)

* **Liveness and anti-spoofing are not implemented.** Registration relies on a
  supervised session with prompted poses (`frontal`, `left`, `right`, `up`,
  `down`), which is a weak mitigation only and must be documented in evaluation
  and handoff reports.

### Backend API-Change Request Checklist (Pending Owner Approval)

Before connecting a desktop registration UI or real backend template store, open
an API-change request with the backend owner covering:

1. Official `user_id` and `face_template_id` assignment/mapping (never invented by the face service).
2. Template metadata staging, versioned storage, and distribution contract (no raw images or embeddings sent to Flutter apps).
3. Withdrawal and revocation acknowledgment + WebSocket invalidation notice format (`WS-01`).
4. `administrator`-only role scope for registration actions and device-key authentication.
5. Opaque `consent_ref` validation field and retention/deletion policy alignment.
6. Payload size limits and encryption-at-rest / TLS transport rules.
