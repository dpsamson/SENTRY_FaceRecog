# SENTRY Facial Recognition Module — Work & Skills Summary

> **Project:** SENTRY (Smart Entry, Navigation, Tracking, Recognition, and Yard Management)  
> **Role:** Facial Recognition AI & Systems Lead (`feat/yolov11-arcface`)  
> **Scope:** End-to-end design, fine-tuning, backend/hardware integration, web tooling, privacy engineering, real-data evaluation, and deployment packaging for SENTRY's **evidence-only** campus vehicle-entry facial recognition service.

---

## 1. Key Measurable Results

* **Classroom Real-Data Pilot (`6` enrolled + `3` unknown participants, `140` real probes, `84` genuine / `648` impostor trials):**
  * **ROC AUC:** **`0.9982`** (`99.82%`)
  * **False Accept Rate (FAR):** **`0.0%`** across all `648` impostor trials (`0` wrong-user accepts, `0` unknown false accepts at deployed `0.65` threshold)
  * **Eyeglasses Compatibility:** **`100.0%`** recognition accuracy (`10/10`) with **`0.0%`** false mask-rejection rate (`0/119` unmasked, `0/10` glasses)
  * **Real CPU Latency (No GPU):** **`185.1 ms` median (`p50`)**, **`230.4 ms` `p95`** — >13× faster than the `3,000 ms` gate receipt window
* **Cross-Day Held-Out Benchmark (`226` unseen real frames across separate days):** **`0.993` ROC AUC**, **`0.0%` FAR** (`282` impostor trials)
* **Automated Software Verification:** **`345` automated tests passing** (`pytest`: unit, Backend Contract `1.2.1`, Hikvision ISAPI/RTSP, LAN Registration API, Demo & Evaluation webapps)
* **Portable Deployment Package:** Self-contained `166.2 MB` CPU-only runtime zip with SHA-256–verified ONNX weights and zero PyTorch/CUDA runtime dependencies

---

## 2. Summary of Engineering Work Delivered

### A. End-to-End Computer Vision & Biometric Pipeline (`src/face_recognition/`)
* Replaced the legacy YuNet baseline with a pure **ONNX Runtime CPU** stack: **Fine-tuned `YOLOv11-face`** (detection) → **`InsightFace 2d106det`** (5-point facial landmarks) → **5-Point Umeyama Similarity Transform** (`112×112` alignment) → **`ArcFace w600k_r50`** (`512-D` L2-normalized embeddings) → **Open-Set Multi-Exemplar Cosine Similarity** matching (`mean + up to 5 pose exemplars`, dual thresholds + runner-up margin).
* Curated and hash-deduplicated **`428` real captured frames** across 3 days using a strict **session-disjoint train/validation split**, fine-tuned `YOLOv11n-face` on GPU (Colab T4), and exported SHA-256–verified FP32 ONNX weights.
* Built production-grade quality gating before embedding (early exit to save CPU):
  * **Closest-face auto-selection** (largest bounding-box area `w × h`) to ignore background bystanders during registration and gate entry.
  * **Live lighting quality classifier** (`good`, `low_light`, `too_dark`, `too_bright` / glare clipping).
  * **Pose & roll handling** (`±40°` head roll auto-straightened by Umeyama alignment; tuned 7-angle free-order capture at `24 fps`, `5–10` frames/angle).
  * **Lower-face covering (mask) gate (`face_covered`):** `< 0.5 ms` canonical-crop heuristic comparing forehead/temple skin (above eyeglasses) against nose-tip/mouth skin (below eyeglasses) via YCrCb/HSV + CIE Lab shift — catches `94.9–100%` of masks while allowing normal eyeglasses (`0%` false positives).

### B. Hardware & Cross-Team Integration
* **Hikvision IP Camera Integration (`hikvision.py`):** Implemented on-demand **ISAPI HTTP Snapshots** (Digest/Basic auth, zero idle CPU/bandwidth, zero RTSP buffer lag) plus a threaded **RTSP TCP** always-latest-frame fallback with auto-reconnect.
* **SENTRY Backend Contract `1.2.1` (`backend_v1.py`, `run_backend_worker.py`):** Built the polling gate worker (`GET /api/v1/face-service/work`, `POST /api/v1/lanes/events`, `60 s` device heartbeats) enforcing strict non-biometric `R4FaceObservation` payloads (`attempt_id`, enrollment `template_id` as `subject_ref`, numeric cosine score on `MATCH`, `null` on `NO_MATCH`/`MULTIPLE`) and loopback proxy bypass.
* **LAN Registration HTTP API (`registration_api.py`, `run_registration_api.py` on `:8767`):** Created a Bearer-authenticated REST API enabling the Flutter Desktop App to run both **live 7-angle webcam registration** and **admin multi-angle photo upload**, strictly fail-closed with SENTRY Backend enrollment lifecycle sync.

### C. Web Applications & Paper Evaluation Tooling
* **Hybrid Demo Webapp (`demo_webapp/` on `:8765`):** Built a zero-build **React 18 + HTM** single-page interface with a 4-step registration wizard, dynamic camera selector, live bounding-box/lighting/mask overlays, resource-saving motion auto-pause, and gallery withdrawal.
* **Real-Data Evaluation Studio (`eval_webapp/` on `:8768`):** Built a standalone, isolated classroom evaluation app featuring 1-click auto-capture test bursts, AES-256-GCM encrypted temporary probe storage, **automatic live 1-to-N gallery re-scoring** as each participant joins, live SVG previews, client-side **2× high-res PNG** rendering, sanitized `outputs/paper_eval/` export (`.svg`, `.png`, `.json`, 5 `.csv` tables), and **1-click RA 10173 biometric purge**.

### D. Privacy, Security & RA 10173 Compliance
* Enforced **privacy-by-design** under the Philippine Data Privacy Act (**RA 10173**): raw camera frames discarded from RAM immediately after embedding; local templates encrypted at rest with **AES-256-GCM** strictly outside Git; zero images or embeddings transmitted to the Backend; fail-closed consent enforcement; and **`T32` Withdrawal** (permanent `.enc` deletion + non-biometric revocation log).
* Produced formal privacy & governance deliverables: Data Privacy Information Notice PDF, Withdrawal Request Form recommendations, and Admin Settings boundaries (honestly documenting `R10` no-liveness limitation).

### E. Cross-Team Handoffs & Technical Documentation
* Authored structured handoff specs and study materials for all collaborating teams: **Backend** (`BACKEND_HANDOFF_UPDATE.md`), **Desktop / Frontend** (`DESKTOP_REGISTRATION_API.md`, `FRONTEND_REGISTRATION_MECHANICS.md`, `FACE_ADMIN_SETTINGS_HANDOFF.md`), **Data Privacy** (`SENTRY_Data_Privacy_Information.pdf`, `WITHDRAWAL_FORM_RECOMMENDATIONS.md`), **Paper Team** (`SENTRY_Face_Recog_Paper_Team_Handoff.pdf`), and **Defense Team** (`SENTRY_Facial_Recognition_Reviewer.pdf`).

---

## 3. Technical Skills & Tools Used

| Category | Skills, Frameworks & Concepts Applied |
| :--- | :--- |
| **AI / Computer Vision** | `YOLOv11-face` fine-tuning, `ArcFace (w600k_r50)`, `InsightFace (2d106det)`, `ONNX Runtime` (CPU inference optimization), `OpenCV`, `NumPy`, 5-point Umeyama alignment, open-set 1:N biometric matching, Cosine Similarity, ROC/AUC & FAR/FRR evaluation, YCrCb/HSV & CIE Lab occlusion heuristics, session-disjoint dataset curation |
| **Backend & Systems** | `Python 3.11`, REST HTTP APIs (`ThreadingHTTPServer`, `urllib`), Contract-Driven Integration (`Contract 1.2.1`), fail-closed state machines, multi-threading, `PyYAML`, `jsonschema`, `.env` & portable path management, Windows networking/proxy debugging |
| **Hardware / Edge Integration** | Hikvision IP Cameras (`ISAPI` HTTP Digest/Basic Auth snapshots & `RTSP` TCP video streams), WebRTC local/USB webcam capture, CPU latency profiling (`p50`/`p95`) |
| **Frontend & Data Visualization** | `React 18`, `HTM`, JavaScript (ES6+), HTML5 `<canvas>` real-time overlays & client-side SVG-to-PNG export, custom zero-dependency SVG charting, responsive UI/UX decluttering, HTML-to-PDF rendering |
| **Security & Data Privacy** | `AES-256-GCM` authenticated encryption (`cryptography`), `SHA-256` model weight integrity verification, Bearer/Device-Key authentication (`hmac.compare_digest`), secret redaction, **RA 10173** biometric data minimization & revocation (`T32`) |
| **Testing & Engineering Practices** | `pytest` (`345` unit, contract, HTTP & hardware tests), dependency injection / ports-and-adapters architecture, `Git` feature branching, Python packaging (`pyproject.toml`, `requirements.lock`), runtime deployment bundling, cross-team technical documentation |

---

## 4. Resume / Portfolio Bullet Points (Ready to Copy)

* **Engineered an end-to-end CPU-only facial recognition service** (`Fine-tuned YOLOv11-face` + `InsightFace 2d106det` + `ArcFace w600k_r50` on ONNX Runtime) for campus vehicle-entry verification, achieving **`0.9982` ROC AUC**, **`0.0%` FAR** across `648` impostor trials, and **`185.1 ms` median CPU latency** with zero GPU required.
* **Designed real-world biometric quality & safety gates**, including closest-face bystander filtering, live lighting warnings, `±40°` Umeyama roll alignment, and a `< 0.5 ms` lower-face covering (mask) detector that rejects masks while maintaining **`100%` accuracy on eyeglasses**.
* **Integrated edge camera hardware & cross-team APIs**, building on-demand Hikvision ISAPI/RTSP capture, a fail-closed LAN Registration HTTP API (`:8767`) for the Flutter Desktop app, and a Contract `1.2.1` Backend worker with `345` passing `pytest` unit and contract tests.
* **Implemented RA 10173 privacy-by-design & evaluation tooling**, encrypting local templates with **AES-256-GCM** outside Git with instant `T32` revocation, and building a React-based **Real-Data Evaluation Studio** that live-scores 1-to-N trials and exports sanitized SVG/PNG charts and CSV tables.
