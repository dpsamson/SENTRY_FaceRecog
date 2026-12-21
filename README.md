# SENTRY Facial Recognition Service

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-005CED)
![Models](https://img.shields.io/badge/Models-YOLOv11--face%20%2B%202d106det%20%2B%20ArcFace-16a34a)
![Tests](https://img.shields.io/badge/Tests-345%20Passing-22c55e?logo=pytest&logoColor=white)
![Privacy](https://img.shields.io/badge/Privacy-AES--256--GCM%20%7C%20RA%2010173-7c3aed)
![License](https://img.shields.io/badge/Code%20License-MIT-blue)

An **evidence-only, CPU-native facial recognition service** built for **SENTRY** (*Smart Entry, Navigation, Tracking, Recognition, and Yard Management*) — a campus vehicle-entry security platform.

The service runs **fine-tuned YOLOv11-face + InsightFace `2d106det` + ArcFace (`w600k_r50`)** entirely on standard **x86-64 CPUs via ONNX Runtime** (no GPU or PyTorch at runtime), encrypts biometric templates locally with **AES-256-GCM** outside Git, and emits strictly **non-biometric candidate observations** (`MATCH`, `NO_MATCH`, `MULTIPLE`) to the central SENTRY FastAPI Backend over **Contract `1.2.1`**. It never opens gates, never stores raw photos on disk, and never transmits images or embeddings over the network.

---

## Verified Real-Data Performance

Evaluated on real captured frames using the deployed policy (`accept = 0.65`, `reject = 0.45`, `runner_up_margin = 0.08`) on a standard Intel laptop CPU (zero GPU, zero synthetic vectors):

| Metric | Classroom Pilot (`6` Enrolled + `3` Unknown, `140` Probes) | Cross-Day Held-Out (`226` Probes) |
| :--- | :---: | :---: |
| **Pairwise ROC AUC** | **`0.9982`** (`84` genuine / `648` impostor trials) | **`0.9930`** (`100` genuine / `282` impostor trials) |
| **False Accept Rate (FAR @ `0.65`)** | **`0.0%`** (`0` wrong-user / `0` unknown false accepts) | **`0.0%`** (`0` wrong-user / `0` unknown false accepts) |
| **Eyeglasses Recognition & Gate** | **`100.0%`** match accuracy (`10/10`), **`0.0%`** false mask reject | — |
| **CPU Median Latency (`p50`)** | **`185.1 ms`** (`p95 = 230.4 ms` — fits `3,000 ms` gate window) | **`246.1 ms`** (`p95 = 341.2 ms`) |
| **Automated Test Suite** | **`345` passing** (`pytest`: unit, Contract `1.2.1`, Hikvision, APIs) | — |

### Evaluation Charts (100% Real Data, Anonymized)

| Open-Set 1:N Identification Breakdown | Pairwise ROC Curve (`AUC = 0.9982`) |
| :---: | :---: |
| ![Open-Set Breakdown](docs/assets/open_set_breakdown.svg) | ![ROC Curve](docs/assets/roc_curve.svg) |

| FAR & FRR vs. Cosine Similarity Threshold | Real CPU Stage Latency (`p50` & `p95` ms) |
| :---: | :---: |
| ![FAR FRR vs Threshold](docs/assets/far_frr_vs_threshold.svg) | ![CPU Stage Latency](docs/assets/stage_latency.svg) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Gate["Gate Entry Verification (Entry Lane)"]
        HIK["Hikvision IP Cam\n(ISAPI Snapshot / RTSP)"] --> DET["1. YOLOv11-face\n(Closest Face w×h)"]
    end

    subgraph ICT["ICT Office Registration (:8767 LAN API)"]
        APP["Flutter Desktop App\n(Webcam / Photo Upload)"] --> DET
    end

    DET --> QG["2. 2d106det Landmarks\n+ Quality / Mask Gate"]
    QG --> ALN["3. 5-Pt Umeyama\nAlign (112×112)"]
    ALN --> EMB["4. ArcFace w600k_r50\n(512-D L2 Vector)"]
    EMB --> MAT["5. Multi-Exemplar\nCosine Matcher"]
    STORE[("AES-256-GCM\nLocal Templates\n(Outside Git)")] <--> MAT
    MAT -->|"Non-biometric JSON\n(Contract 1.2.1)"| BE["SENTRY FastAPI Backend\n(Correlates ALPR/RFID)"]
```

---

## Key Engineering Features

* **Pure ONNX Runtime CPU Stack:** Fine-tuned `YOLOv11n-face` (`[1, 3, 640, 640] → [1, 5, 8400]`, trained with a strict day-disjoint split across `428` deduplicated real frames), InsightFace `2d106det` 5-point landmarks, deterministic 5-point Umeyama alignment, and `ArcFace w600k_r50` (`512-D` L2-normalized embeddings) with SHA-256 startup verification.
* **Lower-Face Covering (Mask) Gate Allowing Eyeglasses (`< 0.5 ms`):** Compares unobstructed forehead/temple skin (strictly above eyeglasses) against the nose-tip & mouth region (strictly below eyeglasses) via YCrCb/HSV skin ratio and CIE Lab color shift — rejects surgical/cloth/KN95 masks while permitting normal eyeglasses (`0%` false positives in testing).
* **Bystander & Lighting Resilience:** Closest-face selection (`max(width × height)`) isolates the active subject from background passersby; live exposure/glare warnings (`good`, `low_light`, `too_dark`, `too_bright`); `±40°` head-roll straightening; free-order 7-angle registration at `24 fps`.
* **Hikvision IP Camera Integration (`src/face_recognition/hikvision.py`):** Supports on-demand **ISAPI HTTP Snapshots** (Digest/Basic Auth, zero idle CPU/bandwidth, zero RTSP lag) with a threaded **RTSP TCP** always-latest-frame fallback.
* **Cross-Team Integration Interfaces:**
  * **Gate Worker (`scripts/run_backend_worker.py`):** Polls `GET /api/v1/face-service/work`, posts `R4FaceObservation` to `POST /api/v1/lanes/events`, and emits `60 s` device heartbeats (Contract `1.2.1`).
  * **LAN Registration API (`scripts/run_registration_api.py`, port `8767`):** Fail-closed Bearer-authenticated REST API supporting both live webcam capture and admin multi-angle photo uploads for the Flutter Desktop App.
* **Interactive Web Tooling (React 18 + HTM, Zero Build Step):**
  * **Hybrid Demo Webapp (`scripts/run_demo_webapp.py`, port `8765`):** Guided 4-step registration wizard, live recognition with motion-based CPU auto-pause, and gallery withdrawal.
  * **Real-Data Evaluation Studio (`scripts/run_eval_webapp.py`, port `8768`):** Isolated classroom benchmark tool with 1-click test bursts, AES-256-GCM encrypted temporary probe storage, automatic live 1-to-N gallery re-scoring, SVG + 2× PNG + CSV/JSON paper export, and 1-click RA 10173 biometric purging.

---

## 60-Second Quick Start (Zero Weights Required)

Clone the repository and run the full `345`-test suite or launch the Demo Webapp in synthetic mode immediately — no GPU, camera, or ONNX weights needed:

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .

# 2. Run all 345 unit, contract, API, and hardware mock tests
.\.venv\Scripts\python.exe -m pytest -q tests

# 3. Launch the interactive Demo Webapp (Synthetic mode works out of the box)
.\.venv\Scripts\python.exe scripts\run_demo_webapp.py --port 8765
```

### Running with Live ONNX Models & Hardware

1. Place the 3 ONNX weights (`yolov11n-face-finetuned.onnx`, `buffalo_l/2d106det.onnx`, `buffalo_l/w600k_r50.onnx`) under `models/` (gitignored; SHA-256 verified at startup — see [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md)).
2. Copy `.env.example` to `.env` and fill in your local camera/backend credentials.
3. Run the service you need:

```powershell
# Gate Entry Worker (Hikvision ISAPI/RTSP + SENTRY Backend Contract 1.2.1)
.\.venv\Scripts\python.exe scripts\run_backend_worker.py

# LAN Registration HTTP API for Flutter Desktop App (port 8767)
.\.venv\Scripts\python.exe scripts\run_registration_api.py

# Standalone Real-Data Evaluation Studio for paper charts (port 8768)
.\.venv\Scripts\python.exe scripts\run_eval_webapp.py
```

---

## Privacy, Security (RA 10173) & Honest Limitations

* **Privacy-by-Design (Philippine Data Privacy Act — RA 10173):**
  * Informed consent (`consent_ref`) is verified fail-closed before every enrollment.
  * Raw camera frames exist strictly in volatile memory (RAM) and are discarded immediately after generating the `512-D` embedding.
  * Templates are encrypted at rest with **AES-256-GCM** in a private local directory outside Git (`PRIVATE_TEMPLATE_ROOT`).
  * **`T32` Withdrawal:** Permanently deletes encrypted `.enc` template files, invalidates the live matcher immediately, and retains only a non-biometric revocation audit record.
* **Known Limitations (Documented Proactively):**
  1. **No Liveness / Anti-Spoofing (`R10`):** Presentation attack detection (printed photos / screen replays) is not implemented; supervised multi-angle registration is a procedural mitigation only.
  2. **Uncalibrated Placeholder Thresholds (`0.65 / 0.45`):** Current thresholds remain conservative uncalibrated placeholders (`thresholds_calibrated: false`) favoring `0.0%` FAR; formal threshold freezing requires a larger multi-day outdoor gate calibration cohort.
  3. **Heuristic Face-Covering Gate:** Lightweight CPU skin/color discontinuity check may be bypassed by skin-toned masks or extreme colored ambient light.
  4. **Pretrained Weights License:** Source code in this repository is MIT-licensed, while InsightFace `w600k_r50.onnx` weights (excluded from Git) are licensed for **non-commercial research only**.

---

## Documentation Index

* [docs/PROJECT_CONTRIBUTION_AND_SKILLS_SUMMARY.md](docs/PROJECT_CONTRIBUTION_AND_SKILLS_SUMMARY.md) — Engineering summary, verified metrics, and technical stack
* [docs/RECOGNITION_PIPELINE.md](docs/RECOGNITION_PIPELINE.md) — Gate pipeline invariants, timing, and camera handling
* [docs/ENROLLMENT_WORKFLOW.md](docs/ENROLLMENT_WORKFLOW.md) — Supervised 7-angle registration, encryption, and `T32` withdrawal
* [docs/DESKTOP_REGISTRATION_API.md](docs/DESKTOP_REGISTRATION_API.md) — LAN Registration HTTP API (`:8767`) specification
* [docs/FRONTEND_REGISTRATION_MECHANICS.md](docs/FRONTEND_REGISTRATION_MECHANICS.md) — UX mechanics, live lighting/mask hints, and overlay guide
* [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md) — SENTRY Backend Contract `1.2.1` wire schemas and heartbeats
* [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md) — ONNX model setup, checksums, and licensing
* [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) — Automated test suite guide and coverage overview
