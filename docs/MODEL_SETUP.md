# Real embedding model setup (InsightFace buffalo_l)

**License:** the code is MIT, but the pretrained weights are **non-commercial research only**.
Keep this noted in `models/manifest.example.json`. If SENTRY could be deployed beyond a class
project, switch to a permissively licensed model (the `Embedder` interface makes this a small change).

## Steps (Windows PowerShell, from the module folder)

1. Install the runtime:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```

2. Get the `buffalo_l` pack from the InsightFace model zoo / GitHub releases and unzip it
   **outside the repo**, e.g. `E:\private_models\buffalo_l\`. We need only `w600k_r50.onnx`.
   Never put weights in Git (`.gitignore` blocks `*.onnx`).

3. Compute and record the checksum:

   ```powershell
   .\.venv\Scripts\python.exe scripts\model_checksum.py E:\private_models\buffalo_l\w600k_r50.onnx
   ```

   Paste the output into `sha256:` in `configs/model.yaml` (and the manifest). The loader refuses
   to run if the checksum is missing or wrong.

4. Point the module at the file and smoke test:

   ```powershell
   $env:MODEL_PATH = "E:\private_models\buffalo_l\w600k_r50.onnx"
   .\.venv\Scripts\python.exe scripts\check_model.py
   ```

   Expected: `loaded buffalo_l-w600k_r50-1: dim=512 ...` and a norm of about 1.0.

## Input contract (for Benedict's alignment)

The embedder takes one **aligned 112x112 BGR uint8** face. It converts BGR to RGB and applies
`(x - 127.5) / 127.5`. The 5-point landmark template for alignment is in
`configs/preprocessing.yaml` (`landmark_template_112`).

## Notes
- Tests that use the real ONNX path build a tiny fake model, so no weights are needed in CI.
- `--image` in `check_model.py` is for an aligned face you are permitted to use. Never use participant
  images before consent is signed.

---

# Face Detector Setup (YOLOv11-Face ONNX)

**License:** Ultralytics YOLOv11 is **AGPL-3.0**. Keep `.pt` and `.onnx` weights **outside Git** (`.gitignore` blocks `*.pt` and `*.onnx`).

## Option A: Export pretrained or fine-tuned `yolov11n-face.pt` to ONNX

```powershell
# In a training/export environment with ultralytics installed:
yolo export model=E:\models\yolov11\yolov11n-face.pt format=onnx imgsz=640 simplify=True
```

*(If you fine-tune on your consented campus dataset first: `yolo detect train model=yolov11n-face.pt data=dataset.yaml epochs=50 imgsz=640`, then export `runs/detect/train/weights/best.pt` to `best.onnx`.)*

## Configure in SENTRY

1. Compute the SHA-256 checksum of your `.onnx` file:
   ```powershell
   .\.venv\Scripts\python.exe scripts\model_checksum.py E:\models\yolov11\yolov11n-face.onnx
   ```
2. Paste the hash into `detection.weights_sha256:` in `configs/preprocessing.yaml` (with `detector: yolov11`).
3. Point `.env` at the file (and optionally set `LANDMARK_MODEL_PATH` to `face_detection_yunet_2023mar.onnx` if your YOLOv11 `.onnx` is box-only `[1, 5, N]` and you want exact 5-point landmark alignment):
   ```dotenv
   MODEL_PATH=E:\models\buffalo_l\w600k_r50.onnx
   DETECTOR_MODEL_PATH=E:\models\yolov11\yolov11n-face.onnx
   LANDMARK_MODEL_PATH=E:\models\yunet\face_detection_yunet_2023mar.onnx
   ```
