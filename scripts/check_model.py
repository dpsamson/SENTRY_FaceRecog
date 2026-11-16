"""Smoke-test the real embedder. Needs MODEL_PATH and model.sha256 set. Uses no participant data
unless you pass --image (an ALREADY ALIGNED 112x112 face you are allowed to use)."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from face_recognition.arcface_onnx import ModelLoadError, create_embedder
from face_recognition.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "entry.example.yaml"))
    ap.add_argument("--image", help="aligned 112x112 face image (optional, must be permitted data)")
    args = ap.parse_args()
    try:
        emb = create_embedder(load_config(args.config), os.environ.get("MODEL_PATH"))
    except ModelLoadError as exc:
        print(f"MODEL ERROR: {exc}", file=sys.stderr)
        return 1
    spec = emb.spec
    print(f"loaded {spec.model_version}: dim={spec.dim}, preprocessing={spec.preprocessing_version}")

    rng = np.random.default_rng(0)
    synthetic = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
    v = emb.embed(synthetic).vector
    print(f"synthetic input -> norm={np.linalg.norm(v):.4f}, finite={bool(np.isfinite(v).all())}")

    if args.image:
        import cv2
        img = cv2.imread(args.image)
        if img is None:
            print("MODEL ERROR: could not read image", file=sys.stderr)
            return 1
        a = emb.embed(img).vector
        b = emb.embed(np.ascontiguousarray(img[:, ::-1])).vector
        print(f"cosine(image, mirrored image) = {float(np.dot(a, b)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
