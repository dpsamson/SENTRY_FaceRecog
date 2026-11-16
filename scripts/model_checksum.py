"""Print the SHA-256 of a model file so it can be recorded in configs/model.yaml."""
import sys
from pathlib import Path

from face_recognition.arcface_onnx import file_sha256

if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        print("usage: python scripts/model_checksum.py <path to model file>", file=sys.stderr)
        raise SystemExit(1)
    print(file_sha256(sys.argv[1]))
