# Notes from Lei:
prepare_dataset.py:
+ Needs the following files:
    - datasets/backup (optional)
    - datasets/raw-data [photo folder]
    - datasets/photo_metadata.private.json
    - datasets/session_split_plan.private.json

+ Results:
    - datasets/raw-neutral [photo folder with random ids]
    - datasets/dataset_manifest.private.json [metadata of photo files]

+ Running:
    - Run: python scripts/prepare_dataset.py
    - Wait until terminal is clear


validate_dataset.py:
+ Needs the following files:
    - datasets/raw-neutral [result from prepare_dataset.py]
    - datasets/dataset_manifest.private.json
    - configs/cameras.yaml

+ Results:
    - Validation confirmation in terminal

+ Running:
    - Run: python scripts/validate_dataset.py
    - Wait for result in terminal


summarize_dataset.py:
+ Needs the following files:
    - datasets/raw-neutral [result from prepare_dataset.py]
    - datasets/dataset_manifest.private.json

+ Results:
    - datasets/dataset_summary.json
    - Summarized dataset info in terminal

+ Running:
    - Run: python scripts/summarize_dataset.py
    - Wait for result in terminal