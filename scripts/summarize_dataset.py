import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = BASE_DIR / "datasets" / "dataset_manifest.private.json"
SUMMARY_OUTPUT_PATH = BASE_DIR / "datasets" / "dataset_summary.json"


def build_summary() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    summary = {
        "total_images": len(manifest),
        "by_split": dict(sorted(Counter(r["split"] for r in manifest).items())),
        "by_user_code": dict(
            sorted(Counter(r["user_code"] or "unregistered" for r in manifest).items())
        ),
        "by_pose": dict(sorted(Counter(r["pose"] for r in manifest).items())),
        "by_lighting": dict(sorted(Counter(r["lighting"] for r in manifest).items())),
        "by_camera_alias": dict(
            sorted(Counter(r["camera_alias"] for r in manifest).items())
        ),
        "unique_sessions": len({r["session"] for r in manifest}),
    }

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Dataset Summary ({summary['total_images']} total images | {summary['unique_sessions']} sessions) ===")
    for section, title in [
        ("by_split", "Splits"),
        ("by_user_code", "User Codes"),
        ("by_pose", "Poses"),
        ("by_lighting", "Lighting"),
        ("by_camera_alias", "Cameras"),
    ]:
        print(f"\n{title}:")
        for key, count in summary[section].items():
            pct = (count / summary["total_images"] * 100) if summary["total_images"] else 0
            print(f"  - {key:<18} {count:>4} ({pct:5.1f}%)")
    print(f"\nSaved JSON to: {SUMMARY_OUTPUT_PATH}\n")

    return summary


if __name__ == "__main__":
    build_summary()
