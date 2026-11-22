from pathlib import Path
from scripts.validate_dataset import validate_manifest

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

FIXTURE_FILES = [
    "bad_path_escape.json",
    "bad_duplicate_id.json",
    "bad_unapproved_usage.json",
    "bad_split_leakage.json",
    "bad_u007_split.json",
]

def test_bad_fixtures_are_rejected():
    for filename in FIXTURE_FILES:
        errors = validate_manifest(FIXTURES_DIR / filename, check_files_on_disk=False)
        assert len(errors) > 0, f"Expected errors for {filename}, but got none!"
        print(f"[PASS] {filename} rejected -> {errors[0]}")

if __name__ == "__main__":
    test_bad_fixtures_are_rejected()
    print("\nAll 5 fixture checks passed!")
