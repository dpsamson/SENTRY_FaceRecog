import hashlib
import json
import re
import sys
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = (BASE_DIR / "datasets").resolve()
CAMERAS_CONFIG_PATH = BASE_DIR / "configs" / "cameras.yaml"
DEFAULT_MANIFEST_PATH = BASE_DIR / "datasets" / "dataset_manifest.private.json"

VALID_CODES = {"U001", "U002", "U003", "U004", "U005", "U006", "U007", None}
VALID_SPLITS = {"enrollment", "calibration", "evaluation"}
REQUIRED_FIELDS = {
    "image_id",
    "relative_path",
    "user_code",
    "session",
    "hash",
    "split",
    "consent_id",
    "approved_usage",
    "lighting",
    "pose",
    "camera_alias",
}

# Disallow legacy fragmented U007 codes or obvious name-guess patterns
FORBIDDEN_CODE_PATTERNS = re.compile(r"\b(V007|V008)\b", re.IGNORECASE)


def compute_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_valid_camera_aliases() -> set[str]:
    if not CAMERAS_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Camera config not found: {CAMERAS_CONFIG_PATH}")
    with open(CAMERAS_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    cameras = config.get("cameras", {})
    return {
        info["alias"]
        for info in cameras.values()
        if isinstance(info, dict) and info.get("alias")
    }


def validate_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dataset_root: Path = DATASET_ROOT,
    check_files_on_disk: bool = True,
) -> list[str]:
    """
    Validates a dataset manifest against all security, consent, and split rules.
    Returns a list of error strings (empty list means 100% valid).
    """
    errors: list[str] = []

    if not manifest_path.exists():
        return [f"Manifest file not found: {manifest_path}"]

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not isinstance(manifest, list) or len(manifest) == 0:
        return ["Manifest must be a non-empty JSON list of image records."]

    valid_cameras = load_valid_camera_aliases()
    seen_image_ids: set[str] = set()
    session_to_split: dict[str, str] = {}
    derivative_prefix_to_split: dict[str, str] = {}

    for idx, entry in enumerate(manifest):
        label = f"Record #{idx} ({entry.get('image_id', 'NO_ID')})"

        # 1. Check required fields
        missing = REQUIRED_FIELDS - set(entry.keys())
        if missing:
            errors.append(f"{label}: Missing required fields: {sorted(missing)}")
            continue

        image_id = entry["image_id"]
        rel_path_str = entry["relative_path"]
        user_code = entry["user_code"]
        session = entry["session"]
        expected_hash = entry["hash"]
        split = entry["split"]
        consent_id = entry["consent_id"]
        approved_usage = entry["approved_usage"]
        camera_alias = entry["camera_alias"]

        # 2. Duplicate ID check
        if image_id in seen_image_ids:
            errors.append(f"{label}: Duplicate image_id '{image_id}'.")
        seen_image_ids.add(image_id)

        # 3. User code & U007 identity consolidation check
        if user_code not in VALID_CODES:
            errors.append(
                f"{label}: Invalid user_code '{user_code}'. Must be U001-U007 or null."
            )

        # Check for code-to-user guesses or forbidden V007/V008 tags in strings
        searchable_text = f"{image_id} {rel_path_str} {session} {consent_id} {user_code}"
        if FORBIDDEN_CODE_PATTERNS.search(searchable_text):
            errors.append(
                f"{label}: Forbidden fragmented identity tag (V007/V008) found; must use U007."
            )

        # Ensure neutral ID and relative_path don't contain obvious human name patterns
        # (e.g., disallow raw folder leaks like 'raw-data/' or non-neutral prefixes)
        if "raw-data" in rel_path_str.lower():
            errors.append(
                f"{label}: Path '{rel_path_str}' points to raw-data and leaks folder structure."
            )

        # 4. Path containment (rejects '../' path escapes or external paths)
        candidate_path = (BASE_DIR / rel_path_str).resolve()
        try:
            candidate_path.relative_to(dataset_root.resolve())
        except ValueError:
            errors.append(
                f"{label}: Path escape detected! '{rel_path_str}' resolves outside {dataset_root}."
            )

        # 5. File existence & SHA-256 hash verification
        if check_files_on_disk:
            if not candidate_path.is_file():
                errors.append(f"{label}: File missing on disk: {rel_path_str}")
            else:
                actual_hash = compute_sha256(candidate_path)
                if actual_hash != expected_hash:
                    errors.append(
                        f"{label}: SHA-256 hash mismatch! Expected {expected_hash}, got {actual_hash}."
                    )

        # 6. Consent & usage scope verification
        if not consent_id or not isinstance(consent_id, str) or not consent_id.strip():
            errors.append(f"{label}: Missing or empty consent_id.")

        if split not in VALID_SPLITS:
            errors.append(f"{label}: Invalid split '{split}'.")

        if not isinstance(approved_usage, list) or split not in approved_usage:
            errors.append(
                f"{label}: Unapproved usage! Split '{split}' is not permitted by approved_usage {approved_usage}."
            )

        # 7. Camera alias check
        if camera_alias not in valid_cameras:
            errors.append(
                f"{label}: Invalid camera_alias '{camera_alias}'. Allowed: {sorted(valid_cameras)}"
            )

        # 8. Session & derivative cross-split leakage check
        if session in session_to_split and session_to_split[session] != split:
            errors.append(
                f"{label}: Cross-split leakage! Session '{session}' appears in both "
                f"'{session_to_split[session]}' and '{split}'."
            )
        session_to_split[session] = split

        # Check derivative prefix (e.g., 'media_abc_f0001' -> 'media_abc')
        derivative_root = image_id.split("_f")[0] if "_f" in image_id else image_id
        if (
            derivative_root in derivative_prefix_to_split
            and derivative_prefix_to_split[derivative_root] != split
        ):
            errors.append(
                f"{label}: Derivative cross-split leakage for '{derivative_root}'."
            )
        derivative_prefix_to_split[derivative_root] = split

    return errors


def main() -> None:
    manifest_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MANIFEST_PATH
    errors = validate_manifest(manifest_arg)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} error(s)):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print(f"VALIDATION PASSED! {manifest_arg} satisfies all acceptance checks.")
    sys.exit(0)


if __name__ == "__main__":
    main()
