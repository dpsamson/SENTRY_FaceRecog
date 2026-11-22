import cv2
import hashlib
import json
import random
import shutil
import uuid
import yaml
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "datasets" / "raw-data"
NEUTRAL_OUTPUT_DIR = BASE_DIR / "datasets" / "raw-neutral"

CAMERAS_CONFIG_PATH = BASE_DIR / "configs" / "cameras.yaml"
PHOTO_META_PATH = BASE_DIR / "datasets" / "photo_metadata.private.json"
SPLIT_PLAN_PATH = BASE_DIR / "datasets" / "session_split_plan.private.json"
MANIFEST_OUTPUT_PATH = BASE_DIR / "datasets" / "dataset_manifest.private.json"

VALID_CODES = {"U001", "U002", "U003", "U004", "U005", "U006", "U007", None}
VALID_SPLITS = {"enrollment", "calibration", "evaluation"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

BLUR_THRESHOLD = 15.0
DARK_THRESHOLD = 40.0
NEAR_DUP_THRESHOLD = 4  # Max bit differences (out of 64) to count as a near-duplicate

# Load OpenCV face detectors (frontal, profile, and alt2 for angled/tilted faces)
CV2_DATA_DIR = Path(cv2.__file__).resolve().parent / "data"
FRONTAL_CASCADE = cv2.CascadeClassifier(
    str(CV2_DATA_DIR / "haarcascade_frontalface_default.xml")
)
PROFILE_CASCADE = cv2.CascadeClassifier(
    str(CV2_DATA_DIR / "haarcascade_profileface.xml")
)
ALT_FACE_CASCADE = cv2.CascadeClassifier(
    str(CV2_DATA_DIR / "haarcascade_frontalface_alt2.xml")
)
EYE_CASCADE = cv2.CascadeClassifier(
    str(CV2_DATA_DIR / "haarcascade_eye.xml")
)


def compute_sha256(file_path: Path) -> str:
    """Computes the SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_dhash(image_path: Path) -> int:
    """Computes a 64-bit perceptual difference hash (dHash) using OpenCV."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum(1 << i for i, val in enumerate(diff.flatten()) if val)


def hamming_distance(hash1: int, hash2: int) -> int:
    """Counts how many bits differ between two 64-bit hashes."""
    return (hash1 ^ hash2).bit_count()


def get_person_folder(file_path: Path) -> str:
    """Finds the top-level person folder inside raw-data."""
    relative_parts = file_path.relative_to(RAW_DATA_DIR).parts
    if len(relative_parts) < 2:
        raise ValueError(f"File {file_path} must be inside a person subfolder.")
    return relative_parts[0]


def load_valid_camera_aliases() -> set[str]:
    """Reads valid camera alias strings from configs/cameras.yaml."""
    if not CAMERAS_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Camera config not found: {CAMERAS_CONFIG_PATH}")

    with open(CAMERAS_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    cameras = config.get("cameras", {})
    aliases = {
        info["alias"]
        for info in cameras.values()
        if isinstance(info, dict) and info.get("alias")
    }
    if not aliases:
        raise ValueError("No camera aliases found in configs/cameras.yaml")
    return aliases


def inspect_photo(image_path: Path) -> tuple[bool, str]:
    img = cv2.imread(str(image_path))
    if img is None:
        return False, "unreadable"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Darkness check
    if gray.mean() < DARK_THRESHOLD:
        return False, "dark"

    # Resize temporary copy to 640px wide for consistent speed and blur math
    h, w = gray.shape
    if w > 640:
        scale = 640 / w
        small_gray = cv2.resize(gray, (640, int(h * scale)))
    else:
        small_gray = gray

    # Detect face & pose first so we can check sharpness ON the face
    pose = None
    faces = FRONTAL_CASCADE.detectMultiScale(
        small_gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) > 0:
        # Check the upper 60% of the largest face for two visible eyes
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        upper_face = small_gray[y : y + int(fh * 0.6), x : x + fw]
        eyes = EYE_CASCADE.detectMultiScale(
            upper_face, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15)
        )
        pose = "front" if len(eyes) >= 2 else "three_quarter"
    else:
        profile_left = PROFILE_CASCADE.detectMultiScale(
            small_gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        profile_right = PROFILE_CASCADE.detectMultiScale(
            cv2.flip(small_gray, 1), scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(profile_left) > 0:
            faces = profile_left
            pose = "side_angle"
        elif len(profile_right) > 0:
            faces = profile_right
            small_gray = cv2.flip(small_gray, 1)
            pose = "side_angle"
        else:
            angled = ALT_FACE_CASCADE.detectMultiScale(
                small_gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
            )
            if len(angled) > 0:
                faces = angled
                pose = "three_quarter"

    if pose is None:
        return False, "no_face"

    # Check blur specifically inside the largest detected face box
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    face_crop = small_gray[y : y + fh, x : x + fw]
    if cv2.Laplacian(face_crop, cv2.CV_64F).var() < BLUR_THRESHOLD:
        return False, "blurry"

    return True, pose


def prepare_pipeline() -> list[dict]:
    valid_aliases = load_valid_camera_aliases()

    if not PHOTO_META_PATH.exists():
        raise FileNotFoundError(f"Create {PHOTO_META_PATH} first.")
    if not SPLIT_PLAN_PATH.exists():
        raise FileNotFoundError(f"Create {SPLIT_PLAN_PATH} first.")

    with open(PHOTO_META_PATH, "r", encoding="utf-8") as f:
        photo_meta = json.load(f)
    with open(SPLIT_PLAN_PATH, "r", encoding="utf-8") as f:
        split_plan = json.load(f)

    # Clear old neutral files so re-runs don't leave orphaned images
    if NEUTRAL_OUTPUT_DIR.exists():
        shutil.rmtree(NEUTRAL_OUTPUT_DIR)
    NEUTRAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    media_files = [
        p for p in RAW_DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]
    if not media_files:
        raise ValueError(f"No photos found inside {RAW_DATA_DIR}")

    # Shuffle randomly so neutral ID order cannot be used to guess identities
    random.seed(42)
    random.shuffle(media_files)

    manifest = []
    seen_ids = set()
    seen_hashes = set()
    seen_dhashes: list[int] = []
    dropped = {"unreadable": 0, "dark": 0, "blurry": 0, "no_face": 0, "duplicate": 0}
    total_files = len(media_files)

    print(f"Processing {total_files} photos...")

    for idx, file_path in enumerate(media_files, start=1):
        if idx % 10 == 0 or idx == total_files:
            print(f"Progress: {idx}/{total_files} checked (kept {len(manifest)})...")

        person_folder = get_person_folder(file_path)
        if person_folder not in photo_meta:
            raise ValueError(f"Folder '{person_folder}' missing from {PHOTO_META_PATH}.")

        meta = photo_meta[person_folder]
        user_code = meta.get("user_code")
        if user_code not in VALID_CODES:
            raise ValueError(f"Invalid user_code '{user_code}' for '{person_folder}'.")

        session = meta["session"]
        camera_alias = meta["camera_alias"]

        if camera_alias not in valid_aliases:
            raise ValueError(f"Invalid camera_alias '{camera_alias}' for '{person_folder}'.")
        if session not in split_plan:
            raise ValueError(f"Session '{session}' missing from {SPLIT_PLAN_PATH}.")

        plan = split_plan[session]
        split = plan["split"]
        consent_id = plan.get("consent_id")
        approved_usage = plan.get("approved_usage", [])

        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}' for session '{session}'.")
        if not consent_id:
            raise ValueError(f"Missing consent_id for session '{session}'.")
        if split not in approved_usage:
            raise ValueError(
                f"Session '{session}' assigned to '{split}', not in approved_usage {approved_usage}."
            )

        is_valid, pose_or_reason = inspect_photo(file_path)
        if not is_valid:
            dropped[pose_or_reason] += 1
            continue

        raw_hash = compute_sha256(file_path)
        dhash = compute_dhash(file_path)
        if raw_hash in seen_hashes or any(
            hamming_distance(dhash, prev) <= NEAR_DUP_THRESHOLD for prev in seen_dhashes
        ):
            dropped["duplicate"] += 1
            continue

        seen_hashes.add(raw_hash)
        seen_dhashes.append(dhash)

        neutral_id = f"img_{uuid.uuid4().hex[:12]}"
        while neutral_id in seen_ids:
            neutral_id = f"img_{uuid.uuid4().hex[:12]}"
        seen_ids.add(neutral_id)

        ext = file_path.suffix.lower()
        neutral_filename = f"{neutral_id}{ext}"
        dest_path = NEUTRAL_OUTPUT_DIR / neutral_filename
        shutil.copy2(file_path, dest_path)

        manifest.append({
            "image_id": neutral_id,
            "relative_path": dest_path.relative_to(BASE_DIR).as_posix(),
            "user_code": user_code,
            "session": session,
            "hash": compute_sha256(dest_path),
            "split": split,
            "consent_id": consent_id,
            "approved_usage": approved_usage,
            "lighting": meta["lighting"],
            "pose": pose_or_reason,
            "camera_alias": camera_alias,
        })

    with open(MANIFEST_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Tasks Complete! Kept {len(manifest)} photos. Dropped: {dropped}")
    print(f"Manifest saved to: {MANIFEST_OUTPUT_PATH}")
    return manifest


if __name__ == "__main__":
    prepare_pipeline()
