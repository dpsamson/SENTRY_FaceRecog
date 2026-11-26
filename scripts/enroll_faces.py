"""Synthetic enrollment demo: U001-U007 (or synthetic manifest) -> one versioned template each.

Run from the module root (after `pip install -e .`):
    python scripts/enroll_faces.py --mode synthetic --backend-mode mock
    python scripts/enroll_faces.py --mode synthetic --manifest tests/fixtures/dataset_manifest.synthetic.json --backend-mode mock

Synthetic only. Real enrollment is refused until consent, privacy approval and an
owner-approved enrollment/template contract exist. Output is a sanitized summary:
no vectors, images or private paths.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from face_recognition.embeddings import FakeEmbedder
from face_recognition.enrollment import (
    EnrollmentError,
    EnrollmentNotApprovedError,
    EnrollmentSample,
    EnrollmentService,
    MockEnrollmentPort,
)
from face_recognition.synthetic import user_uuid
from face_recognition.templates import InMemoryTemplateStore

CODES = [f"U{n:03d}" for n in range(1, 8)]
USER_MAP = {c: user_uuid(int(c[1:])) for c in CODES}
_USER_CODE = re.compile(r"^U[0-9]{3,8}$")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--backend-mode", choices=["mock", "real"], default="mock")
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional synthetic face-private-1 dataset manifest JSON",
    )
    p.add_argument("--samples-per-user", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.3, help="synthetic within-identity variation")
    p.add_argument(
        "--withdraw",
        action="append",
        default=[],
        metavar="USER_CODE",
        help="demonstrate withdrawal for this synthetic user (repeatable)",
    )
    return p


def _samples_from_manifest(
    manifest_path: Path, embedder: FakeEmbedder, noise: float
) -> tuple[dict[str, str], dict[str, list[EnrollmentSample]]]:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnrollmentError("Unable to read synthetic manifest JSON") from exc
    if not isinstance(payload, dict) or payload.get("manifest_version") != "face-private-1":
        raise EnrollmentError("Manifest version must be 'face-private-1'")
    records = payload.get("records")
    if not isinstance(records, list):
        raise EnrollmentError("Manifest must contain a 'records' list")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if not isinstance(rec, dict):
            raise EnrollmentError("Manifest record must be an object")
        if rec.get("split") != "enrollment":
            continue
        code = rec.get("user_code")
        if code is None:
            continue
        if not isinstance(code, str) or not _USER_CODE.match(code):
            raise EnrollmentError("Manifest contains an invalid user_code")
        grouped[code].append(rec)

    if not grouped:
        raise EnrollmentError("Manifest contains no enrollment-split user records")

    user_map: dict[str, str] = {}
    by_user: dict[str, list[EnrollmentSample]] = {}
    for code in sorted(grouped):
        user_map[code] = user_uuid(int(code[1:]))
        by_user[code] = [
            EnrollmentSample(
                image_id=str(rec.get("image_id", "")),
                user_code=code,
                quality=0.9,
                embedding=embedder.synthetic_embedding(code, sample=idx, noise=noise),
                approval_ref=str(rec.get("approval_ref", "")),
                split=str(rec.get("split", "")),
                source_kind=str(rec.get("source_kind", "")),
                approved_usage_scope=tuple(rec.get("approved_usage_scope") or ()),
            )
            for idx, rec in enumerate(grouped[code])
        ]
    return user_map, by_user


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.backend_mode != "mock":
        print("Refused: real enrollment/template backend is not approved or implemented.", file=sys.stderr)
        return 2
    embedder = FakeEmbedder()
    store = InMemoryTemplateStore(embedder.spec)
    port = MockEnrollmentPort()

    try:
        if args.manifest is not None:
            user_map, samples_by_user = _samples_from_manifest(args.manifest, embedder, args.noise)
        else:
            user_map = dict(USER_MAP)
            samples_by_user = {
                code: [
                    EnrollmentSample(
                        image_id=f"{code}-synthetic-{i:03d}",
                        user_code=code,
                        quality=0.9,
                        embedding=embedder.synthetic_embedding(code, sample=i, noise=args.noise),
                        approval_ref="synthetic-fixture",
                    )
                    for i in range(args.samples_per_user)
                ]
                for code in CODES
            }

        service = EnrollmentService(
            store=store,
            port=port,
            user_map=user_map,
            clock=lambda: datetime.now(timezone.utc),
            mode=args.mode,
        )
        results = []
        for code in sorted(samples_by_user):
            r = service.enroll(code, samples_by_user[code])
            results.append({
                "user_code": r.user_code,
                "version": r.version,
                "state": r.state,
                "template_id": r.template_id,
                "samples_used": r.samples_used,
            })
        withdrawals = [service.withdraw(code, "synthetic-withdrawal") for code in args.withdraw]
    except (EnrollmentNotApprovedError, EnrollmentError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    print(json.dumps({
        "mode": args.mode,
        "backend_mode": args.backend_mode,
        "source": "manifest" if args.manifest is not None else "builtin_synthetic",
        "model_version": embedder.spec.model_version,
        "enrolled": results,
        "withdrawals": withdrawals,
        "active_templates": len(store.active_templates()),
        "cache_version": store.cache_version,
        "staged_operations": port.accepted_count,
        "note": "synthetic vectors validate code paths only, not recognition accuracy",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
