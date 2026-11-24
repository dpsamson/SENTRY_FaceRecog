"""Synthetic enrollment demo: U001-U007 -> one versioned template each, via the mock port.

Run from the module root (after `pip install -e .`):
    python scripts/enroll_faces.py --mode synthetic --backend-mode mock

Synthetic only. Real enrollment is refused until consent, privacy approval and an
owner-approved enrollment/template contract exist. Output is a sanitized summary:
no vectors, images or private paths.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from face_recognition.embeddings import FakeEmbedder
from face_recognition.enrollment import (
    EnrollmentNotApprovedError, EnrollmentSample, EnrollmentService, MockEnrollmentPort,
)
from face_recognition.templates import InMemoryTemplateStore

CODES = [f"U{n:03d}" for n in range(1, 8)]
# Central synthetic mapping from the handoff overview: 10000000-0000-4000-8000-<12-digit number>.
# If synthetic.py already provides this mapping, import it from there instead.
USER_MAP = {c: f"10000000-0000-4000-8000-{int(c[1:]):012d}" for c in CODES}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--backend-mode", choices=["mock", "real"], default="mock")
    p.add_argument("--samples-per-user", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.3, help="synthetic within-identity variation")
    p.add_argument("--withdraw", action="append", default=[], metavar="USER_CODE",
                   help="demonstrate withdrawal for this synthetic user (repeatable)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.backend_mode != "mock":
        print("Refused: real enrollment/template backend is not approved or implemented.", file=sys.stderr)
        return 2
    embedder = FakeEmbedder()
    store = InMemoryTemplateStore(embedder.spec)
    port = MockEnrollmentPort()
    try:
        service = EnrollmentService(
            store=store, port=port, user_map=USER_MAP,
            clock=lambda: datetime.now(timezone.utc), mode=args.mode,
        )
    except EnrollmentNotApprovedError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    results = []
    for code in CODES:
        samples = [
            EnrollmentSample(
                image_id=f"{code}-synthetic-{i:03d}", user_code=code, quality=0.9,
                embedding=embedder.synthetic_embedding(code, sample=i, noise=args.noise),
                approval_ref="synthetic-fixture",
            )
            for i in range(args.samples_per_user)
        ]
        r = service.enroll(code, samples)
        results.append({"user_code": r.user_code, "version": r.version, "state": r.state,
                        "template_id": r.template_id, "samples_used": r.samples_used})
    withdrawals = [service.withdraw(code, "synthetic-withdrawal") for code in args.withdraw]

    print(json.dumps({
        "mode": args.mode, "backend_mode": args.backend_mode, "model_version": embedder.spec.model_version,
        "enrolled": results, "withdrawals": withdrawals,
        "active_templates": len(store.active_templates()), "cache_version": store.cache_version,
        "staged_operations": port.accepted_count,
        "note": "synthetic vectors validate code paths only, not recognition accuracy",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())