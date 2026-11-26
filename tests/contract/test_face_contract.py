"""Phase 8 contract tests for FACE, HEARTBEAT, Outbox retries, HTTPS seam, and WS-01 notices.

Validates against PROVISIONAL CANDIDATE-2026-10-30.2 using Draft 2020-12 JSON Schema
with UUID/date-time FormatChecker enabled, plus semantic invariants.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pytest

from face_recognition.backend_client import (
    BackendNotApprovedError,
    HttpsAdapterConfig,
    HttpsFacePort,
    MockFacePort,
    MockNoticeStream,
    TaskAndInvalidationClient,
    candidate_face_validator,
)
from face_recognition.embeddings import FakeEmbedder
from face_recognition.events import (
    EventValidationError,
    build_face_event,
    build_heartbeat_event,
    validate_heartbeat_event,
)
from face_recognition.outbox import Outbox
from face_recognition.synthetic import correlation_uuid, event_uuid, template_uuid, user_uuid
from face_recognition.templates import InMemoryTemplateStore, TemplateRecord

WHEN = datetime(2026, 10, 30, 2, 15, 4, tzinfo=timezone.utc)


def _write_candidate_schemas(schema_dir: Path) -> None:
    common = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "uuid": {"type": "string", "format": "uuid"},
            "utc_ts": {"type": "string", "format": "date-time"},
        },
    }
    face = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "event_id",
            "event_type",
            "occurred_at",
            "producer_id",
            "correlation_id",
            "data",
        ],
        "properties": {
            "schema_version": {"const": "1.0.0"},
            "event_id": {"$ref": "common.schema.json#/$defs/uuid"},
            "event_type": {"const": "face_observation"},
            "occurred_at": {"$ref": "common.schema.json#/$defs/utc_ts"},
            "producer_id": {"type": "string", "minLength": 1},
            "correlation_id": {"$ref": "common.schema.json#/$defs/uuid"},
            "data": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "gate_id",
                    "lane_id",
                    "direction",
                    "trigger_event_id",
                    "recognition_status",
                    "user_id",
                    "face_template_id",
                    "face_count",
                    "similarity_metric",
                    "similarity_score",
                    "model_version",
                    "threshold_config_version",
                ],
                "properties": {
                    "gate_id": {"type": "string", "minLength": 1},
                    "lane_id": {"type": "string", "minLength": 1},
                    "direction": {"const": "entry"},
                    "trigger_event_id": {"$ref": "common.schema.json#/$defs/uuid"},
                    "recognition_status": {
                        "enum": ["matched", "unknown", "uncertain", "no_face", "multiple_faces"]
                    },
                    "user_id": {"anyOf": [{"$ref": "common.schema.json#/$defs/uuid"}, {"type": "null"}]},
                    "face_template_id": {"anyOf": [{"$ref": "common.schema.json#/$defs/uuid"}, {"type": "null"}]},
                    "face_count": {"type": "integer", "minimum": 0},
                    "similarity_metric": {"const": "cosine_similarity"},
                    "similarity_score": {
                        "anyOf": [{"type": "number", "minimum": -1, "maximum": 1}, {"type": "null"}]
                    },
                    "model_version": {"type": "string", "minLength": 1},
                    "threshold_config_version": {"type": "string", "minLength": 1},
                    "processing_duration_ms": {"type": "number", "minimum": 0},
                },
            },
        },
    }
    (schema_dir / "common.schema.json").write_text(json.dumps(common), encoding="utf-8")
    (schema_dir / "face_observation.schema.json").write_text(json.dumps(face), encoding="utf-8")


def test_face_contract_schema_and_retry_preserves_original_metadata(tmp_path, clock, task):
    _write_candidate_schemas(tmp_path)
    validate = candidate_face_validator(tmp_path)
    port = MockFacePort("face-entry-01", [task], clock, validate=validate)
    outbox = Outbox(port, clock, base_delay=1.0, jitter=0.0)

    event = build_face_event(
        task=task,
        producer_id="face-entry-01",
        recognition_status="matched",
        face_count=1,
        model_version="buffalo_l-w600k_r50-1",
        threshold_config_version="face-policy-1",
        occurred_at=WHEN,
        similarity_score=0.81,
        user_id=user_uuid(7),
        face_template_id=template_uuid(7),
        event_id=event_uuid(17),
    )
    outbox.enqueue(event)

    # First attempt hits outage (503) -> clock advances -> retry sends exact original UTC/model/policy
    port.available = False
    outbox.flush()
    assert outbox.pending() == 1 and port.accepted_count == 0

    clock.advance(5)
    port.available = True
    outbox.flush()
    assert outbox.pending() == 0 and port.accepted_count == 1
    stored_body, _ = port.receipts[event["event_id"]]
    stored = json.loads(stored_body)
    assert stored["occurred_at"] == "2026-10-30T02:15:04Z"
    assert stored["data"]["model_version"] == "buffalo_l-w600k_r50-1"
    assert stored["data"]["threshold_config_version"] == "face-policy-1"


def test_heartbeat_contract_and_idempotent_replay(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    hb = build_heartbeat_event(
        producer_id="face-entry-01",
        status="online",
        boot_id=str(uuid4()),
        sequence_number=1,
        uptime_seconds=42.5,
        software_version="0.1.0",
        capabilities=["face_recognition", "entry_only"],
        occurred_at=WHEN,
    )
    assert hb["correlation_id"] is None
    assert hb["event_type"] == "device_heartbeat"

    # First delivery 202, exact replay 200, altered replay 409, wrong producer 403
    s1, b1 = port.submit_heartbeat(hb)
    assert s1 == 202 and b1["data"]["state"] == "heartbeat_received" and b1["meta"]["idempotent_replay"] is False
    s2, b2 = port.submit_heartbeat(deepcopy(hb))
    assert s2 == 200 and b2["meta"]["idempotent_replay"] is True and port.heartbeat_count == 1

    altered = deepcopy(hb)
    altered["data"]["sequence_number"] = 2
    assert port.submit_heartbeat(altered)[0] == 409

    wrong_prod = build_heartbeat_event(
        producer_id="other-device",
        status="degraded",
        boot_id=str(uuid4()),
        sequence_number=1,
        uptime_seconds=1.0,
        software_version="0.1.0",
        capabilities=["face_recognition"],
        occurred_at=WHEN,
        last_error_code="CAMERA_DISCONNECTED",
    )
    assert port.submit_heartbeat(wrong_prod)[0] == 403

    bad_hb = deepcopy(hb)
    bad_hb["correlation_id"] = correlation_uuid(7)  # heartbeat correlation MUST be null
    with pytest.raises(EventValidationError):
        validate_heartbeat_event(bad_hb)
    assert port.submit_heartbeat(bad_hb)[0] == 422


def test_https_adapter_seam_validates_tls_and_refuses_unapproved_real_calls(tmp_path, task):
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n", encoding="utf-8")

    # Non-HTTPS, missing token, or missing CA must fail at config construction
    with pytest.raises(ValueError, match="https://"):
        HttpsAdapterConfig("http://localhost:8000", "face-entry-01", "secret-tok", ca_file)
    with pytest.raises(ValueError, match="device_token"):
        HttpsAdapterConfig("https://api.example.local", "face-entry-01", "", ca_file)
    with pytest.raises(ValueError, match="tls_ca_file"):
        HttpsAdapterConfig("https://api.example.local", "face-entry-01", "secret-tok", tmp_path / "missing.pem")

    cfg = HttpsAdapterConfig("https://api.example.local", "face-entry-01", "super-secret-token", ca_file)
    assert "super-secret-token" not in repr(cfg)

    port = HttpsFacePort(cfg)
    with pytest.raises(BackendNotApprovedError):
        port.assigned_tasks()
    ev = build_face_event(
        task=task,
        producer_id="face-entry-01",
        recognition_status="no_face",
        face_count=0,
        model_version="face-demo-1",
        threshold_config_version="face-policy-1",
        occurred_at=WHEN,
    )
    with pytest.raises(BackendNotApprovedError):
        port.submit_face(ev)


def test_ws01_notices_dedup_invalidation_and_polling_fallback(clock, task):
    port = MockFacePort("face-entry-01", [task], clock)
    emb = FakeEmbedder()
    store = InMemoryTemplateStore(emb.spec)
    store.activate(
        TemplateRecord(
            template_id=template_uuid(5),
            user_id=user_uuid(5),
            user_code="U005",
            version=1,
            spec=emb.spec,
            vector=emb.synthetic_embedding("U005").vector,
            source_image_ids=("u5-1",),
            approval_ref="synthetic-fixture",
            source_kind="synthetic",
            operation_id="op-u5",
            created_at=WHEN,
        )
    )

    ws_task = {**task, "correlation_id": correlation_uuid(9), "trigger_event_id": event_uuid(9)}
    stream = MockNoticeStream([
        # Valid capture_task notice
        {"event_id": "n-1", "resource_type": "capture_task", "resource_id": ws_task["correlation_id"], "resource_version": 1, "task": ws_task},
        # Exact duplicate event_id -> ignored
        {"event_id": "n-1", "resource_type": "capture_task", "resource_id": ws_task["correlation_id"], "resource_version": 1, "task": ws_task},
        # Template invalidation notice -> revokes U005 immediately
        {"event_id": "n-2", "resource_type": "template_invalidation", "resource_id": "U005", "resource_version": 2, "user_code": "U005"},
        # Stale version for U005 -> ignored
        {"event_id": "n-3", "resource_type": "template_invalidation", "resource_id": "U005", "resource_version": 1, "user_code": "U005"},
    ])

    client = TaskAndInvalidationClient(
        backend=port,
        stream=stream,
        on_invalidate_user=store.revoke_user,
    )
    tasks = client.fetch_tasks_and_apply_notices()
    assert not client.used_polling_fallback
    assert [t["correlation_id"] for t in tasks] == [ws_task["correlation_id"]]
    assert client.invalidated_users == ["U005"]
    assert store.is_revoked("U005") and store.active_templates() == []

    # Simulate WebSocket close (1008 = auth/key disabled) -> falls back to polling
    stream.push("close:1008")
    fallback_tasks = client.fetch_tasks_and_apply_notices()
    assert client.used_polling_fallback is True
    assert stream.close_code == 1008
    assert [t["correlation_id"] for t in fallback_tasks] == [task["correlation_id"]]

    # Biometric field in WS notice is rejected immediately
    bad_stream = MockNoticeStream([{"event_id": "n-bad", "resource_type": "capture_task", "embedding": [0.1]}])
    bad_client = TaskAndInvalidationClient(backend=port, stream=bad_stream)
    with pytest.raises(EventValidationError, match="biometric"):
        bad_client.fetch_tasks_and_apply_notices()
