from __future__ import annotations

import json

import pandas as pd

from src.datasets.privacy import redact_log_message
from src.datasets.rcaeval_adapter import prepare_rcaeval_frames


def test_redacts_payment_card_email_cvv_expiry_and_uuid() -> None:
    message = (
        'charge {"credit_card_number":"4111111111118015-6152-0454",'
        '"credit_card_cvv":"123","credit_card_expiration_year":"2028",'
        '"email":"someone@example.com"} userId=8a217b1d-507e-4916-83b0-4e8c4c55c098'
    )
    redacted, counts = redact_log_message(message)

    assert "4111111111118015" not in redacted
    assert "8015-6152-0454" not in redacted
    assert "someone@example.com" not in redacted
    assert '"credit_card_number":"<PAYMENT_CARD>"' in redacted
    assert '"credit_card_cvv":"<PAYMENT_SECURITY_CODE>"' in redacted
    assert '"credit_card_expiration_year":"<PAYMENT_EXPIRY>"' in redacted
    assert "<EMAIL>" in redacted
    assert "<UUID>" in redacted
    assert counts["payment_card_field"] == 1
    assert counts["payment_security_code_field"] == 1
    assert counts["payment_expiry_field"] == 1
    assert counts["email_field"] == 1
    assert counts["uuid"] == 1


def test_redacts_unquoted_sensitive_field_and_direct_email() -> None:
    redacted, counts = redact_log_message(
        "credit_card_number=4111 1111 1111 1111, contact=person@example.com"
    )
    assert "4111 1111 1111 1111" not in redacted
    assert "person@example.com" not in redacted
    assert "<PAYMENT_CARD>" in redacted
    assert "<EMAIL>" in redacted
    assert counts["payment_card_field"] == 1


def test_adapter_redacts_before_template_and_event_id_generation(tmp_path) -> None:
    logs = pd.DataFrame([
        {
            "timestamp": 1708475361,
            "container_name": "paymentservice",
            "message": 'charge {"credit_card_number":"4111111111111111","email":"person@example.com"}',
        }
    ])
    traces = pd.DataFrame([
        {
            "traceID": "trace-1", "spanID": "span-1", "parentSpanID": None,
            "serviceName": "paymentservice", "startTimeMillis": 1708475361000,
            "methodName": "Charge", "operationName": "charge", "duration": 20,
            "statusCode": 0,
        }
    ])
    out = tmp_path / "prepared"
    prepare_rcaeval_frames(logs, traces, 1708475361, out, incident_id="privacy-test")

    normalized = json.loads((out / "normalized_logs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    catalog = json.loads((out / "event_catalog.jsonl").read_text(encoding="utf-8").splitlines()[0])
    manifest = json.loads((out / "adapter_manifest.json").read_text(encoding="utf-8"))

    for payload in (normalized["message"], catalog["message"], catalog["template"]):
        assert "4111111111111111" not in payload
        assert "person@example.com" not in payload
    assert manifest["counts"]["sensitive_values_redacted_from_log_messages"]["payment_card_field"] == 1
    assert manifest["counts"]["sensitive_values_redacted_from_log_messages"]["email_field"] == 1


def test_redacts_quoted_json_keys_with_unquoted_numeric_values():
    from src.datasets.privacy import redact_log_message

    message = (
        '{"credit_card_number":"4111111111111111",'
        '"credit_card_cvv":123,'
        '"credit_card_expiration_year":2040,'
        '"credit_card_expiration_month":12}'
    )

    redacted, counts = redact_log_message(message)

    assert "4111111111111111" not in redacted
    assert '"credit_card_cvv":123' not in redacted
    assert '"credit_card_expiration_year":2040' not in redacted
    assert '"credit_card_expiration_month":12' not in redacted

    assert '"credit_card_cvv":"<PAYMENT_SECURITY_CODE>"' in redacted
    assert '"credit_card_expiration_year":"<PAYMENT_EXPIRY>"' in redacted
    assert '"credit_card_expiration_month":"<PAYMENT_EXPIRY>"' in redacted

    assert counts["payment_card_field"] == 1
    assert counts["payment_security_code_field"] == 1
    assert counts["payment_expiry_field"] == 2
