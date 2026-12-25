"""Legal repeated or empty response fields versus ambiguous control fields."""
from __future__ import annotations

import tempfile
import unittest

from scientist_one.artifacts import ArtifactRegistry
from scientist_one.external import (
    EgressGateway,
    EgressPolicyError,
    FixtureTransport,
    TransportResponse,
)
from scientist_one.security import safe_json_loads
from tests.test_external_providers import BASIC_URL, basic_policy, basic_request

JSON_TYPE = ("Content-Type", "application/json")


def response(*extra):
    return TransportResponse(200, (JSON_TYPE, *extra), b'{"ok":true}', BASIC_URL)


class ResponseHeaderPolicyTests(unittest.TestCase):
    def test_legal_repeats_and_empty_fields_are_captured_without_cookies(self):
        cookies = ("visitor=first-cookie-value; Path=/", "route=second-cookie-value; Path=/")
        with tempfile.TemporaryDirectory() as directory:
            registry = ArtifactRegistry(directory)
            gateway = EgressGateway(
                basic_policy(),
                FixtureTransport((response(
                    ("Set-Cookie", cookies[0]), ("set-cookie", cookies[1]),
                    ("Vary", "Accept"), ("Vary", "Origin"), ("X-Empty", ""),
                    ("X-Request-Id", "edge"), ("x-request-id", "origin"), ("Request-Id", ""),
                ),)),
                registry=registry,
            )
            result = gateway.execute(basic_request())
            self.assertEqual(result.retrieval_status, "CAPTURED")
            self.assertEqual(result.body, b'{"ok":true}')
            receipt = safe_json_loads(registry.get_bytes(result.response_receipt_artifact.sha256))
            self.assertEqual(receipt["headers"], {
                "content-type": "application/json", "x-request-id": "edge, origin",
            })
            for record in registry.list_records():
                retained = registry.get_bytes(record.sha256)
                self.assertNotIn(b"cookie-value", retained)

    def test_repeated_or_empty_control_fields_stay_refused(self):
        for name in ("Content-Type", "Content-Length", "Content-Encoding", "Content-Range",
                     "Transfer-Encoding", "Location", "Retry-After", "Connection", "Upgrade",
                     "Trailer"):
            with self.subTest(name=name, case="empty"), self.assertRaises(EgressPolicyError):
                TransportResponse(200, ((name, ""),), b"{}", BASIC_URL)
            with self.subTest(name=name, case="repeated"), self.assertRaises(EgressPolicyError):
                TransportResponse(200, ((name, "1"), (name.lower(), "1")), b"{}", BASIC_URL)

    def test_size_and_control_character_bounds_apply_to_repeatable_fields(self):
        for values in (("a\rb",), ("a\nb",), ("a\x00b",), ("v" * 8193,), ("v" * 8192,) * 8,
                       ("",) * 64):
            with self.subTest(size=len(values)), self.assertRaises(EgressPolicyError):
                response(*(("Set-Cookie", value) for value in values))

    def test_requests_stay_strict_and_policy_cannot_record_cookies(self):
        for headers in ((("Accept", "text/plain"), ("accept", "application/json")), (("Accept", ""),)):
            with self.subTest(headers=headers), self.assertRaises(EgressPolicyError):
                basic_request(headers=headers)
        with self.assertRaises(EgressPolicyError):
            basic_policy(recorded_response_headers=("content-type", "Set-Cookie"))


if __name__ == "__main__":
    unittest.main()
