"""A server's Retry-After is honoured in full or ends the retries."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import tempfile
import unittest
from unittest import mock

from scientist_one.artifacts import ArtifactRegistry
from scientist_one.external import (
    EgressGateway,
    FixtureTransport,
    TransportResponse,
    requested_retry_after,
)
from scientist_one.literature import RetrievalStatus, ScholarlySearchRequest, ScholarlySource
from scientist_one.scholarly_gateway import (
    ScholarlyGatewayError,
    ScholarlyGatewayFailureCode,
    SourceOwnedScholarlyGateway,
    openalex_scholarly_egress_policy,
    require_captured_scholarly_search_response,
)
from scientist_one.security import safe_json_loads
import tests.test_captured_search_replay as replay_fixtures
import tests.test_external_providers as egress
import tests.test_scholarly_gateway as scholarly

DATE = "Tue, 29 Dec 2026 12:00:00 GMT"
DATE_UNIX = datetime(2026, 12, 29, 12, tzinfo=timezone.utc).timestamp()
TOO_LARGE = ("9" * 309, "9" * 8000, "1e400", "Fri, 31 Dec 9999 23:59:59 -0500",
             "Fri, 31 Dec 10000 23:59:59 GMT")
PLAIN_REASON = "scholarly endpoint rate limit was reached"


class RetryAfterPolicyTests(unittest.TestCase):
    def execute(self, header, *, now=DATE_UNIX, status=429, **policy):
        clock = egress.FakeMonotonicClock()
        transport = FixtureTransport((
            egress.fixture_response(status=status, extra_headers=(("Retry-After", header),)),
            egress.fixture_response(),
        ))
        values = {"maximum_attempts": 3, "maximum_requests": 3, "timeout_seconds": 30.0,
                  "backoff_initial_seconds": 0.25, "backoff_maximum_seconds": 8.0, **policy}
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "scientist_one.external.time.time", return_value=now,
        ):
            registry = ArtifactRegistry(directory)
            result = EgressGateway(egress.basic_policy(**values), transport, registry=registry,
                                   clock=clock, sleeper=clock.sleep).execute(egress.basic_request())
            receipt = safe_json_loads(registry.get_bytes(result.response_receipt_artifact.sha256))
        self.assertEqual(result.retry_after, receipt["headers"].get("retry-after"))
        return result, clock.sleeps

    def test_wait_within_policy_is_honoured_in_seconds_and_as_a_date(self):
        for header, now, slept in (
            ("3", DATE_UNIX, 3.0), ("8", DATE_UNIX, 8.0), ("0", DATE_UNIX, 0.25),
            (DATE, DATE_UNIX - 5, 5.0), (DATE, DATE_UNIX + 60, 0.25), ("soon", DATE_UNIX, 0.25),
            ("-1", DATE_UNIX, 0.25), ("nan", DATE_UNIX, 0.25),
        ):
            with self.subTest(header=header, now=now):
                result, sleeps = self.execute(header, now=now)
                self.assertEqual(sleeps, [slept])
                self.assertEqual((result.retrieval_status, len(result.attempts)), ("CAPTURED", 2))

    def test_longer_wait_ends_the_retries_without_an_early_request(self):
        for header, now, overrides in (
            ("60", DATE_UNIX, {}), ("8.5", DATE_UNIX, {}), ("60", DATE_UNIX, {"status": 503}),
            (DATE, DATE_UNIX - 60, {}), ("6", DATE_UNIX, {"timeout_seconds": 5.0}),
        ):
            with self.subTest(header=header, overrides=overrides):
                result, sleeps = self.execute(header, now=now, **overrides)
                self.assertEqual(sleeps, [])
                self.assertEqual((result.retrieval_status, len(result.attempts)), ("HTTP_ERROR", 1))
                self.assertEqual(result.retry_after, header)
                self.assertIsNone(result.attempts[0]["retry_delay_seconds"])

    def test_wait_too_large_to_represent_ends_the_retries(self):
        for header in ("9" * 308, *TOO_LARGE):
            with self.subTest(header=header[:40]):
                result, sleeps = self.execute(header)
                self.assertEqual(sleeps, [])
                self.assertEqual((result.retrieval_status, len(result.attempts)), ("HTTP_ERROR", 1))
                self.assertIsNone(result.attempts[0]["retry_delay_seconds"])

    def test_malformed_or_past_extremes_keep_the_plain_backoff(self):
        for header in ("inf", "Infinity", "-" + "9" * 309, "-1e400", "9" * 309 + "x",
                       "Tue, 99 Dec 2026 12:00:00 GMT", "Fri, 31 Dec 9999 23:59:60 GMT"):
            with self.subTest(header=header[:40]):
                self.assertIsNone(requested_retry_after(header))
                self.assertEqual(self.execute(header)[1], [0.25])

    def test_date_wait_cannot_be_authorized_without_a_wall_clock(self):
        policy = egress.basic_policy()
        for header in (DATE, *TOO_LARGE):
            with self.subTest(header=header[:40]):
                response = egress.fixture_response(status=429, extra_headers=(("Retry-After", header),))
                self.assertIsNone(EgressGateway._retry_delay(None, response, 1, policy))

    def test_parser_forms(self):
        self.assertEqual(requested_retry_after("120"), 120.0)
        for value in (DATE, "Tuesday, 29-Dec-26 12:00:00 GMT", "Tue Dec 29 12:00:00 2026"):
            with self.subTest(value=value):
                self.assertEqual(requested_retry_after(value),
                                 datetime(2026, 12, 29, 12, tzinfo=timezone.utc))
        for value in (None, "soon", "-1", "inf", "nan", "Tue, 99 Dec 2026 12:00:00 GMT"):
            with self.subTest(value=value):
                self.assertIsNone(requested_retry_after(value))


        for value in TOO_LARGE:
            with self.subTest(value=value[:40]):
                self.assertEqual(requested_retry_after(value), math.inf)


class ScholarlyRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.fixture = scholarly.ScholarlyGatewayTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.request = ScholarlySearchRequest.from_plan(
            self.fixture._search_plan(), ScholarlySource.OPENALEX,
        )

    def fetch(self, header, *, status=429, maximum_attempts=3):
        transport = FixtureTransport(tuple(
            TransportResponse(status, (("Content-Type", "application/json"), ("Retry-After", header)),
                              b"{}", scholarly.OPENALEX_SEARCH_URL)
            for _ in range(3)
        ))
        clock = egress.FakeMonotonicClock()
        gateway = SourceOwnedScholarlyGateway(openalex_gateway=EgressGateway(
            openalex_scholarly_egress_policy(minimum_interval_seconds=0.0,
                                             maximum_attempts=maximum_attempts),
            transport, registry=self.fixture.registry, clock=clock, sleeper=clock.sleep,
        ))
        return gateway.fetch(self.request), transport

    def replay(self, captured, response_hash=None):
        return require_captured_scholarly_search_response(
            self.fixture.registry, request=self.request,
            raw_artifact_sha256=captured.raw_artifact_hash,
            response_artifact_sha256=response_hash or captured.response_artifact_hash,
        )

    def test_rate_limit_reports_the_requested_time_and_replays(self):
        far = "Fri, 29 Dec 2090 12:00:00 GMT"
        for header, wait in (("60", "of 60 seconds"), (far, "until 2090-12-29T12:00:00Z")):
            with self.subTest(header=header):
                captured, transport = self.fetch(header)
                self.assertEqual(len(transport.prepared_requests), 1)
                self.assertEqual(captured.status, RetrievalStatus.RATE_LIMITED)
                self.assertEqual(captured.failure_code, ScholarlyGatewayFailureCode.RATE_LIMITED)
                self.assertEqual(captured.failure_reason, f"{PLAIN_REASON}; retries stopped "
                                 f"because the server requested a wait {wait}")
                envelope = self.replay(captured).envelope
                self.assertEqual((envelope.status, envelope.failure_reason),
                                 (captured.status, captured.failure_reason))

    def test_wait_too_large_to_represent_is_named_without_a_number_and_replays(self):
        for header in TOO_LARGE:
            with self.subTest(header=header[:40]):
                captured, transport = self.fetch(header)
                self.assertEqual(len(transport.prepared_requests), 1)
                self.assertEqual(captured.failure_reason, f"{PLAIN_REASON}; retries stopped because "
                                 "the server requested a wait too long to represent")
                self.assertEqual(self.replay(captured).envelope.failure_reason,
                                 captured.failure_reason)

    def test_exhausted_attempts_keep_the_existing_reason(self):
        for header in ("60", "9" * 309):
            with self.subTest(header=header[:40]):
                captured, transport = self.fetch(header, maximum_attempts=1)
                self.assertEqual(len(transport.prepared_requests), 1)
                self.assertEqual(captured.failure_reason, PLAIN_REASON)
                self.replay(captured)

    def test_replay_refuses_a_different_requested_time(self):
        captured, _ = self.fetch("60")
        case = replay_fixtures.CapturedSearchReplayTests("runTest")
        case.registry = self.fixture.registry
        forged = case.replace_receipt(captured, lambda value: value["headers"].update({"retry-after": "30"}))
        with self.assertRaises(ScholarlyGatewayError):
            self.replay(captured, forged.sha256)


if __name__ == "__main__":
    unittest.main()
