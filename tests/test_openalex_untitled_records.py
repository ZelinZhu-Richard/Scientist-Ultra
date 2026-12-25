"""One untitled OpenAlex list record is marked and counted, never lost."""
from __future__ import annotations

import json
import unittest

from scientist_one.literature import (
    CitationPageRequest,
    CitationTraversal,
    GatewayEnvelope,
    IdentifierKind,
    OpenAlexAdapter,
    RetrievalStatus,
    ScholarlyIdentifier,
    ScholarlySearchRequest,
    ScholarlySource,
    normalize_citation_expansion_page,
    normalize_scholarly_search_result,
)
from scientist_one.scholarly_gateway import (
    ScholarlyGatewayError,
    ScholarlyGatewayFailureCode,
    require_available_scholarly_native_capture,
    require_captured_scholarly_search_response,
)
from scientist_one.security import canonical_json_bytes
import tests.test_scholarly_gateway as fixtures
import tests.test_search_pagination as pagination

CITATION_URL = "https://api.openalex.org/works?filter=cites%3AW123456789&per_page=100&cursor=%2A"
MARKER = "[OpenAlex record W2 has no title]"
UNTITLED = {
    "reason": "OPENALEX_TITLE_MISSING",
    "handling": "TITLE_REPLACED_BY_MARKER",
    "count": 1,
    "identifiers": ["W2"],
}


def works(**untitled):
    values = [fixtures.openalex_work(name, title=f"Title {name}") for name in ("W1", "W2", "W3")]
    values[1].update({"title": None, "display_name": None, **untitled})
    return values


class OpenAlexUntitledRecordTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ScholarlyGatewayTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.registry = self.fixture.registry
        self.request = CitationPageRequest(
            plan_sha256=fixtures.digest("plan"), task_id=fixtures.digest("task"),
            source=ScholarlySource.OPENALEX, operation="expand_citations",
            identifier=ScholarlyIdentifier(IdentifierKind.OPENALEX, "W123456789"),
            traversal=CitationTraversal.CITED_BY,
            origin_node_id=f"citation-node:{fixtures.digest('origin')}",
            depth=1, page_number=1, cursor=None,
        )

    def capture(self, results):
        gateway, _ = self.fixture._openalex_gateway(
            fixtures.openalex_list(results, per_page=100, next_cursor="next-page"), CITATION_URL,
        )
        return gateway.fetch(self.request)

    def retained(self, captured):
        return json.loads(self.registry.get_bytes(captured.response_artifact_hash))

    def replay(self, captured, response_hash=None):
        return require_available_scholarly_native_capture(
            self.registry, request=self.request, raw_artifact_sha256=captured.raw_artifact_hash,
            response_artifact_sha256=response_hash or captured.response_artifact_hash,
        )

    def test_citation_page_keeps_cursor_every_work_and_the_untitled_count(self):
        for change in ({}, {"title": "", "display_name": " \t"}):
            with self.subTest(change=change):
                captured = self.capture(works(**change))
                self.assertEqual(captured.status, RetrievalStatus.AVAILABLE)
                payload = captured.payload_dict
                self.assertEqual(payload["next_cursor"], "next-page")
                self.assertEqual([item["title"] for item in payload["works"]],
                                 ["Title W1", MARKER, "Title W3"])
                self.assertEqual(self.retained(captured)["untitled_records"], UNTITLED)
                page = normalize_citation_expansion_page(self.request, self.replay(captured).envelope)
                self.assertEqual((len(page.nodes), len(page.edges)), (3, 3))
                self.assertIn(MARKER, {node.title for node in page.nodes})

    def test_replay_refuses_hidden_or_altered_untitled_record(self):
        captured = self.capture(works())
        metadata = self.registry.get_metadata(captured.response_artifact_hash)
        for change in (None, {**UNTITLED, "count": 0}, {**UNTITLED, "identifiers": ["W3"]}):
            value = self.retained(captured)
            value.pop("untitled_records")
            if change is not None:
                value["untitled_records"] = change
            forged = self.registry.put_json(
                value, logical_type=metadata.logical_type, origin=metadata.origin,
                creator_role=metadata.creator_role, creation_command=metadata.creation_command,
                parent_artifacts=metadata.parent_artifacts, schema_version=metadata.schema_version,
                mime_type=metadata.mime_type, validation_result=metadata.validation_result,
                frozen=metadata.frozen,
            )
            with self.subTest(change=change), self.assertRaises(ScholarlyGatewayError):
                self.replay(captured, forged.sha256)

    def test_titled_pages_are_unchanged_and_other_defects_still_refuse(self):
        titled = works(title="  ", display_name="Fallback")
        captured = self.capture(titled)
        self.assertEqual(captured.payload_dict["works"][1]["title"], "Fallback")
        self.assertNotIn("untitled_records", self.retained(captured))
        self.replay(captured)
        for change in ({"title": 7}, {"title": 7, "display_name": "Fallback"}, {"title": False},
                       {"id": "bad"}, {"publication_year": "2025"}):
            with self.subTest(change=change):
                refused = self.capture(works(**change))
                self.assertEqual(refused.failure_code, ScholarlyGatewayFailureCode.MALFORMED_RESPONSE)
                self.assertIsNone(refused.payload)

    def test_singleton_without_a_title_stays_malformed(self):
        body = canonical_json_bytes({**fixtures.openalex_work(), "title": None})
        gateway, _ = self.fixture._openalex_gateway(body, fixtures.OPENALEX_WORK_URL)
        captured = gateway.fetch(OpenAlexAdapter().build_request(
            ScholarlyIdentifier(IdentifierKind.OPENALEX, "W123456789")))
        self.assertEqual(captured.status, RetrievalStatus.MALFORMED)

    def test_search_page_keeps_ranks_and_records_the_untitled_hit(self):
        plan = self.fixture._search_plan(max_results=3)
        request = ScholarlySearchRequest.from_plan(plan, ScholarlySource.OPENALEX)
        gateway, _ = self.fixture._openalex_gateway(
            fixtures.openalex_list(works(), per_page=3, page=1),
            fixtures.OPENALEX_SEARCH_URL.replace("per_page=2", "per_page=3"),
        )
        captured = gateway.fetch(request)
        self.assertEqual(self.retained(captured)["untitled_records"], UNTITLED)
        replayed = require_captured_scholarly_search_response(
            self.registry, request=request, raw_artifact_sha256=captured.raw_artifact_hash,
            response_artifact_sha256=captured.response_artifact_hash,
        )
        self.assertIsInstance(replayed.envelope, GatewayEnvelope)
        result = normalize_scholarly_search_result(
            request, replayed.envelope, plan_artifact_hash=fixtures.digest("plan-artifact"),
        )
        self.assertEqual([(hit.rank, hit.identifier.value) for hit in result.hits],
                         [(1, "W1"), (2, "W2"), (3, "W3")])

    def test_cursor_search_continues_past_an_untitled_hit(self):
        value = json.loads(pagination.page(("W1", "W2"), "next"))
        value["results"][1].update(title=None)
        cursor = pagination.CursorSearchTests("runTest").make([
            (200, canonical_json_bytes(value), "*"), (200, pagination.page(("W3",)), "next"),
        ])
        self.addCleanup(cursor.doCleanups)
        first = cursor.acquire()
        replayed = cursor.replay(first.progress.result_artifact_hashes[-1])
        self.assertEqual(replayed.progress.next_request.cursor, "next")
        self.assertEqual([hit.title for hit in replayed.progress.pages[-1].hits], ["A bounded work", MARKER])
        cursor.acquire(first.progress.result_artifact_hashes[-1])
        self.assertEqual(len(cursor.transport.prepared_requests), 2)


if __name__ == "__main__":
    unittest.main()
