"""Alias requests admit only their own validly dated snapshot."""
from __future__ import annotations

import tempfile
import unittest

from scientist_one.artifacts import ArtifactRegistry
from scientist_one.provider_verification import (
    MODEL_PROVIDER_CUSTODY_SCHEMA_V1,
    require_provider_verifier,
)
from scientist_one.providers import (
    ModelResponseError,
    ModelRunStatus,
    OpenAIResponsesConfig,
    OpenAIResponsesProvider,
    parse_responses_envelope,
)
from scientist_one.security import safe_json_loads
from tests.test_external_providers import (
    digest,
    invocation,
    openai_envelope,
    openai_provider,
    output_schema,
)

SNAPSHOT = "gpt-5-2025-08-07"
FOREIGN = (
    "gpt-5-mini", "gpt-5-mini-2025-08-07", "gpt-5-2025-13-07", "gpt-5-2025-02-30",
    "gpt-5-0000-01-01", "gpt-5-20250807", "gpt-5-2025-08-07-preview", "gpt-5-2025-08-07\n",
    "gpt-5-2025-08-07-2025-08-08", "gpt-5--2025-08-07", "gpt-2025-08-07", "GPT-5-2025-08-07",
    "gpt-5-2025-08-0\u0667",
)


class OpenAIModelIdentityTests(unittest.TestCase):
    def invoke(self, returned, *, requested="gpt-5"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        registry = ArtifactRegistry(directory.name)
        provider, _ = openai_provider(openai_envelope(model=returned), registry=registry)
        if requested != "gpt-5":
            provider = OpenAIResponsesProvider(
                provider.gateway, config=OpenAIResponsesConfig(allowed_models=(requested,)),
            )
        return provider.invoke(invocation(model=requested)), registry

    def test_alias_accepts_and_records_its_exact_dated_snapshot(self):
        result, registry = self.invoke(SNAPSHOT)
        self.assertEqual(result.status, ModelRunStatus.COMPLETED)
        self.assertEqual((result.model_requested, result.model_returned), ("gpt-5", SNAPSHOT))
        output = next(value for value in result.artifacts if value.logical_type == "model_output")
        retained = safe_json_loads(registry.get_bytes(output.sha256))
        self.assertEqual(retained["model_requested"], "gpt-5")
        self.assertEqual(retained["model_returned"], SNAPSHOT)

    def test_other_models_are_refused_with_an_identity_label(self):
        for returned in FOREIGN:
            with self.subTest(returned=returned):
                result, registry = self.invoke(returned)
                self.assertEqual(result.status, ModelRunStatus.INVALID_RESPONSE)
                self.assertEqual(result.error_code, "MODEL_IDENTITY_MISMATCH")
                self.assertIsNone(result.output)
                receipt = safe_json_loads(registry.get_bytes(result.terminal_receipt.sha256))
                self.assertEqual(receipt["failure_class"], "MODEL_IDENTITY_MISMATCH")
                self.assertEqual(receipt["failure_stage"], "MODEL_IDENTITY_VALIDATION")

    def test_dated_request_admits_only_that_snapshot(self):
        self.assertEqual(self.invoke(SNAPSHOT, requested=SNAPSHOT)[0].status, ModelRunStatus.COMPLETED)
        for returned in ("gpt-5", "gpt-5-2025-08-08", f"{SNAPSHOT}-2025-08-08"):
            with self.subTest(returned=returned):
                self.assertEqual(self.invoke(returned, requested=SNAPSHOT)[0].error_code,
                                 "MODEL_IDENTITY_MISMATCH")

    def test_envelope_helper_and_closed_verifier_share_the_rule(self):
        def parse(model):
            return parse_responses_envelope(
                safe_json_loads(openai_envelope(model=model)), expected_model="gpt-5",
                output_schema=output_schema(), maximum_output_bytes=1024,
            )

        self.assertEqual(parse(SNAPSHOT).model_returned, SNAPSHOT)
        with self.assertRaises(ModelResponseError):
            parse("gpt-5-mini")
        projection = require_provider_verifier(
            "openai", MODEL_PROVIDER_CUSTODY_SCHEMA_V1,
        ).parse_and_project_response(
            raw_bytes=openai_envelope(model=SNAPSHOT), requested_model="gpt-5",
            output_schema=output_schema(), maximum_output_bytes=4096,
            expected_request_id=digest("request"),
        )
        self.assertEqual(projection.model_returned, SNAPSHOT)


if __name__ == "__main__":
    unittest.main()
