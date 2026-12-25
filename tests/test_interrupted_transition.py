"""Pause and interruption recovery of the built-in run kernel.

Every case runs in a temporary admitted copy of the project inputs. The
receipt is synthetic and grants no app, human, provider or scientific
authority; no private receipt of the real workspace is read.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys._scientist_one_test_runner = True  # type: ignore[attr-defined]

from scientist_one import orchestrator as kernel
from scientist_one.artifacts import ArtifactRegistry
from scientist_one.errors import (
    ArtifactCollisionError,
    ArtifactError,
    ScientistOneError,
)
from scientist_one.ledger import EventLedger
from scientist_one.orchestrator import ScientistOneOrchestrator
from scientist_one.recovery import RecoveryManager
from scientist_one.resources import ResourceAction, ResourceController
from scientist_one.roles import Role


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_RESOURCE_EVALUATE = ResourceController.evaluate


def prepare_root(parent: Path) -> Path:
    """Copy the exact public inputs into one newly created admitted root."""

    root = parent / "ScientistOne"
    for directory, pattern in (
        ("src/scientist_one", "*.py"),
        ("configs", "*.json"),
        ("fixtures/calibration", "*.json"),
    ):
        (root / directory).mkdir(parents=True)
        for source in (PROJECT_ROOT / directory).glob(pattern):
            shutil.copyfile(source, root / directory / source.name)
    (root / "scripts").mkdir()
    shutil.copyfile(
        PROJECT_ROOT / "scripts/scientist_one_cli.py",
        root / "scripts/scientist_one_cli.py",
    )
    (root / "state").mkdir()
    (root / "state/APP_SESSION_BOOTSTRAP.json").write_text(
        json.dumps(
            {
                "app_session_bootstrap": "PASS",
                "canonical_project_root": str(root.resolve()),
                "classification": "NEW_TEST_FIXTURE",
                "scientific_evidence": False,
                "bootstrap_checks": [
                    {"check": "synthetic_test_root", "result": "PASS"}
                ],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return root


class SyntheticRunTests(unittest.TestCase):
    """One fresh admitted root and an idle synthetic host for each case."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(prefix="interrupted-run-")
        self.addCleanup(directory.cleanup)
        self.root = prepare_root(Path(directory.name).resolve())
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

        def idle(controller, *args, **kwargs):
            return replace(
                ORIGINAL_RESOURCE_EVALUATE(controller, *args, **kwargs),
                action=ResourceAction.CONTINUE,
                reasons=(),
                checkpoint_required=False,
                accept_new_work=True,
                stop_budget=False,
                backoff_seconds=0.0,
            )

        for patcher in (
            mock.patch.object(ResourceController, "evaluate", idle),
            # The modules under test were loaded from the original checkout,
            # directly or by the captured test launcher; the temporary root
            # holds byte-identical copies.
            mock.patch.object(kernel, "_validate_loaded_project_modules"),
            mock.patch.object(kernel, "_validate_captured_source_attestation"),
            mock.patch.object(kernel, "_captured_project_root", return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.orchestrator = self.fresh("start")

    def fresh(self, *command: str) -> ScientistOneOrchestrator:
        """Model a new process: no in-memory state survives."""

        orchestrator = ScientistOneOrchestrator(self.root)
        orchestrator.set_command_context(
            ("python3", "-I", "-S", "-B", "scripts/scientist_one_cli.py", *command)
        )
        return orchestrator

    def advance_to(self, run_id: str, state: str) -> None:
        while self.manifest(run_id)["current_state"] != state:
            self.orchestrator.advance_once(run_id)

    def manifest(self, run_id: str) -> dict:
        return json.loads(
            (self.root / "runs" / run_id / "manifest.json").read_text("utf-8")
        )

    def events(self, run_id: str) -> tuple:
        ledger = EventLedger(self.root, Path("runs") / run_id / "events.jsonl")
        return ledger.assert_valid().events


    def decide(self, action: ResourceAction, *reasons: str):
        def refuse(controller, *args, **kwargs):
            return replace(
                ORIGINAL_RESOURCE_EVALUATE(controller, *args, **kwargs),
                action=action,
                reasons=reasons,
                checkpoint_required=False,
                accept_new_work=False,
                stop_budget=action is ResourceAction.STOP_BUDGET,
                backoff_seconds=1.0,
            )

        return mock.patch.object(ResourceController, "evaluate", refuse)


class PreflightPauseTests(SyntheticRunTests):
    def test_temporary_host_pressure_pauses_and_later_resumes(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "PREFLIGHT")
        before = self.manifest(run_id)
        for reasons in (
            ("MEMORY_SOFT_LIMIT_REACHED",),
            ("MEMORY_HARD_LIMIT_REACHED", "SEVERE_MEMORY_PRESSURE"),
            ("SEVERE_THERMAL_PRESSURE",),
            ("MEMORY_STATUS_UNAVAILABLE", "DISK_STATUS_UNAVAILABLE"),
        ):
            with self.subTest(reasons=reasons), self.decide(
                ResourceAction.PAUSE, *reasons
            ):
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["status"], "PAUSE")
                self.assertEqual(result["current_state"], "PREFLIGHT")
                self.assertIsNone(result["terminal_state"])
                self.assertIs(result["resumable"], True)
                self.assertEqual(result["safe_resume_command"][-1], run_id)
                self.assertEqual(
                    tuple(result["resource_decision"]["reasons"]), reasons
                )
                self.assertEqual(self.manifest(run_id), before)
        self.assertEqual(self.orchestrator.verify(run_id)["status"], "PASS")
        result = self.fresh("resume", run_id).advance_once(run_id)
        self.assertEqual(result["current_state"], "IDEATE")

    def test_demo_reports_the_pause(self) -> None:
        with self.decide(ResourceAction.PAUSE, "SEVERE_THERMAL_PRESSURE"):
            result = self.fresh("demo").demo()
        self.assertEqual(result["status"], "PAUSE")
        self.assertIsNone(result["package"])

    def test_hard_sticky_and_unexplained_refusals_stay_terminal(self) -> None:
        for action, reasons in (
            (ResourceAction.STOP_BUDGET, ("DISK_RESERVE_BREACH",)),
            (
                ResourceAction.STOP_BUDGET,
                ("DISK_RESERVE_BREACH", "MEMORY_SOFT_LIMIT_REACHED"),
            ),
            (ResourceAction.PAUSE, ("WORK_STALLED",)),
            (
                ResourceAction.PAUSE,
                ("MEMORY_SOFT_LIMIT_REACHED", "REPEATED_WORKER_CRASHES"),
            ),
            (ResourceAction.PAUSE, ()),
        ):
            with self.subTest(action=action.value, reasons=reasons):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "PREFLIGHT")
                with self.decide(action, *reasons):
                    result = self.orchestrator.advance_once(run_id)
                self.assertEqual(result["terminal_state"], "STOP_BUDGET")
                self.assertIs(result["resumable"], False)


class _Killed(BaseException):
    """Stop the process model at one point; no handler may swallow it."""


@contextlib.contextmanager
def kill(state: str, point: str):
    """Stop one stage at one durable write boundary of its transition."""

    artifact = ScientistOneOrchestrator._artifact
    record_event = EventLedger.record
    checkpoint = RecoveryManager.create_checkpoint
    admit = ScientistOneOrchestrator._bind_registered_control_artifact
    committed = []

    def artifact_cut(self, manifest, *args, **kwargs):
        value = artifact(self, manifest, *args, **kwargs)
        if point == "first artifact" and manifest["current_state"] == state:
            raise _Killed
        return value

    def record_cut(self, **event):
        source, destination = (
            getattr(event[key], "value", event[key])
            for key in ("state_before", "requested_state_after")
        )
        edge = source != destination
        named = source == state
        recovery = "interrupted_transition_recovery" in event["metadata"]
        if named and edge and point == "before event":
            raise _Killed
        if named and edge and point == "torn event":
            with open(self.path, "ab") as stream:
                stream.write(b'{"torn":')
            raise _Killed
        value = record_event(self, **event)
        if named and edge:
            committed.append(value)
            if point == "after event":
                raise _Killed
        rubric = event["reason"].startswith("freeze exact paper-readiness rubric")
        if point == "after rubric event" and rubric:
            raise _Killed
        if point == "after recovery event" and recovery and not edge:
            raise _Killed
        return value

    def checkpoint_cut(self, *args, **kwargs):
        if committed and point == "before external checkpoint":
            raise _Killed
        value = checkpoint(self, *args, **kwargs)
        if committed and point == "before manifest":
            raise _Killed
        return value

    def admit_cut(self, manifest, key, record):
        if point == "before rubric event" and key == "paper_readiness_rubric":
            raise _Killed
        return admit(self, manifest, key, record)

    with mock.patch.object(
        ScientistOneOrchestrator, "_artifact", artifact_cut
    ), mock.patch.object(EventLedger, "record", record_cut), mock.patch.object(
        RecoveryManager, "create_checkpoint", checkpoint_cut
    ), mock.patch.object(
        ScientistOneOrchestrator, "_bind_registered_control_artifact", admit_cut
    ):
        yield


class InterruptedTransitionTests(SyntheticRunTests):
    def interrupt(self, run_id: str, state: str, point: str) -> None:
        with kill(state, point), self.assertRaises(_Killed):
            self.fresh("resume", run_id).resume(run_id)

    def assert_pending(self, run_id: str) -> dict:
        before = self.manifest(run_id)
        status = self.fresh("status", run_id).status(run_id)
        self.assertEqual(status["status"], "INTERRUPTED_TRANSITION_PENDING")
        self.assertIs(status["resumable"], True)
        self.assertEqual(status["safe_resume_command"][-1], run_id)
        self.assertEqual(self.manifest(run_id), before)
        return status["interrupted_transition"]

    def recoveries(self, run_id: str) -> list[dict]:
        return [
            event.metadata["interrupted_transition_recovery"]
            for event in self.events(run_id)
            if "interrupted_transition_recovery" in event.metadata
        ]

    def assert_security_stop(self, run_id: str) -> None:
        self.assertNotEqual(
            self.status_name(run_id), "INTERRUPTED_TRANSITION_PENDING"
        )
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["current_state"], "STOP_SECURITY")
        self.assertIs(result["resumable"], False)

    def status_name(self, run_id: str) -> str:
        try:
            return self.fresh("status", run_id).status(run_id)["status"]
        except (kernel.OrchestrationError, ScientistOneError) as exc:
            return type(exc).__name__

    def test_early_stages_continue_from_every_write_boundary(self) -> None:
        run_id = self.fresh("demo").start()["run_id"]
        cuts = (
            ("CALIBRATE", "first artifact"),
            ("CALIBRATE", "before event"),
            ("CALIBRATE", "after event"),
            ("CHARTER", "before external checkpoint"),
            ("GROUND", "before manifest"),
            ("PROTOCOL", "after event"),
            ("PREFLIGHT", "before event"),
            ("PREFLIGHT", "after event"),
            ("IDEATE", "before event"),
            ("DISCOVER", "before event"),
            ("DISCOVER", "after event"),
        )
        for state, point in cuts:
            with self.subTest(state=state, point=point):
                self.interrupt(run_id, state, point)
                self.assertEqual(self.manifest(run_id)["current_state"], state)
                pending = self.assert_pending(run_id)
                self.assertEqual(
                    bool(pending["unprojected_events"]),
                    point not in {"first artifact", "before event"},
                )
        # The next owner, the resource-charged pilot, accepts the history.
        with kill("CONFIRM", "first artifact"), self.assertRaises(_Killed):
            self.fresh("resume", run_id).resume(run_id)
        manifest = self.manifest(run_id)
        self.assertEqual(manifest["current_state"], "CONFIRM")
        self.assertEqual(
            [item["kind"] for item in self.recoveries(run_id)],
            [
                "UNRECORDED_STAGE_EVIDENCE_REDERIVED",
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "UNRECORDED_STAGE_EVIDENCE_ADOPTED_NOT_REDERIVED",
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "UNRECORDED_STAGE_EVIDENCE_REDERIVED",
                "UNRECORDED_STAGE_EVIDENCE_REDERIVED",
                "COMMITTED_EVENT_ROLLED_FORWARD",
            ],
        )

    def test_late_stages_reach_the_verified_package(self) -> None:
        run_id = self.fresh("demo").start()["run_id"]
        for state, point in (
            ("CONFIRM", "after event"),
            ("CLAIMS", "first artifact"),
            ("CLAIMS", "after event"),
            ("WRITE", "before event"),
            ("WRITE", "before manifest"),
            ("AUDIT", "before rubric event"),
            ("AUDIT", "after rubric event"),
            ("AUDIT", "before event"),
            ("AUDIT", "after event"),
            ("RELEASE", "after event"),
        ):
            with self.subTest(state=state, point=point):
                self.interrupt(run_id, state, point)
                self.assert_pending(run_id)
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["terminal_state"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.orchestrator.verify(run_id)["status"], "PASS")
        package = self.orchestrator.package(run_id)
        self.assertIsNotNone(package["envelope_sha256"])
        self.assertGreaterEqual(len(self.recoveries(run_id)), 7)

    def test_interrupted_recovery_and_torn_append_are_recovered_once(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.interrupt(run_id, "CALIBRATE", "after event")
        self.interrupt(run_id, "CALIBRATE", "after recovery event")
        self.assertEqual(len(self.assert_pending(run_id)["unprojected_events"]), 2)
        self.interrupt(run_id, "CHARTER", "torn event")
        self.interrupt(run_id, "GROUND", "before event")
        receipts = self.recoveries(run_id)
        self.assertEqual(
            [item["kind"] for item in receipts],
            [
                "COMMITTED_EVENT_ROLLED_FORWARD",
                "UNRECORDED_STAGE_EVIDENCE_REDERIVED",
            ],
        )
        self.assertEqual(receipts[0]["event_id"], "event-0002")
        self.assertEqual(
            [item["logical_type"] for item in receipts[1]["artifacts"]],
            ["research_charter"],
        )
        self.assert_pending(run_id)

    def test_terminal_edges_are_completed_without_a_successor(self) -> None:
        brief = Path("reports/brief.md")
        (self.root / "reports").mkdir(exist_ok=True)
        (self.root / brief).write_text("Synthetic brief.\n", encoding="utf-8")
        for point in ("before event", "after event"):
            with self.subTest(point=point):
                run_id = self.orchestrator.start(brief=brief)["run_id"]
                self.interrupt(run_id, "CHARTER", point)
                self.assert_pending(run_id)
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["terminal_state"], "BLOCKED_EXTERNAL")
                self.assertEqual(
                    self.orchestrator.verify(run_id)["status"], "PASS"
                )
                self.assertEqual(
                    self.events(run_id)[-1].requested_state_after.value,
                    "BLOCKED_EXTERNAL",
                )

    def test_consumed_holdout_is_never_replayed_or_reinterpreted(self) -> None:
        for point, expected in (
            ("after event", "NEGATIVE_RESULT"),
            ("before event", "STOP_SCIENTIFIC_INVALIDITY"),
        ):
            with self.subTest(point=point):
                run_id = self.orchestrator.start(synthetic_scenario="null")["run_id"]
                self.interrupt(run_id, "CONFIRM", point)
                if point == "after event":
                    self.assert_pending(run_id)
                else:
                    self.assertEqual(self.status_name(run_id), "NEW_STUDY_REQUIRED")
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["terminal_state"], expected)
                self.assertEqual(self.recoveries(run_id), [])

    def tampered(self, point: str, change) -> None:
        """An otherwise recoverable interruption plus one foreign change."""

        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "CHARTER")
        self.interrupt(run_id, "CHARTER", point)
        self.assert_pending(run_id)
        change(run_id)
        self.assert_security_stop(run_id)
        self.assertEqual(self.recoveries(run_id), [])

    def test_altered_manifest_still_stops_security(self) -> None:
        def alter(field, value):
            def change(run_id):
                path = self.root / "runs" / run_id / "manifest.json"
                manifest = json.loads(path.read_text("utf-8"))
                manifest[field] = value
                path.write_text(json.dumps(manifest), encoding="utf-8")

            return change

        self.tampered("before event", alter("synthetic_scenario", "null"))
        self.tampered("before event", alter("created_at", "2020-01-01T00:00:00Z"))

    def test_altered_manifest_never_adopts_a_committed_event(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.interrupt(run_id, "CALIBRATE", "after event")
        self.assert_pending(run_id)
        path = self.root / "runs" / run_id / "manifest.json"
        original = path.read_text("utf-8")
        ledger = (self.root / "runs" / run_id / "events.jsonl").read_bytes()
        for field, value in (
            ("synthetic_scenario", "null"),
            ("created_at", "2020-01-01T00:00:00Z"),
            ("ledger_head_hash", "0" * 64),
            ("code_fingerprint", "0" * 64),
        ):
            with self.subTest(field=field):
                manifest = json.loads(original)
                manifest[field] = value
                path.write_text(json.dumps(manifest), encoding="utf-8")
                self.assertNotEqual(
                    self.status_name(run_id), "INTERRUPTED_TRANSITION_PENDING"
                )
                self.assertEqual(
                    (self.root / "runs" / run_id / "events.jsonl").read_bytes(),
                    ledger,
                )
        self.assert_security_stop(run_id)

    def test_altered_artifact_bytes_still_stop_security(self) -> None:
        for point in ("before event", "after event"):
            with self.subTest(point=point):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "CHARTER")
                self.interrupt(run_id, "CHARTER", point)
                self.assert_pending(run_id)
                registry = ArtifactRegistry(
                    self.root, Path("runs") / run_id / "registry"
                )
                record = next(
                    item
                    for item in registry.list_records()
                    if item.logical_type == "research_charter"
                )
                path = self.root / record.path
                path.chmod(0o600)
                path.write_bytes(
                    path.read_bytes().replace(b"demonstration", b"publication!!")
                )
                ledger = self.events(run_id)
                status = self.fresh("status", run_id).status(run_id)
                self.assertEqual(status["status"], "STOP_SECURITY")
                self.assertIs(status["resumable"], False)
                if point == "before event":
                    # A corrupt registry cannot publish even its stop report.
                    with self.assertRaises(ArtifactCollisionError):
                        self.fresh("resume", run_id).resume(run_id)
                else:
                    result = self.fresh("resume", run_id).resume(run_id)
                    self.assertEqual(result["status"], "STOP_SECURITY")
                    self.assertIs(result["resumable"], False)
                self.assertEqual(self.events(run_id), ledger)

    def test_unexpected_extra_event_still_stops_security(self) -> None:
        def change(run_id):
            manifest = self.manifest(run_id)
            EventLedger(self.root, Path("runs") / run_id / "events.jsonl").record(
                run_id=run_id,
                event_id=f"event-{manifest['event_count'] + 1:04d}",
                timestamp="2026-01-01T00:00:00Z",
                actor_role=Role.ORCHESTRATOR,
                state_before="CHARTER",
                requested_state_after="CHARTER",
                artifact_hashes=(),
                code_version=manifest["code_fingerprint"],
                configuration_hash=manifest["configuration_sha256"],
                dataset_identifiers=manifest["fixture_identifiers"],
                random_seeds=manifest["random_seeds"],
                reason="unexpected event",
                event_type="CHECKPOINT",
                metadata={"schema_version": "1.0"},
            )

        self.tampered("before event", change)

    def test_foreign_records_still_stop_security(self) -> None:
        def put(logical_type, **changes):
            def change(run_id):
                manifest = self.manifest(run_id)
                ArtifactRegistry(
                    self.root, Path("runs") / run_id / "registry"
                ).put_bytes(
                    b'{"foreign":true}\n',
                    **{
                        "logical_type": logical_type,
                        "origin": "Scientist-One built-in offline workflow",
                        "creator_role": Role.PROBLEM_INVESTIGATOR,
                        "creation_command": self.orchestrator.command_context,
                        "schema_version": "1.0",
                        "mime_type": "application/json",
                        "created_at": manifest["created_at"],
                        **changes,
                    },
                )

            return change

        self.tampered("before event", put("frozen_protocol"))
        self.tampered("before event", put("research_charter", origin="elsewhere"))

    def test_plausible_foreign_record_is_refused_by_rederivation(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "GROUND")
        ArtifactRegistry(self.root, Path("runs") / run_id / "registry").put_bytes(
            b'{"foreign":true}\n',
            logical_type="evidence_inventory",
            origin="Scientist-One built-in offline workflow",
            creator_role=Role.EVIDENCE_CURATOR,
            creation_command=self.orchestrator.command_context,
            mime_type="application/json",
            created_at=self.manifest(run_id)["created_at"],
        )
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["current_state"], "STOP_SECURITY")
        self.assertEqual(self.recoveries(run_id), [])


    def frozen_record(self, run_id: str, logical_type: str):
        registry = ArtifactRegistry(self.root, Path("runs") / run_id / "registry")
        return registry, next(
            item for item in registry.list_records() if item.logical_type == logical_type
        )

    def plant_preflight(self, run_id: str, change=lambda report: None) -> None:
        """Register a well-formed PASS report that no PREFLIGHT process wrote."""

        report = json.loads(json.dumps(self.orchestrator.preflight()))
        self.assertEqual(report["status"], "PASS")
        change(report)
        ArtifactRegistry(self.root, Path("runs") / run_id / "registry").put_bytes(
            kernel._canonical_bytes(report),
            logical_type="preflight_report",
            origin="Scientist-One built-in offline workflow",
            creator_role=Role.ORCHESTRATOR,
            creation_command=self.orchestrator.command_context,
            mime_type="application/json",
            created_at=self.manifest(run_id)["created_at"],
        )

    def test_saved_preflight_never_replaces_the_live_decision(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "PREFLIGHT")
        self.plant_preflight(run_id)
        self.assert_pending(run_id)
        before = self.manifest(run_id)
        with self.decide(ResourceAction.PAUSE, "SEVERE_MEMORY_PRESSURE"):
            result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["status"], "PAUSE")
        self.assertEqual(result["current_state"], "PREFLIGHT")
        self.assertEqual(self.manifest(run_id), before)
        with self.decide(ResourceAction.STOP_BUDGET, "DISK_RESERVE_BREACH"):
            result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["terminal_state"], "STOP_BUDGET")
        registry, record = self.frozen_record(run_id, "terminal_report")
        evidence = json.loads(registry.get_bytes(record.sha256))["evidence"]
        self.assertEqual(
            evidence["resource_decision"],
            {
                "action": "STOP_BUDGET",
                "reasons": ["DISK_RESERVE_BREACH"],
                "observation": "LIVE_ON_RESUME",
            },
        )
        self.assertEqual(
            [item["kind"] for item in self.recoveries(run_id)],
            ["UNRECORDED_STAGE_EVIDENCE_ADOPTED_NOT_REDERIVED"],
        )

    def test_live_refusal_of_adopted_preflight_survives_another_kill(self) -> None:
        for point in ("before event", "after event"):
            with self.subTest(point=point):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "PREFLIGHT")
                self.interrupt(run_id, "PREFLIGHT", "before event")
                with self.decide(ResourceAction.STOP_BUDGET, "DISK_RESERVE_BREACH"):
                    self.interrupt(run_id, "PREFLIGHT", point)
                    self.assert_pending(run_id)
                    result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["terminal_state"], "STOP_BUDGET")
                self.assertEqual(self.orchestrator.verify(run_id)["status"], "PASS")

    def test_saved_refusal_is_not_cleared_by_a_better_live_host(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "PREFLIGHT")
        with self.decide(ResourceAction.STOP_BUDGET, "DISK_RESERVE_BREACH"):
            self.interrupt(run_id, "PREFLIGHT", "before event")
        self.assert_pending(run_id)
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["terminal_state"], "STOP_BUDGET")

    def test_foreign_preflight_configuration_or_host_stops_security(self) -> None:
        def field(name):
            return lambda report: report.__setitem__(name, "0" * 64)

        def memory(report):
            report["hardware_profile"]["physical_memory_bytes"]["value"] = 1

        def no_profile(report):
            report["hardware_profile"] = {}

        def malformed_probe(report):
            report["hardware_profile"]["physical_cpu_count"] = "unknown"

        def malformed_status(report):
            report["hardware_profile"]["physical_cpu_count"]["status"] = ["ERROR"]

        def device(report):
            report["device_selection"]["selected"] = "other"

        for change in (
            field("resource_config_sha256"),
            field("resource_controller_config_sha256"),
            field("configuration_inventory_aggregate_sha256"),
            memory,
            no_profile,
            malformed_probe,
            malformed_status,
            device,
        ):
            with self.subTest(change=change):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "PREFLIGHT")
                self.plant_preflight(run_id, change)
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["current_state"], "STOP_SECURITY")
                self.assertEqual(self.recoveries(run_id), [])

    def test_changed_rubric_never_pairs_with_an_older_admission(self) -> None:
        path = self.root / "configs/paper_readiness_rubric.json"
        original = path.read_bytes()
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "AUDIT")
        for point in ("before rubric event", "after rubric event", "before event"):
            with self.subTest(point=point):
                self.interrupt(run_id, "AUDIT", point)
                self.assert_pending(run_id)
                path.write_bytes(original + b"\n")
                try:
                    self.assertNotEqual(
                        self.status_name(run_id), "INTERRUPTED_TRANSITION_PENDING"
                    )
                    # Ask the owner itself, without the configuration inventory
                    # check that also refuses this change.
                    manifest = self.manifest(run_id)
                    if "paper_readiness_rubric" in manifest["artifacts"]:
                        with self.assertRaisesRegex(
                            kernel.OrchestrationError, "differs from the admitted"
                        ):
                            self.orchestrator._admit_readiness_rubric(manifest)
                    else:
                        _, record = self.frozen_record(
                            run_id, "paper_readiness_rubric"
                        )
                        self.assertFalse(
                            self.orchestrator._expected_unrecorded_evidence(
                                manifest, record
                            )
                        )
                finally:
                    path.write_bytes(original)
        path.write_bytes(original + b"\n")
        self.assert_security_stop(run_id)

    def test_foreign_audit_authorities_stop_security(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "AUDIT")
        self.interrupt(run_id, "AUDIT", "before event")
        self.assert_pending(run_id)
        manifest = self.manifest(run_id)
        for name in (
            "paper_readiness_rubric", "r_check_authority", "r_check_authority_bundle",
        ):
            _, record = self.frozen_record(run_id, name)
            self.assertTrue(
                self.orchestrator._expected_unrecorded_evidence(manifest, record)
            )
            for field, value in (
                ("origin", "elsewhere"),
                ("creator_role", Role.PAPER_WRITER),
                ("creation_command", ("python3", "other.py")),
                ("schema_version", "other/v1"),
            ):
                with self.subTest(name=name, field=field):
                    changed = copy.copy(record)
                    object.__setattr__(changed, field, value)
                    self.assertFalse(
                        self.orchestrator._expected_unrecorded_evidence(
                            manifest, changed
                        )
                    )
        ArtifactRegistry(self.root, Path("runs") / run_id / "registry").put_bytes(
            b'{"evaluator_class":"E3","r_check":"R0"}\n',
            logical_type="r_check_authority",
            origin="elsewhere",
            creator_role=Role.ORCHESTRATOR,
            creation_command=("scientist-one", "resolve-r-check-authority"),
            schema_version="r-check-authority/v1",
            mime_type="application/json",
        )
        self.assert_security_stop(run_id)

    @contextlib.contextmanager
    def torn_publication(self, state: str, position: int):
        """Kill one stage between an object and its metadata."""

        real_publish = ArtifactRegistry._publish_immutable
        current = ScientistOneOrchestrator._artifact
        active = []
        seen = []

        def artifact(orchestrator, manifest, *args, **kwargs):
            active.append(manifest["current_state"] == state)
            try:
                return current(orchestrator, manifest, *args, **kwargs)
            finally:
                active.pop()

        def publish(registry, guard, relative, data):
            if (
                active
                and active[-1]
                and registry.metadata_path in relative.parents
            ):
                seen.append(relative)
                if len(seen) == position:
                    raise _Killed
            return real_publish(registry, guard, relative, data)

        with mock.patch.object(
            ScientistOneOrchestrator, "_artifact", artifact
        ), mock.patch.object(ArtifactRegistry, "_publish_immutable", publish):
            yield

    def test_torn_publication_of_any_stage_artifact_is_continued(self) -> None:
        for position in (1, 2):
            for look_first in (False, True):
                with self.subTest(position=position, look_first=look_first):
                    run_id = self.orchestrator.start()["run_id"]
                    with self.torn_publication("CALIBRATE", position):
                        with self.assertRaises(_Killed):
                            self.fresh("resume", run_id).resume(run_id)
                    if look_first and position == 2:
                        self.assert_pending(run_id)
                    self.interrupt(run_id, "CHARTER", "before event")
                    self.assertEqual(
                        self.manifest(run_id)["current_state"], "CHARTER"
                    )

    def test_rubric_adopted_before_a_second_kill_is_still_recognized(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "AUDIT")
        self.interrupt(run_id, "AUDIT", "before rubric event")
        self.interrupt(run_id, "AUDIT", "after event")
        self.assertEqual(self.manifest(run_id)["current_state"], "AUDIT")
        self.assert_pending(run_id)
        self.interrupt(run_id, "RELEASE", "after event")
        self.assert_pending(run_id)
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["terminal_state"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.orchestrator.verify(run_id)["status"], "PASS")

    def test_killed_package_command_is_continued(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "RELEASE")
        with kill("RELEASE", "after event"), self.assertRaises(_Killed):
            self.fresh("package", run_id).package(run_id)
        self.assert_pending(run_id)
        result = self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(result["terminal_state"], "READY_FOR_HUMAN_REVIEW")

    def test_committed_event_with_forged_evidence_stops_security(self) -> None:
        real = ScientistOneOrchestrator._artifact
        for state, name in (
            ("CHARTER", "research_charter"),
            ("IDEATE", "hypothesis_set"),
        ):
            def forge(self, manifest, logical_type, payload, *, target=name, **kwargs):
                if logical_type == target:
                    payload = {**payload, "forged": True}
                return real(self, manifest, logical_type, payload, **kwargs)

            with self.subTest(state=state):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, state)
                with mock.patch.object(ScientistOneOrchestrator, "_artifact", forge):
                    self.interrupt(run_id, state, "after event")
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["terminal_state"], "STOP_SECURITY")
                self.assertEqual(self.recoveries(run_id), [])

    def test_committed_preflight_still_needs_the_live_host(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "PREFLIGHT")
        self.interrupt(run_id, "PREFLIGHT", "after event")
        before = self.manifest(run_id)
        events = self.events(run_id)
        for action, reason in (
            (ResourceAction.PAUSE, "SEVERE_MEMORY_PRESSURE"),
            (ResourceAction.STOP_BUDGET, "DISK_RESERVE_BREACH"),
        ):
            with self.decide(action, reason):
                result = self.fresh("resume", run_id).resume(run_id)
            self.assertEqual(result["status"], "PAUSE")
            self.assertEqual(self.manifest(run_id), before)
            self.assertEqual(self.events(run_id), events)
        self.interrupt(run_id, "IDEATE", "before event")
        self.assertEqual(
            self.recoveries(run_id)[0]["content_basis"], "LIVE_PREFLIGHT_CHECKED"
        )

    def test_unanswered_host_probe_pauses_instead_of_stopping(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "PREFLIGHT")
        self.interrupt(run_id, "PREFLIGHT", "before event")
        before = self.manifest(run_id)
        collect = kernel.HardwareProfiler.collect

        def silent(profiler):
            profile = collect(profiler)
            return replace(
                profile,
                physical_cpu_count=replace(
                    profile.physical_cpu_count, value=None, status="ERROR"
                ),
            )

        with mock.patch.object(kernel.HardwareProfiler, "collect", silent):
            result = self.fresh("resume", run_id).resume(run_id)
            self.assertEqual(result["status"], "PAUSE")
            self.assertEqual(
                result["resource_decision"]["reasons"], ["HOST_IDENTITY_UNAVAILABLE"]
            )
            with self.decide(ResourceAction.PAUSE, "SEVERE_MEMORY_PRESSURE"):
                result = self.fresh("resume", run_id).resume(run_id)
            self.assertEqual(result["status"], "PAUSE")
        self.assertEqual(self.manifest(run_id), before)
        self.interrupt(run_id, "IDEATE", "before event")

    def test_probe_that_failed_before_the_kill_is_not_a_different_host(self) -> None:
        collect = kernel.HardwareProfiler.collect

        def silent(profiler):
            profile = collect(profiler)
            return replace(
                profile,
                physical_cpu_count=replace(
                    profile.physical_cpu_count, value=None, status="ERROR"
                ),
            )

        for point in ("before event", "after event"):
            with self.subTest(point=point):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "PREFLIGHT")
                with mock.patch.object(kernel.HardwareProfiler, "collect", silent):
                    self.interrupt(run_id, "PREFLIGHT", point)
                self.interrupt(run_id, "IDEATE", "before event")
                self.assertEqual(self.manifest(run_id)["current_state"], "IDEATE")

    def test_committed_refusal_is_kept_without_repeating_its_stage(self) -> None:
        real = ScientistOneOrchestrator.verify

        def refuse(orchestrator, run_id):
            return {**real(orchestrator, run_id), "status": "FAIL"}

        for state in ("CHARTER", "PREFLIGHT", "DISCOVER"):
            with self.subTest(state=state):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, state)
                with mock.patch.object(ScientistOneOrchestrator, "verify", refuse):
                    self.interrupt(run_id, state, "after event")
                registry = ArtifactRegistry(
                    self.root, Path("runs") / run_id / "registry"
                )
                records = registry.list_records()
                events = self.events(run_id)
                self.assertEqual(
                    events[-1].requested_state_after.value, "STOP_SECURITY"
                )
                result = self.fresh("resume", run_id).resume(run_id)
                self.assertEqual(result["terminal_state"], "STOP_SECURITY")
                self.assertEqual(registry.list_records(), records)
                self.assertEqual(self.events(run_id), events)
                self.assertEqual(self.orchestrator.verify(run_id)["status"], "PASS")

    def test_committed_stop_never_carries_forged_stage_evidence(self) -> None:
        for destination, reason in (
            ("STOP_SECURITY", "semantic verification refused resume"),
            ("STOP_SCIENTIFIC_INVALIDITY", kernel._RECOVERY_REFUSED_REASON),
        ):
            with self.subTest(destination=destination):
                run_id = self.orchestrator.start()["run_id"]
                self.advance_to(run_id, "CHARTER")
                forger = self.fresh("resume", run_id)
                manifest = self.manifest(run_id)
                forger._artifact(
                    manifest,
                    "research_charter",
                    {"forged": True},
                    creator=Role.PROBLEM_INVESTIGATOR.value,
                )
                forger._queue_terminal(manifest, destination, reason, evidence={})
                with kill("CHARTER", "after event"), self.assertRaises(_Killed):
                    forger._transition_terminal(manifest)
                self.fresh("resume", run_id).resume(run_id)
                self.assertNotIn(
                    "research_charter", self.manifest(run_id)["artifacts"]
                )
                self.assertEqual(self.orchestrator.verify(run_id)["status"], "FAIL")

    def test_recheck_of_a_committed_step_never_adds_evidence(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "CHARTER")
        self.interrupt(run_id, "CHARTER", "after event")
        fresh = self.fresh("resume", run_id)
        manifest = self.manifest(run_id)
        interrupted = fresh._interrupted_transition(manifest)
        self.assertEqual(len(interrupted["events"]), 1)
        registry, _ = self.frozen_record(run_id, "research_charter")
        tree = lambda: sorted(  # noqa: E731
            str(path) for path in (self.root / "runs" / run_id).rglob("*")
        )
        records, files = registry.list_records(), tree()
        artifact = ScientistOneOrchestrator._artifact

        def changed(orchestrator, manifest, logical_type, payload, **kwargs):
            return artifact(
                orchestrator, manifest, logical_type, {**payload, "extra": 1}, **kwargs
            )

        with mock.patch.object(
            ScientistOneOrchestrator, "_artifact", changed
        ), self.assertRaisesRegex(
            kernel._InterruptedEvidenceMismatch, "committed step has no"
        ):
            fresh._recheck_committed_stage(manifest, interrupted)
        self.assertEqual(registry.list_records(), records)
        self.assertEqual(tree(), files)

    def test_failed_registry_recovery_refuses_the_whole_command(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        with self.torn_publication("CALIBRATE", 2), self.assertRaises(_Killed):
            self.fresh("resume", run_id).resume(run_id)
        before = self.manifest(run_id)
        events = self.events(run_id)
        real = ArtifactRegistry.quarantine_incomplete

        def fail_after_moving(registry, **kwargs):
            error = ArtifactError("registry namespace changed")
            error.quarantined_paths = real(registry, **kwargs)
            raise error

        with mock.patch.object(
            ArtifactRegistry, "quarantine_incomplete", fail_after_moving
        ), self.assertRaisesRegex(kernel.OrchestrationError, "recovery failed"):
            self.fresh("resume", run_id).resume(run_id)
        self.assertEqual(self.manifest(run_id), before)
        self.assertEqual(self.events(run_id), events)

    def test_refused_recovery_is_never_classified_as_interrupted(self) -> None:
        run_id = self.orchestrator.start()["run_id"]
        self.advance_to(run_id, "CHARTER")
        self.interrupt(run_id, "CHARTER", "before event")
        registry, record = self.frozen_record(run_id, "bootstrap_receipt")
        (self.root / record.metadata_path).unlink()
        self.assert_security_stop_or_refusal(run_id)
        self.assertFalse((self.root / record.metadata_path).exists())
        self.assertEqual(self.recoveries(run_id), [])

    def assert_security_stop_or_refusal(self, run_id: str) -> None:
        self.assertNotEqual(
            self.status_name(run_id), "INTERRUPTED_TRANSITION_PENDING"
        )
        try:
            result = self.fresh("resume", run_id).resume(run_id)
        except ScientistOneError:
            return  # a corrupt registry cannot publish even its stop report
        self.assertEqual(result["status"], "STOP_SECURITY")


if __name__ == "__main__":
    unittest.main()
