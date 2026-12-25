"""Pause and interruption recovery of the built-in run kernel.

Every case runs in a temporary admitted copy of the project inputs. The
receipt is synthetic and grants no app, human, provider or scientific
authority; no private receipt of the real workspace is read.
"""

from __future__ import annotations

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
from scientist_one.ledger import EventLedger
from scientist_one.orchestrator import ScientistOneOrchestrator
from scientist_one.resources import ResourceAction, ResourceController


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
            # The modules under test were loaded from the original checkout;
            # the temporary root holds byte-identical copies.
            mock.patch.object(kernel, "_validate_loaded_project_modules"),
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


class PreflightPauseTests(SyntheticRunTests):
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


if __name__ == "__main__":
    unittest.main()
