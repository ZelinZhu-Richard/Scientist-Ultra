"""Captured-package regression controls using disposable child projects."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import textwrap
import unittest

from tests import test_isolated_launchers as fixtures


class CapturedPackageTests(unittest.TestCase):
    def test_missing_package_marker_refuses_before_test_execution(self):
        root = self.project('''
            raise AssertionError("test must not be imported")
        ''')
        (root / "tests/__init__.py").unlink()
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("test package must contain __init__.py", completed.stderr)
        self.assertNotIn("test must not be imported", completed.stderr)

    def test_preexisting_public_package_or_child_refuses_discovery(self):
        root = self.project('''
            raise AssertionError("test must not be imported")
        ''')
        observed = fixtures._isolated_launcher_probe('''
            from pathlib import Path
            import types
            root = Path(sys.argv[2]).resolve(strict=True)
            launcher, source, identity = namespace["_canonical_regular_file"](
                root / "scripts/scientist_one_cli.py")
            tree = namespace["_CapturedTree"](root, launcher, source, identity, capture_tests=True)
            refused = {}
            for name in ("tests", "tests.foreign"):
                sys.modules[name] = types.ModuleType(name)
                try:
                    namespace["_load_captured_test_suite"](tree)
                except SystemExit as error:
                    refused[name] = str(error)
                finally:
                    sys.modules.pop(name, None)
            print(json.dumps(refused))
        ''', str(root))
        self.assertEqual(set(observed), {"tests", "tests.foreign"})
        for refusal in observed.values():
            self.assertIn("captured test namespace already existed", refusal)

    def test_audit_dispatch_captures_package_without_executing_it(self):
        root = self.project('''
            raise AssertionError("tests must not execute in audit parent")
        ''')
        (root / "tests/__init__.py").write_text(
            'raise AssertionError("package must not execute in audit parent")\n')
        # This is a disposable stub exercising dispatcher wiring, NOT an audit.
        (root / "src/scientist_one/audit.py").write_text(
            'import sys\n'
            'class StubAudit:\n'
            '    passed = True\n'
            '    snapshot_digest = "stub-not-a-real-audit"\n'
            '    file_count = 0\n'
            '    total_bytes = 0\n'
            '    findings = ()\n'
            '    lockfiles = ()\n'
            '    unresolved_finding_count = 0\n'
            '    def as_json(self): return "{}"\n'
            'def audit_project(root):\n'
            '    assert not any(n == "tests" or n.startswith("tests.") for n in sys.modules)\n'
            '    return StubAudit()\n'
            'def require_current_audit(*args, **kwargs):\n'
            '    assert not any(n == "tests" or n.startswith("tests.") for n in sys.modules)\n')
        completed = fixtures._run_launcher(root, "audit-project", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        self.assertIn("snapshot_digest=stub-not-a-real-audit", completed.stdout)
        self.assertEqual((root / "reports/final_audit.json").read_text(), "{}")

    def test_selected_module_is_bound_on_the_real_parent_package(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_normal_self_import(self):
                    import sys
                    import tests.test_probe
                    self.assertIs(tests.test_probe, sys.modules[__name__])
                    self.assertIs(tests.test_probe.ProbeTests, type(self))
        ''')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        report = json.loads((root / "reports/test_results.json").read_text())
        self.assertEqual(completed.returncode, 0,
                         completed.stderr or report.get("output") or completed.stdout)
        self.assertTrue(report["successful"])
        self.assertEqual(report["tests_run"], 1)

    def test_support_module_cannot_be_selected_as_direct_worker(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        (root / "tests/provider_fixtures.py").write_text('VALUE = "support"\n')
        (root / "tests/pmc_wire_fixtures.py").write_text(
            'VALUE = "pmc-wire-support"\n'
        )
        for module in (
            "tests",
            "tests.provider_fixtures",
            "tests.pmc_wire_fixtures",
        ):
            with self.subTest(module=module):
                completed = fixtures._run_launcher(root, "__captured-test-module__", module)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("selected a non-runnable module", completed.stderr)
                self.assertFalse((root / "reports/test_results.json").exists())

    def test_reexported_support_testclass_is_not_silently_filtered(self):
        root = self.project('''
            import unittest
            from tests.provider_fixtures import ForeignTests
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        (root / "tests/provider_fixtures.py").write_text(
            'import unittest\nclass ForeignTests(unittest.TestCase):\n'
            '    def test_foreign(self): pass\n')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("captured unittest discovery differs from its static inventory", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())

    def test_late_finder_removal_refuses_final_report(self):
        root = self.project('''
            import sys
            import tests
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_remove_finder(self):
                    sys.meta_path.remove(tests.__loader__)
        ''')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("captured-test loader was replaced", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())

    def add_module(self, root, name, source):
        (root / "tests" / (name + ".py")).write_text(
            textwrap.dedent(source), encoding="utf-8")

    def run_failing_suite(self, root):
        completed = fixtures._run_launcher(root, "test-suite", timeout=60)
        self.assertEqual(completed.returncode, 1, completed.stderr or completed.stdout)
        report = json.loads((root / "reports/test_results.json").read_text())
        self.assertFalse(report["successful"])
        modules = {row["module_name"]: row
                   for row in report["worker_isolation"]["modules"]}
        return completed, report, modules

    def test_class_setup_error_fails_its_module_and_later_modules_still_run(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        self.add_module(root, "test_a_broken", '''
            from pathlib import Path
            import unittest
            class BrokenTests(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    Path("reports/absent-private-capture.json").read_bytes()
                def test_first(self): pass
                def test_second(self): pass
            class HealthyTests(unittest.TestCase):
                def test_third(self): pass
        ''')
        completed, report, modules = self.run_failing_suite(root)
        self.assertEqual(set(modules), {"tests.test_a_broken", "tests.test_probe"})
        broken = modules["tests.test_a_broken"]
        self.assertFalse(broken["successful"])
        self.assertEqual((broken["tests_run"], broken["errors"]), (1, 1))
        prefix = "tests.test_a_broken.BrokenTests."
        self.assertEqual(broken["not_run_test_ids"],
                         [prefix + "test_first", prefix + "test_second"])
        self.assertTrue(modules["tests.test_probe"]["successful"])
        self.assertEqual(modules["tests.test_probe"]["not_run_test_ids"], [])
        self.assertEqual((report["tests_run"], report["errors"], report["not_run"]), (2, 1, 2))
        self.assertEqual(report["fixture_failed_modules"], ["tests.test_a_broken"])
        detail, = report["error_details"]
        self.assertIn("setUpClass", detail["test"])
        self.assertIn("absent-private-capture.json", detail["traceback"])
        self.assertIn("test_first ... not run", completed.stdout)
        self.assertIn("fixture_failed_modules=tests.test_a_broken", completed.stdout)

    def test_module_level_fixture_errors_are_reported_and_never_pass(self):
        body = '''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        '''
        root = self.project(body)
        ordinary = textwrap.dedent(body)
        for name, source in (
            ("test_a_import", "raise RuntimeError('broken import')\n" + ordinary),
            ("test_b_setup", ordinary + "def setUpModule(): raise RuntimeError('broken setup')\n"),
            ("test_c_teardown", ordinary + "def tearDownModule(): raise RuntimeError('broken teardown')\n"),
            ("test_d_missing", "import scientist_one.absent\n" + ordinary),
        ):
            self.add_module(root, name, source)
        _completed, report, modules = self.run_failing_suite(root)
        self.assertEqual(len(modules), 5)
        for name, not_run in (("test_a_import", 1), ("test_b_setup", 1),
                              ("test_c_teardown", 0), ("test_d_missing", 1)):
            with self.subTest(module=name):
                row = modules["tests." + name]
                self.assertFalse(row["successful"])
                self.assertEqual(row["errors"], 1)
                self.assertEqual(len(row["not_run_test_ids"]), not_run)
                self.assertEqual(row["tests_run"], 1 - not_run)
        self.assertTrue(modules["tests.test_probe"]["successful"])
        self.assertEqual(report["not_run"], 3)
        details = "".join(item["traceback"] for item in report["error_details"])
        for expected in ("broken import", "broken setup", "broken teardown",
                         "module was not captured: scientist_one.absent"):
            self.assertIn(expected, details)

    def test_setup_skip_is_an_explicit_skip_with_its_reason(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("private capture reports/example.json is absent")
                def test_first(self): pass
                def test_second(self): pass
            class RunningTests(unittest.TestCase):
                def test_third(self): pass
        ''')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        report = json.loads((root / "reports/test_results.json").read_text())
        self.assertEqual((report["tests_run"], report["skipped"], report["not_run"]), (3, 2, 0))
        self.assertEqual(
            report["output"].count("skipped 'private capture reports/example.json is absent'"), 2)

    def test_marking_setup_failed_without_a_fixture_error_is_refused(self):
        root = self.project('''
            import unittest
            class AlphaTests(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("legitimate skip of this class only")
                def test_value(self): pass
            class ProbeTests(unittest.TestCase):
                def test_a_hides_the_rest(self):
                    type(self)._classSetupFailed = True
                def test_b_would_fail(self): self.fail("hidden")
        ''')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("omitted tests without a fixture failure", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())

    def test_fresh_clone_without_reports_directory_publishes_both_reports(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        for command, name in (("test-suite", "test_results.json"),
                              ("audit-project", "final_audit.json")):
            with self.subTest(command=command):
                shutil.rmtree(root / "reports")
                completed = fixtures._run_launcher(root, command, timeout=60)
                self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
                self.assertEqual([path.name for path in (root / "reports").iterdir()], [name])

    def test_fresh_clone_suite_provides_the_ignored_temporary_directory(self):
        root = self.project('''
            import tempfile
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self):
                    with tempfile.TemporaryDirectory(dir=".scientist-one-build/tmp"):
                        pass
        ''')
        self.assertFalse((root / ".scientist-one-build").exists())
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        elsewhere = root.parent / "outside"
        elsewhere.mkdir()
        shutil.rmtree(root / ".scientist-one-build")
        (root / ".scientist-one-build").symlink_to(elsewhere)
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertEqual(completed.returncode, 1)
        self.assertIn(".scientist-one-build/tmp directory is unavailable or unsafe",
                      completed.stderr)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_unusable_report_destination_is_refused_before_any_work(self):
        root = self.project('''
            from pathlib import Path
            import unittest
            Path("module-was-executed").touch()
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        audit = root / "src/scientist_one/audit.py"
        audit.write_text(
            audit.read_text(encoding="utf-8")
            + "\n_real_audit_project = audit_project\n"
              "def audit_project(root):\n"
              "    Path('audit-was-executed').touch()\n"
              "    return _real_audit_project(root)\n",
            encoding="utf-8")
        reports, elsewhere = root / "reports", root.parent / "elsewhere"
        elsewhere.mkdir()
        reports.rmdir()
        for command, target, marker in (
            ("test-suite", "test_results.json", "module-was-executed"),
            ("audit-project", "final_audit.json", "audit-was-executed"),
        ):
            for label, arrange, restore, message in (
                ("symlink", lambda: reports.symlink_to(elsewhere), reports.unlink,
                 "unavailable or unsafe"),
                ("file", reports.touch, reports.unlink, "unavailable or unsafe"),
                ("target directory", lambda: (reports / target).mkdir(parents=True),
                 lambda: shutil.rmtree(reports), "target is not a regular file"),
            ):
                with self.subTest(command=command, label=label):
                    arrange()
                    completed = fixtures._run_launcher(root, command, timeout=30)
                    restore()
                    self.assertEqual(completed.returncode, 1)
                    self.assertIn(message, completed.stderr)
                    self.assertNotIn("Traceback", completed.stderr)
                    self.assertFalse((root / marker).exists())
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_unknown_support_file_is_not_captured(self):
        root = self.project('''
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_value(self): pass
        ''')
        (root / "tests/unapproved_support.py").write_text('VALUE = "unknown"\n')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("unexpected Scientist-One test entry: unapproved_support.py", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())

    def project(self, source):
        temporary = tempfile.TemporaryDirectory(prefix="captured-package-root-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "ScientistOne"
        fixtures._single_test_project(root, source)
        self.assertEqual((root / "scripts/scientist_one_cli.py").read_bytes(),
                         fixtures.LAUNCHER.read_bytes())
        return root

    def test_support_testcase_is_attested_but_never_selected_or_counted(self):
        root = self.project('''
            import unittest
            from tests import provider_fixtures
            class ProbeTests(unittest.TestCase):
                def test_value(self):
                    self.assertEqual(provider_fixtures.VALUE, "captured")
        ''')
        support = root / "tests/provider_fixtures.py"
        support.write_text(
            'import unittest\nVALUE = "captured"\n'
            'class NotSelected(unittest.TestCase):\n'
            '    def test_not_a_worker(self):\n'
            '        raise AssertionError("support class selected")\n', encoding="utf-8")
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        report = json.loads((root / "reports/test_results.json").read_text())
        self.assertEqual(report["tests_run"], 1)
        self.assertEqual(report["worker_isolation"]["module_count"], 1)
        worker = report["worker_isolation"]["modules"][0]
        self.assertEqual(worker["test_ids"], ["tests.test_probe.ProbeTests.test_value"])
        loaded = {row["module_name"]: row["sha256"] for row in worker["loaded_test_modules"]}
        self.assertEqual(set(loaded), {"tests", "tests.test_probe", "tests.provider_fixtures"})
        self.assertEqual(loaded["tests.provider_fixtures"], hashlib.sha256(support.read_bytes()).hexdigest())
        self.assertEqual({row["path"] for row in report["test_source_attestation"]["entries"]},
                         {"tests/__init__.py", "tests/test_probe.py", "tests/provider_fixtures.py"})

    def test_unused_captured_support_drift_prevents_report_publication(self):
        root = self.project('''
            from pathlib import Path
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_change_unused_support(self):
                    sibling = Path(__file__).with_name("provider_fixtures.py")
                    sibling.write_text("VALUE = 2\\n", encoding="utf-8")
        ''')
        (root / "tests/provider_fixtures.py").write_text("VALUE = 1\n", encoding="utf-8")
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("test source identity changed after capture: provider_fixtures.py", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())

    def test_module_teardown_first_import_uses_still_active_captured_finder(self):
        root = self.project('''
            import sys
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_before_late_import(self):
                    self.assertNotIn("tests.provider_fixtures", sys.modules)
            def tearDownModule():
                from tests import provider_fixtures
                package = sys.modules["tests"]
                assert provider_fixtures.VALUE == "late-captured"
                assert provider_fixtures.__loader__ is package.__loader__
                assert sys.meta_path[1] is package.__loader__
                assert package.__path__ == []
                assert provider_fixtures.__cached__ is None
        ''')
        (root / "tests/provider_fixtures.py").write_text('VALUE = "late-captured"\n', encoding="utf-8")
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        report = json.loads((root / "reports/test_results.json").read_text())
        self.assertEqual(report["tests_run"], 1)
        worker = report["worker_isolation"]["modules"][0]
        self.assertEqual({row["module_name"] for row in worker["loaded_test_modules"]},
                         {"tests", "tests.test_probe", "tests.provider_fixtures"})

    def test_captured_package_initializer_drift_prevents_report_publication(self):
        root = self.project('''
            from pathlib import Path
            import tests
            import unittest
            class ProbeTests(unittest.TestCase):
                def test_change_initializer_after_capture(self):
                    marker = Path(tests.__file__)
                    marker.write_text(marker.read_text() + "# changed\\n", encoding="utf-8")
        ''')
        completed = fixtures._run_launcher(root, "test-suite", timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("test source identity changed after capture: __init__.py", completed.stderr)
        self.assertFalse((root / "reports/test_results.json").exists())
