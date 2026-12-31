"""Offline regression tests for the active dependency subset guard."""
import importlib.metadata
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "verify_maintenance_dependencies", ROOT / "scripts/verify_maintenance_dependencies.py"
)
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


class MaintenanceDependencyTests(unittest.TestCase):
    def setUp(self):
        self.versions = {"aiohttp": "3.14.5", "pyarrow": "16.1.0", "Werkzeug": "3.1.9",
                         "urllib3": "2.8.1", "Pillow": "13.0.0", "mpmath": "1.3.0"}

    def version(self, name):
        if name in self.versions:
            return self.versions[name]
        raise importlib.metadata.PackageNotFoundError(name)

    def verify(self, profile, python_minor=11):
        with patch.object(GUARD.sys, "version_info", (3, python_minor)), \
                patch.object(GUARD.importlib.metadata, "version", side_effect=self.version):
            return GUARD.verify(profile)

    def test_exact_profiles_and_python_specific_pillow(self):
        self.assertEqual(self.verify("ml")["versions"], self.versions)
        self.assertEqual(self.verify("notebook")["versions"], self.versions)
        self.versions["Pillow"] = "12.3.0"
        self.assertEqual(self.verify("ml", 10)["versions"]["Pillow"], "12.3.0")
        with self.assertRaisesRegex(ValueError, "Pillow"):
            self.verify("ml", 11)

    def test_demo_optional_uninstalled_subset_and_required_failure(self):
        self.versions = {"Pillow": "13.0.0", "mpmath": "1.3.0"}
        report = self.verify("demo")
        self.assertIsNone(report["versions"]["aiohttp"])
        self.assertFalse(report["gitpython_installed"])
        self.assertFalse(report["complete_environment_lock"])
        with self.assertRaisesRegex(ValueError, "missing"):
            self.verify("ml")
        self.versions["Pillow"] = "10.0.1"
        with self.assertRaisesRegex(ValueError, "Pillow"):
            self.verify("demo")

    def test_unexpected_gitpython_and_unsupported_runtime_refused(self):
        self.versions["GitPython"] = "3.1.37"
        with self.assertRaisesRegex(ValueError, "GitPython"):
            self.verify("ml")
        with self.assertRaisesRegex(ValueError, "Python"):
            self.verify("ml", 12)

    def test_constraint_consumers_and_direct_pyarrow_pin(self):
        txt = (ROOT / "requirements" / "maintenance-constraints.txt").read_text()
        self.assertIn("Pillow==12.3.0 ; python_version == '3.10'", txt)
        self.assertIn("Pillow==13.0.0 ; python_version == '3.11'", txt)
        for name, value in self.versions.items():
            self.assertIn(f"{name}=={value}", txt)
        self.assertIn('"pyarrow==16.1.0"', (ROOT / "pyproject.toml").read_text())
        self.assertIn("-c requirements/maintenance-constraints.txt", (ROOT / "requirements.txt").read_text())
        for name in ("ci.yml", "ml-split-smoke.yml", "demo-smoke.yml", "reproducibility-fixture.yml"):
            workflow = (ROOT / ".github" / "workflows" / name).read_text()
            self.assertIn("-c requirements/maintenance-constraints.txt", workflow)
            self.assertIn("scripts/verify_maintenance_dependencies.py", workflow)
