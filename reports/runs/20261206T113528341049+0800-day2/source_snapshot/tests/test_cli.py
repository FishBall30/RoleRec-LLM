"""Subprocess checks for local synthetic CLI runs and evidence protection.

These tests never download data or run the full MovieLens dataset. Any fixture
created beneath data/raw is synthetic and lives in an automatically removed,
test-owned temporary directory.
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "data" / "samples" / "synthetic-ml1m"
SCRIPTS = ("prepare_data.py", "run_baseline.py")
SPLIT_ID_FILES = (
    "train.ids.txt",
    "val.ids.txt",
    "test.ids.txt",
    "excluded.train_cold.ids.txt",
    "excluded.val_test_cold.ids.txt",
    "excluded.test_val_cold.ids.txt",
)


class PipelineCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory(prefix="rolerec-cli-")
        self.addCleanup(self.temporary_directory.cleanup)
        self.workspace = Path(self.temporary_directory.name)
        self.cwd = self.workspace / "unrelated-working-directory"
        self.cwd.mkdir()

    def invoke(self, script, output, *extra, cwd=None):
        command = [sys.executable, "-B", str(ROOT / "scripts" / script),
                   "--output", str(output), *map(str, extra)]
        return subprocess.run(
            command,
            cwd=cwd if cwd is not None else self.cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )

    def assert_success(self, result, output):
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        self.assertTrue((output / "summary.json").is_file())
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(result.stdout), summary)
        self.assertEqual(summary["mode"], "synthetic")
        self.assertIs(summary["is_model_training"], False)
        self.assertIs(summary["input_unchanged_during_run"], True)
        self.assertIs(summary["split"]["accounting_balanced"], True)
        self.assertTrue(all(summary["split"]["checks"].values()))
        for filename in SPLIT_ID_FILES:
            self.assertTrue((output / "split" / filename).is_file(), filename)
        self.assertTrue((output / "split" / "cold_items.json").is_file())
        self.assertTrue((output / "split" / "summary.json").is_file())
        return summary

    def assert_rejected_without_summary(self, result, output):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse((output / "summary.json").exists())
        self.assertTrue(result.stderr.strip(), "A rejected CLI call must provide a diagnostic.")

    @staticmethod
    def file_bytes(directory):
        return {str(path.relative_to(directory)): path.read_bytes()
                for path in directory.rglob("*") if path.is_file()}

    def copy_synthetic(self, target, *, provenance=True):
        target.mkdir(parents=True, exist_ok=True)
        filenames = ["movies.dat", "ratings.dat"]
        if provenance:
            filenames.append("provenance.json")
        for filename in filenames:
            shutil.copyfile(SYNTHETIC / filename, target / filename)
        return target

    def test_default_input_works_from_unrelated_cwd_and_relative_output(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                relative_output = Path(script.removesuffix(".py") + "-relative-output")
                output = self.cwd / relative_output
                summary = self.assert_success(self.invoke(script, relative_output), output)
                expected_paths = {
                    str((ROOT / "configs" / "synthetic_day2.json").resolve()),
                    str((SYNTHETIC / "ratings.dat").resolve()),
                    str((SYNTHETIC / "movies.dat").resolve()),
                }
                self.assertEqual(set(summary["input_sha256"]), expected_paths)
                for filename, recorded_hash in summary["input_sha256"].items():
                    self.assertEqual(recorded_hash, hashlib.sha256(Path(filename).read_bytes()).hexdigest())

    def test_two_independent_runs_rebuild_identical_summaries_ids_and_predictions(self):
        summaries = {}
        for script in SCRIPTS:
            with self.subTest(script=script):
                first = self.workspace / (script + "-first")
                second = self.workspace / (script + "-second")
                first_summary = self.assert_success(self.invoke(script, first), first)
                second_summary = self.assert_success(self.invoke(script, second), second)
                self.assertEqual(first_summary, second_summary)
                self.assertEqual(self.file_bytes(first), self.file_bytes(second))
                summaries[script] = first_summary
                if script == "prepare_data.py":
                    self.assertNotIn("evaluation", first_summary)
                    self.assertFalse((first / "evaluation").exists())
                else:
                    self.assertIn("evaluation", first_summary)
                    for filename in ("summary.json", "predictions.val.jsonl", "predictions.test.jsonl"):
                        self.assertTrue((first / "evaluation" / filename).is_file(), filename)
        self.assertEqual(summaries["prepare_data.py"]["split"], summaries["run_baseline.py"]["split"])

    def test_existing_output_is_refused_without_overwriting_prior_evidence(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                output = self.workspace / (script + "-preserved")
                self.assert_success(self.invoke(script, output), output)
                sentinel = output / "manual-note.txt"
                sentinel.write_bytes(b"Existing evidence must survive a repeated command.\n")
                before = self.file_bytes(output)
                repeated = self.invoke(script, output)
                self.assertNotEqual(repeated.returncode, 0)
                self.assertIn("output already exists", repeated.stderr)
                self.assertEqual(self.file_bytes(output), before)

    def test_invalid_configs_return_nonzero_and_do_not_write_success_summary(self):
        invalid_configs = (
            "{not valid json",
            json.dumps({"train_end": 200, "val_end": 100}),
            json.dumps({"train_end": 100, "val_end": 200, "unknown_option": True}),
        )
        for script in SCRIPTS:
            for index, content in enumerate(invalid_configs):
                with self.subTest(script=script, case=index):
                    config = self.workspace / f"invalid-{index}.json"
                    config.write_text(content, encoding="utf-8")
                    output = self.workspace / f"{script}-invalid-config-{index}"
                    result = self.invoke(script, output, "--config", config)
                    self.assert_rejected_without_summary(result, output)
                    self.assertFalse(output.exists())

    def test_invalid_rating_input_returns_nonzero_and_preserves_original_bytes(self):
        fixture = self.copy_synthetic(self.workspace / "invalid-input")
        ratings = fixture / "ratings.dat"
        ratings.write_text("1::999999::5::10\n", encoding="ascii")
        before = self.file_bytes(fixture)
        for script in SCRIPTS:
            with self.subTest(script=script):
                output = self.workspace / (script + "-invalid-input")
                result = self.invoke(script, output, "--data-dir", fixture)
                self.assert_rejected_without_summary(result, output)
                self.assertFalse(output.exists())
                self.assertEqual(self.file_bytes(fixture), before)

    def test_movielens_mode_refuses_user_level_output_outside_ignored_processed_directory(self):
        # The mode boundary must reject before reading any real input data.
        missing_input = self.workspace / "does-not-exist"
        outputs = (
            self.workspace / "public-real-output",
            ROOT / "data" / "processed-lookalike" / self.workspace.name,
        )
        for script in SCRIPTS:
            for output in outputs:
                with self.subTest(script=script, output=str(output)):
                    result = self.invoke(script, output, "--mode", "movielens", "--data-dir", missing_input)
                    self.assert_rejected_without_summary(result, output)
                    self.assertIn("data/processed", result.stderr)
                    self.assertFalse(output.exists())

    def test_synthetic_mode_requires_explicit_provenance(self):
        fixture = self.copy_synthetic(self.workspace / "unlabelled-input", provenance=False)
        for script in SCRIPTS:
            with self.subTest(script=script):
                output = self.workspace / (script + "-missing-provenance")
                result = self.invoke(script, output, "--data-dir", fixture)
                self.assert_rejected_without_summary(result, output)
                self.assertIn("explicitly synthetic fixture", result.stderr)
                self.assertFalse(output.exists())

    def test_synthetic_mode_rejects_provenance_with_another_origin(self):
        fixture = self.copy_synthetic(self.workspace / "wrong-origin")
        (fixture / "provenance.json").write_text(json.dumps({"data_origin": "movielens"}), encoding="utf-8")
        for script in SCRIPTS:
            with self.subTest(script=script):
                output = self.workspace / (script + "-wrong-origin")
                result = self.invoke(script, output, "--data-dir", fixture)
                self.assert_rejected_without_summary(result, output)
                self.assertIn("explicitly synthetic fixture", result.stderr)
                self.assertFalse(output.exists())

    def test_raw_directory_cannot_be_published_as_synthetic_even_with_provenance(self):
        raw_root = (ROOT / "data" / "raw").resolve()
        raw_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="cli-synthetic-boundary-test-", dir=raw_root) as directory:
            fixture = Path(directory).resolve()
            self.assertTrue(fixture.is_relative_to(raw_root))
            self.copy_synthetic(fixture)
            self.assertEqual(json.loads((fixture / "provenance.json").read_text(encoding="utf-8"))["data_origin"], "synthetic")
            for script in SCRIPTS:
                with self.subTest(script=script):
                    output = self.workspace / (script + "-raw-as-synthetic")
                    result = self.invoke(script, output, "--data-dir", fixture)
                    self.assert_rejected_without_summary(result, output)
                    self.assertIn("outside data/raw", result.stderr)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
