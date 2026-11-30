"""Final v1.0.0 packaging polish: frozen benchmark and double-click entry."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FrozenEntryPointTests(unittest.TestCase):
    def test_frozen_no_args_prints_help_without_pause_when_not_tty(self) -> None:
        spec = importlib.util.spec_from_file_location("aether_launcher", ROOT / "aether.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        with (
            mock.patch.object(module, "main", side_effect=SystemExit(0)) as cli,
            mock.patch.object(sys.stdin, "isatty", return_value=False),
        ):
            self.assertEqual(module._frozen_help_and_pause(), 0)
        cli.assert_called_once_with(["--help"])


class FrozenBenchmarkTests(unittest.TestCase):
    def test_external_references_are_skipped_but_aether_python_runs(self) -> None:
        from aetherc import bench

        workdir = pathlib.Path(tempfile.mkdtemp(prefix="aether_frozen_bench_"))
        program = workdir / "workload.ae"
        program.write_text(
            "use ai.core\n\ntask Train:\n"
            "    dataset = load_data(samples: 40, features: 4, classes: 2) -> auto_hardware\n"
            "    model = classifier(in: 4, classes: 2, hidden: 16) -> optimize(speed: max)\n"
            "    train model on dataset(epochs: 1) -> self_heal\n"
            "    run model(dataset) -> stream_output\n",
            encoding="utf-8", newline="\n",
        )
        args = argparse.Namespace(
            file=str(program), task="Train", repeat=1, threads=1,
            cc=None, build_dir=None, json=True,
        )
        internal_run = [{
            "ms": 1.0, "train_ms": 0.5, "infer_ms": 0.25,
            "accuracy": 1.0, "steps": 2,
        }]
        stdout = io.StringIO()
        try:
            sys.frozen = True  # simulate PyInstaller without rebuilding it
            with (
                mock.patch("aetherc.cbackend.find_toolchain", return_value=None),
                mock.patch.object(bench, "run_aether_python", return_value=internal_run) as internal,
                mock.patch.object(
                    bench, "run_reference",
                    side_effect=AssertionError("external reference subprocess was launched"),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                result = bench.run_bench(args)
        finally:
            del sys.frozen
            program.unlink(missing_ok=True)
            workdir.rmdir()

        self.assertEqual(result, 0)
        internal.assert_called_once()
        payload = json.loads(stdout.getvalue())
        rows = {row["name"]: row for row in payload["rows"]}
        self.assertEqual(rows["aether -> Python/NumPy"]["accuracy"], 1.0)
        self.assertIn(
            "standalone binary",
            rows["python/numpy (hand-written)"]["note"],
        )
        self.assertNotIn("pytorch (hand-written)", rows)


if __name__ == "__main__":
    unittest.main()
