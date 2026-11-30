"""End-to-end verification for the Aether Sentinel flagship application."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "aether_sentinel"
ENV = dict(os.environ, AETHER_THREADS="4", AETHER_LLM_MOCK="1", PYTHONIOENCODING="utf-8")


def cli(*args: str, cwd: pathlib.Path, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "aether.py"), *args],
        cwd=str(cwd), env=ENV, capture_output=True, timeout=timeout,
    )


def project_copy() -> pathlib.Path:
    target = pathlib.Path(tempfile.mkdtemp(prefix="aether_sentinel_test_"))
    for name in ("aether.toml", "sentinel.ae", "traffic_sample.csv"):
        shutil.copy2(SOURCE / name, target / name)
    (target / "out").mkdir()
    return target


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def post(port: int, features: list[float]) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/predict",
        data=json.dumps({"features": features}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


class SentinelTests(unittest.TestCase):
    def test_trace_training_and_exports(self) -> None:
        project = project_copy()
        try:
            trace_path = project / "out" / "sentinel.trace.json"
            result = cli(
                "trace", "sentinel.ae", "--task", "TrainSentinel",
                "--trace-out", "out/sentinel.trace.json", cwd=project,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode()[:500])
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trained = next(e for e in trace["events"] if e["event"] == "train_done")
            self.assertGreaterEqual(trained["accuracy"], 0.95)
            self.assertEqual(trained["validation"], "held-out 80/20")
            self.assertEqual((trained["train_samples"], trained["val_samples"]), (320, 80))
            formats = {e["format"] for e in trace["events"] if e["event"] == "export"}
            self.assertEqual(formats, {"ONNX", "AEB1"})
            self.assertTrue((project / "out" / "sentinel.onnx").is_file())
            self.assertTrue((project / "out" / "sentinel.ae.bin").is_file())
            self.assertRegex(trace["output_digest"], r"^[0-9a-f]{64}$")
        finally:
            shutil.rmtree(project, ignore_errors=True)

    def test_native_training_and_live_threat_detection(self) -> None:
        from aetherc.cbackend import find_toolchain

        if find_toolchain() is None:
            self.skipTest("no C toolchain available")
        project = project_copy()
        port = free_port()
        server = None
        try:
            trained = cli(
                "run", "sentinel.ae", "--task", "TrainSentinel",
                "--target", "c", "--json", cwd=project,
            )
            payload = json.loads(trained.stdout.decode("utf-8", "replace"))
            self.assertEqual(trained.returncode, 0, payload)
            done = next(e for e in payload["events"] if e["event"] == "train_done")
            self.assertGreaterEqual(done["accuracy"], 0.95)

            env = dict(ENV, AETHER_PORT=str(port), AETHER_SERVE_SECONDS="20")
            server = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "aether.py"), "run", "sentinel.ae",
                    "--task", "ServeSentinel", "--target", "c", "--json",
                ],
                cwd=str(project), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            base = f"http://127.0.0.1:{port}"
            for _ in range(100):
                if server.poll() is not None:
                    stdout, stderr = server.communicate(timeout=2)
                    self.fail(f"server exited early: {stdout!r} {stderr!r}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1) as response:
                        health = json.load(response)
                    break
                except Exception:
                    time.sleep(0.1)
            else:
                self.fail("Sentinel server did not become healthy")
            self.assertEqual((health["in_dim"], health["out_dim"]), (5, 4))

            samples = {
                0: [0.273032, 0.241, 14, 0.196, 1.469],       # brute force
                1: [1.446842, 4.280, 0, 1.154, 2.507],       # exfiltration
                2: [0.217444, 1.186, 0, 1.786, 0.185],       # normal
                3: [0.971044, 0.068, 1, 4.674, 0.065],       # port scan
            }
            for expected, features in samples.items():
                prediction = post(port, features)
                self.assertEqual(prediction["prediction"], expected, prediction)
                self.assertEqual(len(prediction["probabilities"]), 4)
                self.assertGreater(prediction["confidence"], 0.80)
        finally:
            if server is not None and server.poll() is None:
                server.kill()
                server.wait(timeout=5)
            if server is not None:
                server.stdout.close()
                server.stderr.close()
            shutil.rmtree(project, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
