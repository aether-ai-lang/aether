"""P1.5 / P2 feature tests: audit trace, ONNX export, and the LSP server."""

from __future__ import annotations

import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aetherc.runtime import Runtime  # noqa: E402

ENV = dict(
    os.environ,
    AETHER_THREADS="4",
    AETHER_LLM_MOCK="1",
    PYTHONIOENCODING="utf-8",
)


def run_cli(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "aether.py"), *args],
        capture_output=True, cwd=str(ROOT), env=ENV, timeout=timeout,
    )


# --------------------------------------------------------------------------
# protobuf mini-walker: validates ONNX wire structure without the onnx package
# --------------------------------------------------------------------------
def pb_fields(data: bytes) -> list[tuple[int, int, bytes]]:
    """Yield (field, wire_type, payload) for every protobuf field."""
    fields = []
    pos = 0
    while pos < len(data):
        tag, pos = _varint(data, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _varint(data, pos)
            fields.append((field, wire, bytes([value & 0x7F])))
        elif wire == 1:
            fields.append((field, wire, data[pos:pos + 8])); pos += 8
        elif wire == 2:
            length, pos = _varint(data, pos)
            fields.append((field, wire, data[pos:pos + length])); pos += length
        elif wire == 5:
            fields.append((field, wire, data[pos:pos + 4])); pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
    return fields


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


class OnnxExportTests(unittest.TestCase):
    """`export model -> "model.onnx"` writes a valid ONNX ModelProto."""

    def setUp(self) -> None:
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="aether_onnx_test_"))
        self.rt = Runtime(base_dir=self.dir, on_event=lambda e: None)
        dataset = self.rt.load_data(200, 8, classes=4)
        self.model = self.rt.classifier(in_dim=8, classes=4, hidden=12)
        self.rt.train(self.model, dataset, epochs=2)
        self.path = self.rt.export(self.model, str(self.dir / "model.onnx"))
        self.data = self.path.read_bytes()

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.dir, ignore_errors=True)

    def _graph(self) -> bytes:
        graph = next(payload for field, _, payload in pb_fields(self.data)
                     if field == 7)
        return graph

    def test_modelproto_header(self) -> None:
        fields = pb_fields(self.data)
        ir = next(v for f, _, v in fields if f == 1)
        self.assertEqual(ir[0], 6, "ir_version must be 6 (ONNX 1.13+)")
        producer = next(p for f, _, p in fields if f == 2)
        self.assertEqual(producer, b"aether")
        opset = next(p for f, _, p in fields if f == 8)
        version = next(v for f, _, v in pb_fields(opset) if f == 2)
        self.assertEqual(version[0], 13, "opset 13")

    def test_graph_has_gemm_relu_gemm(self) -> None:
        ops = []
        for field, _, node in pb_fields(self._graph()):
            if field != 1:
                continue
            op = next(p for f, _, p in pb_fields(node) if f == 4)
            ops.append(op.decode())
        self.assertEqual(ops, ["Gemm", "Relu", "Gemm"])

    def test_initializer_shapes_match_model(self) -> None:
        inits = {}
        for field, _, payload in pb_fields(self._graph()):
            if field != 5:
                continue
            fields = pb_fields(payload)
            name = next(p for f, _, p in fields if f == 8).decode()
            dims_blob = next(p for f, _, p in fields if f == 1)
            dims = []
            pos = 0
            while pos < len(dims_blob):
                v, pos = _varint(dims_blob, pos)
                dims.append(v)
            inits[name] = dims
        m = self.model
        self.assertEqual(inits["W1"], [m.in_dim, m.hidden])
        self.assertEqual(inits["B1"], [m.hidden])
        self.assertEqual(inits["W2"], [m.hidden, m.out_dim])
        self.assertEqual(inits["B2"], [m.out_dim])
        # Weight payload sizes match the declared shapes exactly.
        for field, _, payload in pb_fields(self._graph()):
            if field != 5:
                continue
            fields = pb_fields(payload)
            name = next(p for f, _, p in fields if f == 8).decode()
            floats = next(p for f, _, p in fields if f == 4)
            expected = 1
            for dim in inits[name]:
                expected *= dim
            self.assertEqual(len(floats), expected * 4, f"{name} payload size")

    def test_aeb1_still_default_for_bin_suffix(self) -> None:
        path = self.rt.export(self.model, str(self.dir / "model.ae.bin"))
        raw = path.read_bytes()
        magic = struct.unpack("<4s", raw[:4])[0]
        self.assertEqual(magic, b"AEB1")

    def test_onnx_package_validation_when_available(self) -> None:
        """Run the official ONNX checker when the package is installed."""
        try:
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx package not installed")
        om = onnx.load_from_string(self.data)
        onnx.checker.check_model(om)  # raises on invalid models

    def test_onnxruntime_parity_when_available(self) -> None:
        """onnxruntime forward pass must match the Python runtime bit-exactly."""
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime not installed")
        import numpy as np

        session = ort.InferenceSession(self.data)
        rng = np.random.default_rng(0xAE7E)
        x = rng.standard_normal((4, 8), dtype=np.float32)
        got = session.run(None, {"X": x})[0]
        expected = self.rt._forward(self.model, x)
        self.assertEqual(float(np.max(np.abs(got - expected))), 0.0)


class AuditTraceTests(unittest.TestCase):
    """`aether trace` produces a deterministic JSON audit document."""

    def test_trace_writes_structured_json(self) -> None:
        out = ROOT / "examples" / "control_flow.trace.json"
        try:
            proc = run_cli("trace", str(ROOT / "examples" / "control_flow.ae"),
                           "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            trace = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(trace["task"], "Flow")
            self.assertIn("aether", trace)
            for phase in ("parse", "check", "codegen", "run"):
                self.assertIn(phase, trace["phases"], f"missing phase {phase}")
            self.assertIn("tier", trace["hardware"])
            self.assertIsInstance(trace["events"], list)
            self.assertGreater(len(trace["events"]), 0)
            # Every event keeps its structured name — timings stripped.
            for event in trace["events"]:
                self.assertIn("event", event)
                self.assertNotIn("epoch_ms", event)
            self.assertRegex(trace["output_digest"], r"^[0-9a-f]{64}$")

            # Phase timings may differ; the semantic output digest may not.
            proc = run_cli("trace", str(ROOT / "examples" / "control_flow.ae"),
                           "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            repeated = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(repeated["output_digest"], trace["output_digest"])
        finally:
            out.unlink(missing_ok=True)

    def test_run_trace_out_flag(self) -> None:
        out = ROOT / "examples" / "control_flow.runtrace.json"
        try:
            proc = run_cli("run", str(ROOT / "examples" / "control_flow.ae"),
                           "--target", "python", "--json", "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            trace = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(trace["task"], "Flow")
            self.assertIn("phases", trace)
            self.assertIn("result", trace)
            self.assertTrue(
                any(
                    event.get("event") == "task_done"
                    and event.get("backend") == "python"
                    for event in trace["events"]
                ),
                "trace must record the completed Python task",
            )
        finally:
            out.unlink(missing_ok=True)

    def test_trace_on_broken_program_reports_errors(self) -> None:
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="aether_trace_bad_"))
        bad = workdir / "bad.ae"
        bad.write_text("task T:\n    x = tensor(8, 8)\n", newline="\n")
        out = workdir / "bad.trace.json"
        try:
            proc = run_cli("trace", str(bad), "--trace-out", str(out))
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout.decode("utf-8", "replace"))
            codes = [d["code"] for d in payload["diagnostics"]]
            self.assertTrue(any(c.startswith("AE") for c in codes), codes)
            self.assertTrue(out.is_file(), "error path must still write a trace")
            trace = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("-> auto_hardware", trace["fix_patch"])
            self.assertRegex(trace["output_digest"], r"^[0-9a-f]{64}$")
        finally:
            import shutil

            shutil.rmtree(workdir, ignore_errors=True)

    def test_trace_records_validation_and_memory_recall(self) -> None:
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="aether_trace_audit_"))
        program = workdir / "audit.ae"
        program.write_text(
            "use ai.core\nuse agent.core\n\ntask Audit:\n"
            "    dataset = load_data(samples: 200, features: 8, classes: 4) -> auto_hardware\n"
            "    model = classifier(in: 8, classes: 4, hidden: 16) -> optimize(speed: max)\n"
            "    train model on dataset(epochs: 1) -> self_heal\n"
            "    remember(\"best_acc\", accuracy)\n"
            "    let previous = recall(\"best_acc\", default: 0.0)\n"
            "    log previous\n"
            "    run model(dataset) -> stream_output\n",
            encoding="utf-8", newline="\n",
        )
        out = workdir / "audit.trace.json"
        try:
            proc = run_cli("trace", str(program), "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            trace = json.loads(out.read_text(encoding="utf-8"))
            trained = next(e for e in trace["events"] if e["event"] == "train_done")
            self.assertGreaterEqual(trained["accuracy"], 0.0)
            self.assertLessEqual(trained["accuracy"], 1.0)
            self.assertGreater(trained["train_samples"], 0)
            self.assertGreater(trained["val_samples"], 0)
            recalled = next(e for e in trace["events"] if e["event"] == "recall")
            self.assertEqual(recalled["key"], "best_acc")
            self.assertTrue(recalled["found"])
            summary = next(e for e in trace["events"] if e["event"] == "summary")
            self.assertIn("digest", summary)
            self.assertNotIn("ms", summary)
            self.assertNotIn("gflops_per_s", summary)

            # Persistent memory is an input: reset it to reproduce the same
            # initial workspace state before comparing semantic output digests.
            for memory_file in workdir.glob("*.memory.json"):
                memory_file.unlink()
            proc = run_cli("trace", str(program), "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            repeated = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(repeated["output_digest"], trace["output_digest"])
        finally:
            import shutil

            shutil.rmtree(workdir, ignore_errors=True)

    def test_native_run_trace_out(self) -> None:
        from aetherc.cbackend import find_toolchain

        if find_toolchain() is None:
            self.skipTest("no C toolchain available")
        out = ROOT / "examples" / "control_flow.native.trace.json"
        try:
            proc = run_cli("run", str(ROOT / "examples" / "control_flow.ae"),
                           "--target", "c", "--json", "--trace-out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[:400])
            trace = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(trace["target"], "c")
            for phase in ("parse", "check", "codegen", "run"):
                self.assertIn(phase, trace["phases"])
            self.assertEqual(trace["hardware"]["tier"], "cpu")
            self.assertRegex(trace["output_digest"], r"^[0-9a-f]{64}$")
        finally:
            out.unlink(missing_ok=True)


class LspServerTests(unittest.TestCase):
    """`aether lsp`: stdio JSON-RPC with live checker diagnostics + quickfix."""

    def _server(self):
        from aetherc.lsp import LspServer

        server = LspServer()
        sent: list[dict] = []
        server._send = sent.append
        return server, sent

    def test_initialize_capabilities(self) -> None:
        server, _ = self._server()
        response = server.handle("initialize", {}, 1)
        caps = response["result"]["capabilities"]
        self.assertTrue(caps["codeActionProvider"])
        self.assertEqual(response["result"]["serverInfo"]["name"], "aether-lsp")

    def test_didopen_publishes_checker_diagnostics(self) -> None:
        server, sent = self._server()
        program = "use ai.core\ntask T:\n    x = tensor(8, 8)\n"
        server.handle("textDocument/didOpen", {
            "textDocument": {"uri": "file:///t.ae", "version": 1, "text": program},
        }, None)
        published = [m for m in sent if m["method"] == "textDocument/publishDiagnostics"]
        self.assertEqual(len(published), 1)
        codes = {d["code"] for d in published[0]["params"]["diagnostics"]}
        self.assertIn("AE0300", codes)

    def test_parse_errors_are_published(self) -> None:
        server, sent = self._server()
        server.handle("textDocument/didOpen", {
            "textDocument": {"uri": "file:///broken.ae", "version": 1,
                             "text": "task T(:\n"},
        }, None)
        published = next(m for m in sent
                         if m["method"] == "textDocument/publishDiagnostics")
        diagnostics = published["params"]["diagnostics"]
        self.assertTrue(diagnostics)
        self.assertTrue(diagnostics[0]["code"].startswith("AE"))

    def test_didchange_republishes(self) -> None:
        server, sent = self._server()
        broken = "use ai.core\ntask T:\n    x = tensor(8, 8)\n"
        fixed = "use ai.core\ntask T:\n    x = tensor(8, 8) -> auto_hardware\n"
        server.handle("textDocument/didOpen", {
            "textDocument": {"uri": "file:///t.ae", "version": 1, "text": broken},
        }, None)
        server.handle("textDocument/didChange", {
            "textDocument": {"uri": "file:///t.ae", "version": 2, "text": fixed},
            "contentChanges": [{"text": fixed}],
        }, None)
        published = [m for m in sent if m["method"] == "textDocument/publishDiagnostics"]
        self.assertEqual(len(published), 2)
        self.assertEqual(published[1]["params"]["diagnostics"], [])

    def test_code_action_returns_applied_text(self) -> None:
        server, _ = self._server()
        program = "use ai.core\ntask T:\n    x = tensor(8, 8)\n"
        server.handle("textDocument/didOpen", {
            "textDocument": {"uri": "file:///t.ae", "version": 1, "text": program},
        }, None)
        response = server.handle("textDocument/codeAction", {
            "textDocument": {"uri": "file:///t.ae"},
        }, 7)
        actions = response["result"]
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["kind"], "quickfix")
        edit = actions[0]["edit"]["documentChanges"][0]["edits"][0]
        self.assertFalse(edit["newText"].startswith("---"),
                         "code action must carry the fixed text, not a diff")
        self.assertIn("-> auto_hardware", edit["newText"])

    def test_stdio_framing_round_trip(self) -> None:
        def frame(msg: dict) -> bytes:
            body = json.dumps(msg).encode()
            return f"Content-Length: {len(body)}\r\n\r\n".encode() + body

        payload = (
            frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + frame({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": {}})
            + frame({"jsonrpc": "2.0", "method": "exit"})
        )
        proc = subprocess.run(
            [sys.executable, str(ROOT / "aether.py"), "lsp"],
            input=payload, capture_output=True, timeout=60, cwd=str(ROOT),
            env={**ENV, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0)
        stdout = proc.stdout.decode("utf-8", "replace")
        messages = []
        pos = 0
        while pos < len(stdout):
            header_end = stdout.find("\r\n\r\n", pos)
            if header_end < 0:
                break
            headers = {}
            for line in stdout[pos:header_end].split("\r\n"):
                key, _, value = line.partition(":")
                headers[key.strip().lower()] = value.strip()
            length = int(headers["content-length"])
            body_start = header_end + 4
            messages.append(json.loads(stdout[body_start:body_start + length]))
            pos = body_start + length
        self.assertEqual([m.get("id") for m in messages], [1, 2])
        self.assertIn("serverInfo", messages[0]["result"])


if __name__ == "__main__":
    unittest.main()
