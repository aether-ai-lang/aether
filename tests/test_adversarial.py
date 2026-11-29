"""Adversarial tests: malformed inputs are rejected with structured errors,
never crashes. Covers AEB1 model files, CSV ingestion, MCP workspace
confinement, and fuzzed .ae syntax."""

from __future__ import annotations

import json
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from aetherc.cli import analyze

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable
sys.path.insert(0, str(ROOT))

from aetherc.runtime import Runtime  # noqa: E402


def run_cli(*args: str, cwd: pathlib.Path = ROOT):
    return subprocess.run(
        [PY, str(ROOT / "aether.py"), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def write_aeb1(path: pathlib.Path, in_dim: int, hidden: int, out_dim: int,
               weight_floats: int) -> None:
    """Craft an AEB1-shaped file with attacker-chosen header fields."""
    header = struct.pack(
        "<4sIIIIIII", b"AEB1", 1, 1, in_dim, hidden, out_dim, out_dim, 0
    )
    path.write_bytes(header + b"\x00" * (weight_floats * 4))


class Aeb1HardeningTests(unittest.TestCase):
    """Truncated / oversized / lying AEB1 headers are rejected loudly."""

    def setUp(self) -> None:
        self.dir = pathlib.Path(__file__).parent / "_adv"
        self.dir.mkdir(exist_ok=True)
        self.rt = Runtime(base_dir=self.dir)

    def test_truncated_header(self) -> None:
        path = self.dir / "truncated_header.bin"
        path.write_bytes(b"AEB1\x01")
        with self.assertRaises(ValueError):
            self.rt.load(str(path))

    def test_bad_magic(self) -> None:
        path = self.dir / "bad_magic.bin"
        path.write_bytes(b"NOPE" + struct.pack("<7I", 1, 1, 8, 4, 10, 2, 0) + b"\x00" * 200)
        with self.assertRaises(ValueError):
            self.rt.load(str(path))

    def test_oversized_dimensions(self) -> None:
        path = self.dir / "oversized.bin"
        write_aeb1(path, in_dim=100000, hidden=100000, out_dim=10, weight_floats=0)
        with self.assertRaises(ValueError):
            self.rt.load(str(path))

    def test_weight_cap_256mib(self) -> None:
        path = self.dir / "cap.bin"
        # 16384 x 16384 hidden layer alone is ~1 GiB of weights — above the cap.
        write_aeb1(path, in_dim=16384, hidden=16384, out_dim=16, weight_floats=0)
        with self.assertRaises(ValueError):
            self.rt.load(str(path))

    def test_exact_size_mismatch(self) -> None:
        path = self.dir / "short.bin"
        write_aeb1(path, in_dim=8, hidden=4, out_dim=2, weight_floats=4)
        # header 32 + weights 44*4 = 208 expected; file is 36+16=52 bytes.
        with self.assertRaises(ValueError):
            self.rt.load(str(path))

    def test_valid_model_still_loads(self) -> None:
        path = self.dir / "good.bin"
        write_aeb1(path, in_dim=8, hidden=4, out_dim=2,
                   weight_floats=8 * 4 + 4 + 4 * 2 + 2)
        model = self.rt.load(str(path))
        self.assertEqual((model.in_dim, model.hidden, model.out_dim), (8, 4, 2))

    def test_native_rejects_truncated_model(self) -> None:
        from aetherc.cbackend import compile_c, find_toolchain, generate_for_toolchain
        from aetherc.lexer import tokenize
        from aetherc.parser import parse

        if find_toolchain() is None:
            self.skipTest("no C compiler available")
        cls = type(self)
        cls._ensure_serve_model = getattr(cls, "_ensure_serve_model", None)

        bad = self.dir / "native_bad.bin"
        write_aeb1(bad, in_dim=8, hidden=4, out_dim=2, weight_floats=4)
        program = self.dir / "load_bad.ae"
        program.write_text(
            "use ai.core\nuse web.core\n\n"
            "task LoadBad:\n"
            '    model = load_model("native_bad.bin") -> auto_hardware\n',
            newline="\n",
        )
        source = program.read_text(encoding="utf-8")
        parsed = parse(tokenize(source, str(program)), str(program), source)
        generated = generate_for_toolchain(parsed, program.name, find_toolchain(), None, chunks=4)
        from aetherc.cbackend import compile_c

        native = compile_c(generated, self.dir, "load_bad", find_toolchain())
        proc = subprocess.run(
            [str(native.binary)],
            cwd=str(native.binary.parent),
            capture_output=True,
            text=True,
            errors="replace",
            env=dict(os.environ, AETHER_BASE_DIR=str(self.dir.resolve())),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("size mismatch", proc.stderr)


class CsvHardeningTests(unittest.TestCase):
    """Malformed CSVs fail with explicit line-numbered errors."""

    def setUp(self) -> None:
        self.dir = pathlib.Path(__file__).parent / "_adv"
        self.dir.mkdir(exist_ok=True)
        self.rt = Runtime(base_dir=self.dir)

    def test_nan_value_rejected_with_line_number(self) -> None:
        path = self.dir / "nan.csv"
        path.write_text("f0,f1,label\n1,2,0\n3,nan,1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.rt.load_csv(str(path), target="label")
        self.assertIn("line 3", str(ctx.exception))
        self.assertIn("NaN", str(ctx.exception))

    def test_inf_value_rejected(self) -> None:
        path = self.dir / "inf.csv"
        path.write_text("f0,f1,label\n1,2,0\n3,inf,1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.rt.load_csv(str(path), target="label")
        self.assertIn("line 3", str(ctx.exception))

    def test_ragged_row_rejected_with_line_number(self) -> None:
        path = self.dir / "ragged.csv"
        path.write_text("f0,f1,label\n1,2,0\n3,4\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.rt.load_csv(str(path), target="label")
        self.assertIn("line 3", str(ctx.exception))

    def test_quoted_commas_parse_correctly(self) -> None:
        # RFC-4180: quoted label containing a comma must not split columns.
        path = self.dir / "quoted.csv"
        path.write_text(
            'f0,f1,label\n1,2,"error, high"\n3,4,"error, low"\n', encoding="utf-8"
        )
        dataset = self.rt.load_csv(str(path), target="label")
        self.assertEqual((dataset.samples, dataset.features, dataset.classes), (2, 2, 2))

    def test_column_cap_4096(self) -> None:
        path = self.dir / "wide.csv"
        columns = ",".join(f"c{i}" for i in range(4097)) + "\n"
        path.write_text(columns + "0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.rt.load_csv(str(path), target="c0")

    def test_native_rejects_malformed_csv_with_line_number(self) -> None:
        from aetherc.cbackend import compile_c, find_toolchain, generate_for_toolchain
        from aetherc.lexer import tokenize
        from aetherc.parser import parse

        if find_toolchain() is None:
            self.skipTest("no C compiler available")

        bad_csv = self.dir / "native_bad.csv"
        bad_csv.write_text("f0,f1,label\n1,2,0\noops,4,1\n", encoding="utf-8")
        program = self.dir / "load_csv_bad.ae"
        program.write_text(
            "use ai.core\nuse data.core\n\n"
            "task LoadBad:\n"
            '    dataset = load_csv("native_bad.csv", target: "label") -> auto_hardware\n',
            newline="\n",
        )
        source = program.read_text(encoding="utf-8")
        parsed = parse(tokenize(source, str(program)), str(program), source)
        generated = generate_for_toolchain(parsed, program.name, find_toolchain(), None, chunks=4)
        native = compile_c(generated, self.dir, "load_csv_bad", find_toolchain())
        proc = subprocess.run(
            [str(native.binary)],
            cwd=str(native.binary.parent),
            capture_output=True,
            text=True,
            errors="replace",
            env=dict(os.environ, AETHER_BASE_DIR=str(self.dir.resolve())),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("line 3", proc.stderr)


class McpSandboxTests(unittest.TestCase):
    """Path traversal in aether mcp is rejected; workspace files are safe."""

    def setUp(self) -> None:
        self.workspace = ROOT / ".aether_sandbox_test"
        self.workspace.mkdir(exist_ok=True)
        self.secret = self.workspace.parent / "_adv_secret.ae"
        self.secret.write_text(
            'use ai.core\n\ntask Secret:\n    x = tensor(2, 2) -> auto_hardware\n',
            newline="\n",
        )
        self.proc = subprocess.Popen(
            [PY, str(ROOT / "aether.py"), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=str(self.workspace),
        )

    def tearDown(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        if self.secret.exists():
            self.secret.unlink()

    def _rpc(self, message: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise AssertionError("MCP server closed the pipe")
        return json.loads(line)

    def _notify(self, message: dict) -> None:
        # Notifications get no response by protocol — reading would deadlock.
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def test_path_traversal_blocked_on_check_and_fix(self) -> None:
        self._rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2024-11-05"}})
        self._notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        escape = str(self.secret)

        for tool in ("aether_check", "aether_fix", "aether_compile"):
            response = self._rpc({
                "jsonrpc": "2.0", "id": 2,
                "method": "tools/call",
                "params": {"name": tool, "arguments": {"file": escape}},
            })
            text = response["result"]["content"][0]["text"]
            self.assertIn("sandbox", text.lower(), f"{tool} allowed escape: {text[:200]}")

        # The secret file must be untouched.
        self.assertIn("task Secret", self.secret.read_text(encoding="utf-8"))

        # Explicit .. traversal is equally dead.
        response = self._rpc({
            "jsonrpc": "2.0", "id": 3,
            "method": "tools/call",
            "params": {"name": "aether_check",
                       "arguments": {"file": "..\\_adv_secret.ae"}},
        })
        self.assertIn("sandbox", response["result"]["content"][0]["text"].lower())

        # Workspace-internal files still work.
        inside = self.workspace / "ok.ae"
        inside.write_text('use ai.core\n\ntask Ok:\n    x = tensor(2, 2) -> auto_hardware\n',
                          newline="\n")
        response = self._rpc({
            "jsonrpc": "2.0", "id": 4,
            "method": "tools/call",
            "params": {"name": "aether_check", "arguments": {"file": str(inside)}},
        })
        check = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(check["status"], "ok")


class CapabilitySandboxTests(unittest.TestCase):
    """AE0400: static capability sandbox enforces aether.toml [permissions]."""

    def _project(self, permissions_toml: str) -> pathlib.Path:
        directory = pathlib.Path(tempfile.mkdtemp(prefix="aether_caps_"))
        (directory / "aether.toml").write_text(permissions_toml, newline="\n")
        return directory

    def _check(self, project: pathlib.Path, program_body: str, name: str = "test.ae"):
        program = project / name
        program.write_text(program_body, newline="\n")
        result = run_cli("check", str(program), cwd=project)
        return json.loads(result.stdout)

    def test_allow_net_false_blocks_llm_and_web(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = false\nallow_fs_write = [\".\"]\nallow_exec = false\n"
        )
        payload = self._check(project, "use ai.core\nuse llm.core\n")
        codes = [d["code"] for d in payload["diagnostics"]]
        self.assertIn("AE0400", codes)
        self.assertTrue(
            any("allow_net" in d["message"] for d in payload["diagnostics"]),
            payload["diagnostics"],
        )

        payload = self._check(project, "use ai.core\nuse web.core\n")
        codes = [d["code"] for d in payload["diagnostics"]]
        self.assertIn("AE0400", codes)

    def test_allow_net_true_permits_llm_and_web(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = true\nallow_fs_write = [\".\"]\nallow_exec = false\n"
        )
        payload = self._check(project, "use ai.core\nuse llm.core\n")
        codes = [d["code"] for d in payload["diagnostics"]]
        self.assertNotIn("AE0400", codes)

    def test_no_manifest_is_legacy_permissive(self) -> None:
        directory = pathlib.Path(tempfile.mkdtemp(prefix="aether_nomanifest_"))
        program = directory / "free.ae"
        program.write_text("use ai.core\nuse llm.core\n", newline="\n")
        payload = json.loads(run_cli("check", str(program), cwd=directory).stdout)
        codes = [d["code"] for d in payload["diagnostics"]]
        self.assertNotIn("AE0400", codes)

    def test_allow_fs_write_gates_save_json(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = false\nallow_fs_write = [\"out/\"]\nallow_exec = false\n"
        )
        outside = self._check(
            project,
            "use ai.core\nuse data.core\n\ntask W:\n"
            '    save_json(42, "report.json")\n',
        )
        violations = [d for d in outside["diagnostics"] if d["code"] == "AE0400"]
        self.assertTrue(violations, "save_json outside allowed paths must violate")
        self.assertIn("report.json", violations[0]["message"])

        inside = self._check(
            project,
            "use ai.core\nuse data.core\n\ntask W:\n"
            '    save_json(42, "out/report.json")\n',
        )
        violations = [d for d in inside["diagnostics"] if d["code"] == "AE0400"]
        self.assertFalse(violations, "save_json inside allowed paths must pass")

    def test_allow_fs_write_gates_write_file(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = false\nallow_fs_write = [\"out/\"]\nallow_exec = false\n"
        )
        payload = self._check(
            project,
            "use ai.core\nuse sys.core\n\ntask W:\n"
            '    write_file("leak.txt", "data")\n',
        )
        self.assertTrue(
            any(d["code"] == "AE0400" for d in payload["diagnostics"]),
            payload["diagnostics"],
        )

    def test_path_traversal_blocked_by_capability(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = false\nallow_fs_write = [\"out/\"]\nallow_exec = false\n"
        )
        payload = self._check(
            project,
            "use ai.core\nuse sys.core\n\ntask W:\n"
            '    write_file("../escape.txt", "data")\n',
        )
        self.assertTrue(
            any(d["code"] == "AE0400" for d in payload["diagnostics"]),
            payload["diagnostics"],
        )

    def test_capability_violation_has_actionable_hint(self) -> None:
        project = self._project(
            "[permissions]\nallow_net = false\nallow_fs_write = [\"out/\"]\nallow_exec = false\n"
        )
        payload = self._check(project, "use ai.core\nuse llm.core\n")
        violation = next(d for d in payload["diagnostics"] if d["code"] == "AE0400")
        self.assertIn("allow_net", violation["hint"])
        self.assertIn("aether.toml", violation["hint"])


class FuzzedSyntaxTests(unittest.TestCase):
    """Fuzzed .ae inputs never crash the compiler: always structured JSON."""

    def test_fuzzed_inputs_are_structured(self) -> None:
        rng = random.Random(0xAE7E)
        soup = [
            "use ai.core\n",
            "task T:\n",
            "    x = tensor(\n",
            ")\n",
            "train model on dataset(epochs: -1) -> self_heal\n",
            'let s = ask llm("\x00\x01\x1f") -> model("m")\n',
            "serve m on port(99999999) -> route(\n",
            "   \t\t\n",
            "((((((((((\n",
            "fn f( -> float:\n",
            "repeat -5 times:\n",
            'export m -> "..\\..\\x"\n',
            "€𝄞emoji\n",
            "let a = 1; let b = 2\n",
            "while while while\n",
            "remember(\x00, nan)\n",
            '"unterminated string\n", "x", "y", "z", "w"\n',
            "load_csv('unterminated, target: 5) -> auto_hardware\n",
        ]
        crash_codes = set()
        for i in range(24):
            body = "".join(rng.choice(soup) for _ in range(rng.randint(1, 6)))
            case = ROOT / "_adv_fuzz.ae"
            case.write_text(body, newline="\n", encoding="utf-8")
            result = run_cli("check", "_adv_fuzz.ae")
            crash_codes.add(result.returncode)
            try:
                payload = json.loads(result.stdout)
            except ValueError:
                self.fail(f"fuzz case {i} produced non-JSON output: {result.stdout[:200]}")
            self.assertIn(payload.get("status"), ("error", "ok"))
            case.unlink()
        self.assertTrue(
            crash_codes <= {0, 1, 2},
            f"compiler crashed with exit codes {crash_codes}",
        )

    def test_compile_of_fuzzed_programs_never_panics(self) -> None:
        from aetherc.cbackend import find_toolchain

        if find_toolchain() is None:
            self.skipTest("no C compiler available")
        rng = random.Random(0xBEEF)
        fragments = [
            "use ai.core\n", "use sys.core\n", "task A:\n    log 1\n",
            "    x = tensor(8, 8) -> auto_hardware\n", "    write_file(\"o.txt\", x)\n",
            "    let y = 1 / 0\n", "fn g() -> str:\n    return 1\n",
            "    while 1 < 0 max_iters(2):\n        log \"x\"\n",
        ]
        for i in range(6):
            body = "".join(rng.choice(fragments) for _ in range(rng.randint(1, 4)))
            program = ROOT / "_adv_compile.ae"
            program.write_text(body, newline="\n", encoding="utf-8")
            result = run_cli("run", "_adv_compile.ae", "--target", "python", "--json")
            self.assertIn(result.returncode, (0, 1, 2, 3), result.stdout[:300])
            try:
                payload = json.loads(result.stdout)
            except ValueError:
                self.fail(f"case {i} produced non-JSON: {result.stdout[:200]}")
            self.assertIn(payload.get("status"), ("ok", "error"))
            program.unlink()


if __name__ == "__main__":
    unittest.main()
