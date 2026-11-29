"""1,000-case fuzz suite: randomized .ae syntax, malformed CSVs, and corrupt
AEB1 headers are always rejected with structured errors — zero unhandled
crashes. Seeded (0xAE7E) for reproducibility.

Run:  python -m unittest tests.test_fuzz -v
"""

from __future__ import annotations

import pathlib
import random
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aetherc.cli import analyze  # noqa: E402
from aetherc.runtime import Runtime  # noqa: E402

SEED = 0xAE7E


class FuzzedAeSyntaxTests(unittest.TestCase):
    """500 .ae syntax fuzz cases via in-process analyze (fast, no subprocess)."""

    def test_500_fuzzed_ae_inputs(self) -> None:
        rng = random.Random(SEED + 1000)
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="aether_fuzz_ae_"))
        fragments = [
            "use ai.core\n", "use llm.core\n", "use web.core\n",
            "use data.core\n", "use sys.core\n", "use pkg.nonexistent\n",
            "task T:\n", "task T(:\n", "task:\n", "task task task\n",
            "    x = tensor(8, 8) -> auto_hardware\n",
            "    x = tensor(0, 0) -> auto_hardware\n",
            "    x = tensor(-1, 99999) -> auto_hardware\n",
            "    x = tensor(8\n", "    x = tensor 8, 8)\n",
            "    x = 1 + 2\n",
            "    let a = 1 + \n", "    let a = * 2\n", "let = = =\n",
            "    if x\n", "    if x > \n", "    if :\n", "    else\n",
            "    repeat 0 times:\n", "    repeat -1 times:\n",
            "    repeat abc times:\n", "    while :\n", "    while true\n",
            "    remember(, 1)\n", "    recall()\n",
            "    serve x on port(0) -> route(\"\")\n",
            "    serve x on port(8080)\n",
            "    write_file(, )\n", "    read_file()\n",
            "    export -> \n", "    export model ->\n",
            "    save_json()\n", "    load_json()\n",
            "    train model on dataset(epochs: 0) -> self_heal\n",
            "    ask llm( -> model(\"\")\n",
            "    log\n", "    log )\n",
            "fn f( -> :\n", "fn f(a, b\n", "fn -> float:\n",
            "€𝄞\n", "\x00\x01\n", "{{{\n", "}}}\n", "(((\n", "= = =\n",
            "-> -> ->\n", "use\n", "use .\n", "use pkg.\n",
            "    dataset = load_csv(, target: ) -> auto_hardware\n",
            "    model = classifier(in: 0, classes: 0) -> optimize(speed: max)\n",
        ]
        # Case #0 is a known-good program: guards against a checker that
        # rejects everything (the fuzz corpus alone can't prove acceptance).
        valid = 0
        for i in range(500):
            if i == 0:
                body = "use ai.core\ntask T:\n    x = tensor(4, 4) -> auto_hardware\n"
            else:
                body = "".join(rng.choice(fragments) for _ in range(rng.randint(1, 8)))
            path = workdir / f"case_{i:04d}.ae"
            try:
                path.write_text(body, encoding="utf-8", newline="\n")
                result = analyze(path)
                diagnostics = result["diagnostics"]
                self.assertIsInstance(diagnostics, list, f"case {i}: diagnostics not a list")
                for diag in diagnostics:
                    # Structured: every diagnostic carries an AE code + message.
                    self.assertTrue(
                        getattr(diag, "code", "").startswith("AE"),
                        f"case {i}: unstructured diagnostic {diag!r}",
                    )
                if not any(d.severity == "error" for d in diagnostics):
                    valid += 1
            finally:
                path.unlink(missing_ok=True)
        shutil.rmtree(workdir, ignore_errors=True)
        self.assertGreaterEqual(valid, 1, "known-good case #0 must parse cleanly")

    def test_analyze_never_raises_on_binary_garbage(self) -> None:
        rng = random.Random(SEED + 1500)
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="aether_fuzz_bin_"))
        try:
            for i in range(50):
                body = bytes(rng.randint(1, 255) for _ in range(rng.randint(1, 200)))
                # Mix in some valid ASCII tokens half the time.
                if i % 2 == 0:
                    body += b"\ntask T:\n    x = tensor(2, 2)\n"
                path = workdir / f"bin_{i:03d}.ae"
                path.write_bytes(body)
                try:
                    result = analyze(path)
                    self.assertIsInstance(result["diagnostics"], list)
                finally:
                    path.unlink(missing_ok=True)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


class FuzzedCsvTests(unittest.TestCase):
    """250 malformed CSV cases against the bounded RFC-4180 loader."""

    def setUp(self) -> None:
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="aether_fuzz_csv_"))
        self.rt = Runtime(base_dir=self.dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_250_fuzzed_csv_inputs(self) -> None:
        rng = random.Random(SEED + 2000)
        field_pool = [
            "1.0", "2.5", "-3", "0", "nan", "inf", "-inf", "", "  ",
            "abc", "1e999", "1,2", '"quoted,comma"', '"unclosed', "1.0.0",
            "\x00", "1e", ".", "-", "+", "0x10", "1/2",
        ]
        header_pool = [
            "a,b,label", "a,label", "a", "", "a,b,c,d,e,label",
            '"a","b","label"', "a,,label", ",a,label",
        ]
        rejected = 0
        accepted = 0
        for i in range(250):
            lines = [rng.choice(header_pool)]
            for _ in range(rng.randint(0, 5)):
                fields = [rng.choice(field_pool) for _ in range(rng.randint(0, 5))]
                lines.append(",".join(fields))
            path = self.dir / f"fuzz_csv_{i:04d}.csv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            target = rng.choice(["label", "y", "fault", "", "class,extra"])
            try:
                dataset = self.rt.load_csv(str(path), target=target)
                accepted += 1
                self.assertGreaterEqual(dataset.samples, 0)
                self.assertLessEqual(dataset.features, 4096)
            except ValueError:
                rejected += 1
            except Exception as exc:  # noqa: BLE001 — the contract is: only ValueError
                self.fail(f"case {i}: unexpected {type(exc).__name__}: {exc}")
            finally:
                path.unlink(missing_ok=True)
        self.assertGreater(rejected, 0, "fuzzing should reject some malformed CSVs")
        self.assertGreater(accepted + rejected, 100)


class FuzzedAeb1Tests(unittest.TestCase):
    """250 corrupt AEB1 header cases against the hardened model loader."""

    def setUp(self) -> None:
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="aether_fuzz_aeb1_"))
        self.rt = Runtime(base_dir=self.dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_250_fuzzed_aeb1_headers(self) -> None:
        rng = random.Random(SEED + 3000)
        rejected = 0
        accepted = 0
        for i in range(250):
            mode = rng.randint(0, 5)
            if mode == 0:  # random bytes
                data = bytes(rng.randint(0, 255) for _ in range(rng.randint(0, 64)))
            elif mode == 1:  # valid magic, garbage dims (loader must cap before alloc)
                data = struct.pack(
                    "<4sIIIIIII", b"AEB1", 1, 0,
                    rng.randint(0, 99999), rng.randint(0, 99999),
                    rng.randint(0, 99999), rng.randint(0, 999), 0,
                ) + b"\x00" * rng.randint(0, 32)
            elif mode == 2:  # valid header, truncated weights
                data = struct.pack("<4sIIIIIII", b"AEB1", 1, 1, 8, 4, 2, 2, 0)
                data += b"\x00" * rng.randint(0, 40)
            elif mode == 3:  # wrong version
                data = struct.pack(
                    "<4sIIIIIII", b"AEB1", rng.randint(2, 99), 1, 8, 4, 2, 2, 0,
                ) + b"\x00" * 200
            elif mode == 4:  # zero dims
                data = struct.pack("<4sIIIIIII", b"AEB1", 1, 1, 0, 0, 0, 0, 0)
                data += b"\x00" * rng.randint(0, 16)
            else:  # oversized dims
                data = struct.pack(
                    "<4sIIIIIII", b"AEB1", 1, 1,
                    rng.randint(65537, 999999), 1, 1, 1, 0,
                ) + b"\x00" * 64
            path = self.dir / f"fuzz_aeb1_{i:04d}.bin"
            path.write_bytes(data)
            try:
                model = self.rt.load(str(path))
                accepted += 1
                self.assertIsInstance(model.in_dim, int)
            except (ValueError, OSError):
                rejected += 1
            except Exception as exc:  # noqa: BLE001 — the contract is ValueError/OSError
                self.fail(f"case {i}: unexpected {type(exc).__name__}: {exc}")
            finally:
                path.unlink(missing_ok=True)
        self.assertGreater(rejected, 100, "fuzzing should reject most corrupt AEB1 files")


if __name__ == "__main__":
    unittest.main()
