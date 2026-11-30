<div align="center">

# ⬡ Aether (`.ae`)

### *A sandboxed, auditable intent compiler — bounded tabular ML pipelines and MCP agent workflows, compiled to standalone C99 binaries. Now with replayable audit traces, ONNX export, and a VS Code language server.*

You declare **what** the AI workload is. Aether decides **how** — and ships as a
**single standalone binary** that compiles your intent to multi-threaded C99
machine code: training, inference, HTTP servers, LLM calls, persistent memory.

![license](https://img.shields.io/badge/license-MIT-blue)
![release](https://img.shields.io/badge/release-v1.0.0-critical)
![standalone](https://img.shields.io/badge/standalone-aether.exe%20%28zero%20Python%29-critical)
![backend](https://img.shields.io/badge/backend-C99%20%2B%20OpenMP%20%2B%20Winsock2-orange)
![gpu](https://img.shields.io/badge/GPU-CUDA%20%5BExp.%5D%20%3E%20OpenCL%20%5BExp.%5D%20%3E%20C99%20dispatch-blueviolet)
![mcp](https://img.shields.io/badge/MCP-server%20%28stdio%20JSON--RPC%29-9cf)
![ci](https://img.shields.io/badge/CI-ubuntu%20%7C%20macos%20%7C%20windows-brightgreen)
![tests](https://img.shields.io/badge/tests-90%20passing-brightgreen)
![fuzz](https://img.shields.io/badge/fuzz-1000%20seeded%20cases-blue)

**[🌐 Landing Page](https://aether-ai-lang.github.io/aether/) ·
[📖 Spec](AETHER_SPEC.md) ·
[📦 Changelog](CHANGELOG.md) ·
[🔐 Security](SECURITY.md)**

</div>

---

## ⚡ 5-Line Quickstart

```powershell
git clone https://github.com/aether-ai-lang/aether.git
cd aether
python build_standalone.py              # one command → dist/aether.exe (19 MB, zero Python)
dist\aether.exe run hello_aether.ae     # .ae → C99 → machine code → results
dist\aether.exe bench examples\train_ai_agent.ae
```

No C compiler? Aether auto-falls back to its bundled Python/NumPy backend —
same language, same semantics, honestly reported.

## 📊 Reproducible Benchmark

```powershell
python benchmarks/reproduce.py
```

The harness records the OS, CPU, compiler, Python/NumPy/BLAS versions, fixed
seed, and thread count. Latest Windows 11 / 16-core Intel / GCC 16.2.0 /
Python 3.13.14 / NumPy 2.5.5 run (`AETHER_THREADS=4`):

| Backend | val_accuracy | val_loss | Train ms | Train/Val split |
|---|---:|---:|---:|---:|
| aether → python | 0.6900 | 0.8263 | 79.9 | 8000/2000 |
| aether → c | 0.6910 | 0.8643 | 57.4 | 8000/2000 |

The same script also feeds byte-identical AEB1 weights and f32 inputs to both
math stacks:

```text
max |Δ| = 2.98e-08  (rtol=0.0001, atol=1e-05)  →  PASS
```

> Timings are machine-specific observations, not a cross-backend speedup claim.
> Accuracy is measured on the held-out 20% split; backend RNG streams differ.



## 🔍 Audit Trace & ONNX Export

```powershell
aether trace examples/train_ai_agent.ae              # deterministic JSON audit trail
aether run examples/train_ai_agent.ae --trace-out trace.json
aether run examples/export_onnx.ae --target c         # native C99 → model.onnx
```

`aether trace` captures every compiler phase, applied `fix_patch`, hardware dispatch,
held-out validation metrics, memory recalls, and a timing-independent SHA-256 output
digest. `export model -> "model.onnx"` writes a standard ONNX protobuf graph using
zero-dependency Python or C99 serialization. Both exports pass the official ONNX
checker; onnxruntime matches the Aether forward pass bit-exactly in local verification.

## 🔌 VS Code Extension

```powershell
cd editors/vscode
npm install && npx vsce package
code --install-extension aether-lang-1.0.0.vsix
```

Syntax highlighting, live diagnostics, and **one-click self-healing** via the
`aether lsp` language server — fix_patch code actions appear inline as you type.
Set `aether.serverPath` to the absolute path of `aether.py` after installation.

## 🏗 Architecture

```
        your AI agent writes 4-9 lines of intent (.ae)  ──or──  speaks MCP
                                  |                                  |
                                  v                                  v
   +----------------------------------------------------------------+----------+
   |                       aether compiler                          |  aether  |
   |   lexer -> parser -> type checker -> fix_patch synthesis       |  mcp     |
   +----------------+------------------------------+----------------+ (stdio   |
                    | --target=cuda / opencl / c   | --target=python|  JSON-RPC)|
                    v                              v                +----------+
   +--------------------------------+   +---------------------------+
   |  .aether_build/<name>.c / .cu  |   | .aether_build/<name>.py   |
   |  standalone C99, CUDA kernels, |   | NumPy / OpenBLAS backend  |
   |  OpenCL host (runtime ICD)     |   +-------------+-------------+
   +----------------+---------------+               |
                    | gcc/nvcc/cl -O3               |
                    v                               |
   +--------------------------------+               |
   |  machine code: OpenMP, BLAS,   |               |
   |  HTTP server, LLM client,      |               |
   |  file I/O, memory, dispatch    |               |
   +----------------+---------------+               |
                    |                               |
                    v                               v
   +----------------------------------------------------------------+
   |  live events | JSON | HTTP | self-healing patches | reports    |
   +----------------------------------------------------------------+
```

## 🌐 Full-Stack in a Few Lines

```aether
use ai.core
use data.core
use agent.core
use llm.core

task SmartAgent:
    dataset = load_csv("data/readings.csv", target: "fault") -> auto_hardware
    model = classifier(in: 8, classes: 4) -> optimize(speed: max)
    while accuracy < 0.9 max_iters(4):
        train model on dataset(epochs: 2) -> self_heal
    remember("best_acc", accuracy)
    let reply = ask llm("Fault classifier at accuracy " + str(accuracy)) -> model("gpt-4o-mini")
    log reply
    export model -> "agent.ae.bin"
```

Serve any model over HTTP:

```aether
use ai.core
use web.core

task ServeAI:
    model = load_model("model.ae.bin") -> auto_hardware
    serve model on port(8080) -> route("/predict")
```

## 🛰 Flagship: Aether Sentinel

[`examples/aether_sentinel/`](examples/aether_sentinel/) is a complete autonomous
network anomaly detector: 400 labeled flow records → self-healing training with
held-out validation → best-model memory → ONNX + AEB1 export → native C99
`/predict` server. It distinguishes brute force, exfiltration, normal traffic,
and port scans under a strict `aether.toml` capability sandbox.

```powershell
cd examples/aether_sentinel
python ../../aether.py run sentinel.ae --task TrainSentinel --target c
python ../../aether.py trace sentinel.ae --task TrainSentinel --trace-out out/sentinel.trace.json
python ../../aether.py run sentinel.ae --task ServeSentinel --target c
```

## 🧰 What's inside

| Intent pack | Capabilities |
|---|---|
| `ai.core` | tensors, MLPs, classifiers, SGD+self-heal training, streaming inference, AEB1 + ONNX export |
| `data.core` | CSV ingestion, JSON load/save — native C99 file I/O |
| `agent.core` | loops, persistent memory across executions, LLM-backed `plan()` |
| `llm.core` **[Experimental]** | OpenAI-compatible chat from raw C99 sockets (WinHTTP/libcurl), mock mode |
| `web.core` | model-as-JSON-API servers, bearer auth, 1 MiB body limit |
| `sys.core` | file read/write, JSON field loading — machine-speed glue |

**Backends:** `--target=cuda` **[Experimental]** (training kernels) → `--target=opencl` **[Experimental]** (runtime ICD) →
`c` (OpenMP/AVX-512/OpenBLAS) → `python` — auto-dispatched, honestly reported.
**Agents:** `aether mcp` speaks the Model Context Protocol (check / self-heal /
compile / run / spec / bench). **Standalone:** `build_standalone.py` → one binary.

## 📚 Learn more

- [`AETHER_SPEC.md`](AETHER_SPEC.md) — full grammar, intents, error contract
- [`CHANGELOG.md`](CHANGELOG.md) — release-by-release history
- [`SECURITY.md`](SECURITY.md) — security model, hardening, reporting
- [`docs/index.html`](docs/index.html) — landing page (GitHub Pages)
- [`examples/`](examples/) — runnable demos for every feature

## 🧪 Tests

```powershell
python -m unittest discover -s tests -v
```

90 tests across both backends, including **1,000 seeded fuzz cases** (500 mutated
`.ae` inputs, 250 malformed CSVs, 250 corrupt AEB1 headers), Sentinel's live
four-class native HTTP detection, frozen CLI packaging, audit trace, ONNX, LSP,
capability-sandbox, HTTP inference, memory persistence, CUDA/OpenCL emission,
MCP flows, and control-flow semantics. CI runs the suite on Linux, macOS, and
Windows, with an additional ASan/UBSan gate on Ubuntu.

```powershell
python -m unittest tests.test_fuzz -v  # fuzz suite only
```

## License

[MIT](LICENSE) © 2026 Ermiyas — Founder of Aether
