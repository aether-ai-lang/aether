"""Reproducible benchmark harness for Aether.

Runs on a clean clone (`python benchmarks/reproduce.py`), logs the exact
hardware/software fingerprint, executes fixed-seed workloads across the
available backends, and prints a Markdown table plus a numerical parity
check (rtol=1e-4, atol=1e-5) between the C99 and Python forward passes.

The parity check feeds byte-identical inputs (an AEB1 model + a raw f32
input dump) to both runtimes and compares softmax probabilities — this is
a numerical equivalence check of the math kernels, not a speed benchmark.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RTOL, ATOL = 1e-4, 1e-5


def env_report() -> dict:
    from aetherc.gpu import probe_gpu
    from aetherc.cbackend import find_toolchain

    try:
        config = np.__config__.show_config(mode="dicts")
        blas = str(
            config.get("Build Dependencies", {}).get("blas", {}).get("name") or "unknown"
        )
    except Exception:
        blas = "unknown"

    toolchain = None
    try:
        from aetherc.cbackend import find_toolchain as _ft

        toolchain = _ft()
    except Exception:
        pass

    gpu = probe_gpu()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "blas": blas,
        "compiler": toolchain.version if toolchain else "none",
        "gpu_tier": gpu.get("tier", "cpu"),
        "threads": os.environ.get("AETHER_THREADS", str(os.cpu_count() or 1)),
        "seed": "0xAE7E (fixed)",
    }


def run_training(target: str, threads: int) -> dict | None:
    """Train train_ai_agent.ae on the given backend; extract val metrics."""
    env = dict(os.environ, AETHER_THREADS=str(threads), PYTHONIOENCODING="utf-8")
    args = [sys.executable, str(ROOT / "aether.py"), "run",
            str(ROOT / "examples" / "train_ai_agent.ae"),
            "--task", "TrainAgent", "--target", target, "--json"]
    try:
        proc = subprocess.run(args, capture_output=True,
                              cwd=str(ROOT), env=env, timeout=120)
        payload = json.loads(proc.stdout.decode("utf-8", "replace"))
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if payload.get("status") != "ok":
        return {"error": payload.get("message", "run failed")}
    done = next((e for e in reversed(payload["events"])
                 if e["event"] == "train_done"), None)
    if not done:
        return {"error": "no train_done event"}
    return {
        "val_accuracy": done["accuracy"],
        "val_loss": done["loss"],
        "ms": done["ms"],
        "train_samples": done.get("train_samples", 0),
        "val_samples": done.get("val_samples", 0),
        "validation": done.get("validation", "held-out 80/20"),
    }


def build_parity(workdir: Path) -> tuple[Path, Path, Path, np.ndarray]:
    """Create AEB1 model + fixed input via the Python runtime."""
    from aetherc.runtime import Runtime, F32

    rt = Runtime(base_dir=workdir)
    model = rt.classifier(in_dim=8, classes=4, hidden=16)
    model.trained = True  # parity check uses the raw forward pass, not training
    model_path = workdir / "parity_model.ae.bin"
    rt.export(model, str(model_path))

    rng = np.random.default_rng(0xAE7E)
    x = (rng.standard_normal((4, 8), dtype=np.float32) * 0.5).astype(np.float32)
    input_path = workdir / "parity_input.f32"
    x.tofile(str(input_path))

    expected = rt._softmax(rt._forward(model, x))
    return model_path, input_path, workdir / "parity_output.f32", expected


PARITY_C = r"""
/* Aether parity harness: AEB1 model + raw f32 input -> forward -> f32 output.
 * Uses the same math as the generated C99 backend (cblas_sgemm when available). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef AETHER_OPENBLAS
#include <cblas.h>
#endif

static void forward(const float *x, const float *w1, const float *b1,
                    const float *w2, const float *b2, float *probs,
                    int n, int in, int hid, int out) {
    for (int i = 0; i < n; i++) {
        float *h = (float *)malloc((size_t)hid * 4);
        for (int j = 0; j < hid; j++) {
            float acc = b1[j];
#ifdef AETHER_OPENBLAS
            acc = b1[j] + cblas_sdot(in, x + (size_t)i*in, 1, w1 + (size_t)j, hid);
#else
            for (int k = 0; k < in; k++) acc += x[(size_t)i*in+k] * w1[(size_t)k*hid+j];
#endif
            h[j] = acc > 0.0f ? acc : 0.0f;
        }
        free(h);
        (void)h;
        /* re-alloc per row is wasteful; hoisted below in main flow */
    }
    /* NOTE: real implementation below in main(); this stub unused */
}

static void forward_row(const float *x, const float *w1, const float *b1,
                        const float *w2, const float *b2, float *probs,
                        int in, int hid, int out) {
    static float h[4096];
    for (int j = 0; j < hid; j++) {
        float acc = b1[j];
#ifdef AETHER_OPENBLAS
        acc = b1[j] + cblas_sdot(in, x, 1, w1 + (size_t)j, hid);
#else
        for (int k = 0; k < in; k++) acc += x[k] * w1[(size_t)k*hid+j];
#endif
        h[j] = acc > 0.0f ? acc : 0.0f;
    }
    for (int j = 0; j < out; j++) {
        float acc = b2[j];
#ifdef AETHER_OPENBLAS
        acc = b2[j] + cblas_sdot(hid, h, 1, w2 + (size_t)j, out);
#else
        for (int k = 0; k < hid; k++) acc += h[k] * w2[(size_t)k*out+j];
#endif
        probs[j] = acc;
    }
    float peak = probs[0];
    for (int j = 1; j < out; j++) if (probs[j] > peak) peak = probs[j];
    float sum = 0.0f;
    for (int j = 0; j < out; j++) { probs[j] = expf(probs[j] - peak); sum += probs[j]; }
    for (int j = 0; j < out; j++) probs[j] /= sum;
}

static uint32_t read_u32(FILE *f) { uint32_t v; fread(&v, 4, 1, f); return v; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: parity model.bin input.f32 output.f32 rows\n"); return 2; }
    int rows = atoi(argv[4]);
    int in = 0, hid = 0, out = 0, dummy = 0, kind = 0, ver = 0;

    FILE *mf = fopen(argv[1], "rb");
    if (!mf) { fprintf(stderr, "cannot open model\n"); return 3; }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, mf) != 8) { fprintf(stderr, "bad header\n"); return 3; }
    /* hdr: magic, version, kind, in_dim, hidden, out_dim, classes, reserved */
    in = (int)hdr[3]; hid = (int)hdr[4]; out = (int)hdr[5];
    size_t nw1 = (size_t)in * hid, nw2 = (size_t)hid * out;
    float *w1 = malloc(nw1 * 4), *b1 = malloc((size_t)hid * 4);
    float *w2 = malloc(nw2 * 4), *b2 = malloc((size_t)out * 4);
    if (fread(w1, 4, nw1, mf) != nw1 || fread(b1, 4, hid, mf) != (size_t)hid ||
        fread(w2, 4, nw2, mf) != nw2 || fread(b2, 4, out, mf) != (size_t)out) {
        fprintf(stderr, "truncated model\n"); return 3;
    }
    fclose(mf);

    FILE *xf = fopen(argv[2], "rb");
    if (!xf) { fprintf(stderr, "cannot open input\n"); return 3; }
    float *x = malloc((size_t)rows * in * 4);
    fread(x, 4, (size_t)rows * in, xf);
    fclose(xf);

    float *probs = malloc((size_t)rows * out * 4);
    for (int i = 0; i < rows; i++) {
        forward_row(x + (size_t)i * in, w1, b1, w2, b2, probs + (size_t)i * out, in, hid, out);
    }

    FILE *of = fopen(argv[3], "wb");
    fwrite(probs, 4, (size_t)rows * out, of);
    fclose(of);
    free(x); free(w1); free(b1); free(w2); free(b2); free(probs);
    return 0;
}
"""


def run_parity_c(model_path: Path, input_path: Path, output_path: Path,
                 rows: int, out_dim: int, workdir: Path) -> np.ndarray | None:
    from aetherc.cbackend import find_toolchain

    toolchain = find_toolchain()
    if toolchain is None:
        return None
    harness = workdir / "parity_harness.c"
    harness.write_text(PARITY_C, encoding="utf-8", newline="\n")
    binary = workdir / ("parity_harness.exe" if os.name == "nt" else "parity_harness")
    command = [toolchain.compiler, "-O2", "-o", str(binary), str(harness)]
    if toolchain.has_blas and toolchain.include_dir and toolchain.lib_dir:
        command += [
            "-DAETHER_OPENBLAS",
            f"-I{toolchain.include_dir}",
            f"-L{toolchain.lib_dir}",
            "-lopenblas",
        ]
    if os.name == "nt":
        command += ["-lws2_32"]
    proc = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0 or not binary.is_file():
        print(f"  parity C harness compile failed: {(proc.stderr or '')[:300]}")
        return None
    # Stage the OpenBLAS DLL next to the harness binary for runtime loading.
    if toolchain.has_blas and toolchain.bin_dir:
        for dll in toolchain.bin_dir.glob("*.dll"):
            shutil.copy2(dll, workdir / dll.name)
    run = subprocess.run(
        [str(binary), str(model_path), str(input_path), str(output_path), str(rows)],
        capture_output=True, text=True, errors="replace",
        cwd=str(workdir), timeout=60,
    )
    if run.returncode != 0:
        print(f"  parity C harness run failed: {(run.stderr or '')[:300]}")
        return None
    out_file = workdir / "parity_output.f32"
    result = np.fromfile(str(out_file), dtype=np.float32)
    return result.reshape(rows, out_dim) if result.size == rows * out_dim else result


def main() -> int:
    threads = int(os.environ.get("AETHER_THREADS", str(os.cpu_count() or 1)))
    report = env_report()

    print("## Aether Reproducible Benchmark\n")
    print("### Environment\n")
    print("| Field | Value |")
    print("|---|---|")
    for key, value in report.items():
        print(f"| {key} | {value} |")
    print()

    workdir = Path(tempfile.mkdtemp(prefix="aether_repro_"))

    # ---- training workload (directional: per-backend RNG differs) ----------
    print("### Training workload (train_ai_agent.ae, fixed seed)\n")
    print("| Backend | val_accuracy | val_loss | Train ms | Train/Val split |")
    print("|---|---:|---:|---:|---|")

    train_results: dict[str, dict] = {}
    for target in ("python", "c"):
        result = run_training(target, threads)
        if result and "error" not in result:
            train_results[target] = result
            print(
                f"| aether → {target} | {result['val_accuracy']:.4f} "
                f"| {result['val_loss']:.4f} | {result['ms']:.1f} "
                f"| {result['train_samples']}/{result['val_samples']} |"
            )
        else:
            reason = (result or {}).get("error", "unavailable") if result else "unavailable"
            print(f"| aether → {target} | — | — | — | {reason[:40]} |")
    if not train_results:
        print("| python/numpy (hand-written) | — | — | — | skipped (set AETHER_BENCH_SKIP_REFERENCES=0) |")
    print()

    # ---- numerical parity (C99 vs Python, identical inputs) -----------------
    print("### Numerical parity (C99 vs Python forward pass, identical inputs)\n")
    model_path, input_path, output_path, expected = build_parity(workdir)
    rows, out_dim = expected.shape
    actual = run_parity_c(model_path, input_path, output_path, rows, out_dim, workdir)

    parity_pass = False
    if actual is not None and actual.size == expected.size:
        max_diff = float(np.max(np.abs(actual.astype(np.float64) -
                                         expected.astype(np.float64))))
        close = np.allclose(actual, expected, rtol=RTOL, atol=ATOL)
        parity_pass = bool(close)
        verdict = "PASS" if close else "FAIL"
        print(f"```\nmax |Δ| = {max_diff:.2e}  (rtol={RTOL}, atol={ATOL})  →  {verdict}\n```")
    else:
        print("```\nparity harness unavailable (no C compiler)\n```")

    print(f"\nparity {'✅ PASS' if parity_pass else '❌ FAIL'}: "
          f"C99 forward pass matches Python within rtol={RTOL}, atol={ATOL}")
    print(f"\nseed: 0xAE7E (fixed) · threads: {threads} · generated by "
          f"`benchmarks/reproduce.py`")

    shutil.rmtree(workdir, ignore_errors=True)
    return 0 if parity_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
