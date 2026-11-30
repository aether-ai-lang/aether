# Aether Sentinel — Autonomous Network Anomaly Detector

A complete Aether application: 400 labeled flow records → self-healing classifier
→ held-out validation → best-model persistence → ONNX + AEB1 export → native C99
HTTP threat detection.

## Run it

From this directory (`examples/aether_sentinel/`):

### 1. Train and export the best model

```powershell
python ../../aether.py run sentinel.ae --task TrainSentinel --target c
```

The runtime uses a held-out 80/20 split. When validation accuracy improves, it
remembers the score in `sentinel.memory.json` and exports:

- `out/sentinel.onnx` — standard ONNX 13 graph
- `out/sentinel.ae.bin` — native AEB1 model used by the C99 server

### 2. Produce the replayable audit trace

```powershell
python ../../aether.py trace sentinel.ae --task TrainSentinel --trace-out out/sentinel.trace.json
```

The trace records validation accuracy, memory recalls, exports, hardware dispatch,
and a timing-independent SHA-256 output digest.

### 3. Start the native threat-detection server

```powershell
python ../../aether.py run sentinel.ae --task ServeSentinel --target c
```

Leave that process running, then query it from another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/predict -ContentType "application/json" -Body '{"features":[0.273032,0.241,14,0.196,1.469]}'
```

This sample is classified as `0` (`brute_force`). Override the port with
`AETHER_PORT`; set `AETHER_API_KEY` to require bearer authentication.

## Telemetry and predictions

| Field | Unit | Example threat signal |
|---|---|---|
| `packet_rate` | thousands of packets/second (kpps) | port scans exceed 0.9 |
| `byte_size` | KiB | exfiltration flows exceed 1.4 |
| `failed_logins` | count per flow | brute force starts at 8 |
| `port_entropy` | Shannon entropy (bits) | scans span many ports (>3.8) |
| `duration` | seconds | exfiltration persists longer |

Prediction IDs follow alphabetical label order:

| ID | Label |
|---:|---|
| 0 | `brute_force` |
| 1 | `exfiltration` |
| 2 | `normal` |
| 3 | `port_scan` |

## Sandbox

`aether.toml` permits network serving and restricts model writes to `out/`.
Changing an export to `../sentinel.ae.bin` or another undeclared path produces
`AE0400` at compile time. `sentinel.memory.json` is the runtime's atomic agent
memory file, managed separately from exported artifacts.
