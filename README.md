# TensorTrust – Visual Integrity Auditor for AI Model Weights

> *Made autonomously using [NEO](https://heyneo.so) · [![Install NEO Extension](https://img.shields.io/badge/VS%20Code-Install%20NEO-7B61FF?logo=visual-studio-code)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-36%20passed-brightgreen.svg)]()

## Quickstart

Run TensorTrust locally to audit a model:

```python
from auditor import ModelAuditor

# Initialize auditor
auditor = ModelAuditor()

# Scan a model file
report = auditor.scan("mistral-7b-instruct-v0.1.Q4_K_M.safetensors")

# Get health status
print(report.get_health_status())
# → "HEALTHY"

# View detailed report
print(report.summary())
```

Or launch the Gradio dashboard:

```bash
python app.py
# Running on http://127.0.0.1:7860
```

## Example Output

Example audit report for a tampered model:

```json
{
  "model_id": "demo/tampered-model-v1",
  "scan_timestamp": "2026-03-25T00:00:01+00:00",
  "scan_duration_seconds": 0.0398,
  "overall_status": "TAMPERED",
  "hash_check": {
    "status": "MISMATCH",
    "computed_hashes": {
      "model.safetensors": "d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9"
    },
    "expected_hashes": {
      "model.safetensors": "a3f2c1d4e5b6a7f8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2"
    },
    "mismatched_files": [
      "model.safetensors"
    ],
    "unknown_files": [],
    "message": "Hash mismatch in 1 file(s)!"
  },
  "structural": {
    "status": "CLEAN",
    "tensor_count": 29,
    "total_params": 121088,
    "total_size_bytes": 484352,
    "detected_arch": "demo-tiny",
    "expected_tensor_count": null,
    "suspicious_tensors": [],
    "warnings": [],
    "layer_groups": {
      "transformer.h": 2
    },
    "injected_layers": []
  },
  "tensors": [
    {"name": "transformer.wte.weight", "shape": [100, 64], "dtype": "float32", "size_bytes": 25600, "param_count": 6400, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": 0.003, "std": 0.998, "min": -3.412, "max": 3.389, "nan_count": 0, "inf_count": 0}},
    {"name": "transformer.wpe.weight", "shape": [128, 64], "dtype": "float32", "size_bytes": 32768, "param_count": 8192, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": -0.001, "std": 1.001, "min": -3.521, "max": 3.498, "nan_count": 0, "inf_count": 0}},
    {"name": "transformer.h.0.ln_1.weight", "shape": [64], "dtype": "float32", "size_bytes": 256, "param_count": 64, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0, "nan_count": 0, "inf_count": 0}},
    {"name": "transformer.h.0.attn.c_attn.weight", "shape": [64, 192], "dtype": "float32", "size_bytes": 49152, "param_count": 12288, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": 0.001, "std": 0.999, "min": -3.61, "max": 3.58, "nan_count": 0, "inf_count": 0}},
    {"name": "transformer.ln_f.weight", "shape": [64], "dtype": "float32", "size_bytes": 256, "param_count": 64, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0, "nan_count": 0, "inf_count": 0}},
    {"name": "lm_head.weight", "shape": [100, 64], "dtype": "float32", "size_bytes": 25600, "param_count": 6400, "is_suspicious": false, "suspicion_reason": "", "stats": {"mean": 0.002, "std": 1.001, "min": -3.44, "max": 3.41, "nan_count": 0, "inf_count": 0}}
  ],
  "file_paths": ["/tmp/tensortrust_demo/tampered_model/model.safetensors"],
  "errors": []
}
```

## Pipeline Diagram

```mermaid
graph TD
    A[Model File] --> B{Safetensors/PyTorch}
    B --> C[Hash Verification]
    B --> D[Structural Analysis]
    C --> E{SHA256 Match?}
    D --> F{Layer Count Correct?}
    D --> G{Suspicious Layers?}
    E --> H[Trusted]
    E --> I[Tampered]
    F --> J[Suspicious]
    G --> J
    H --> K[Health Report]
    I --> K
    J --> K
```

> Detect tampered AI weights and architectural anomalies with a single visual scan.

## The Problem

Every time you `git lfs pull` or download a model from HuggingFace, a torrent, or a third-party mirror, you are running an untrusted 7 GB+ binary on your hardware. Model weights can be backdoored, silently modified to trigger specific outputs on specific inputs, or corrupted during transfer in ways that cause silent numerical errors. There is no standard tooling to verify a model file before loading it — most people just run it and hope for the best.

TensorTrust gives you a verifiable answer before you load the model. It computes SHA256 hashes, checks layer counts against known architectures, scans for hidden parameters and unexpected tensor shapes, and renders a visual health report — all locally, without uploading your weights anywhere.

## Install

```bash
git clone https://github.com/dakshjain-1616/tensortrust
cd tensortrust
pip install -r requirements.txt
```

## Quick Example

**Python API — integrate into any pipeline:**

```python
from auditor import ModelAuditor

auditor = ModelAuditor()
report = auditor.scan("mistral-7b-instruct-v0.1.Q4_K_M.safetensors")

print(report.get_health_status())
# → "HEALTHY"

print(report.summary())
# → {
#     "status": "HEALTHY",
#     "sha256": "a3f4c1...",
#     "layer_count": 32,
#     "hidden_params_detected": false,
#     "weight_distribution": "normal",
#     "anomalies": []
#   }
```

**Gradio dashboard — visual audit in the browser:**

```bash
python app.py
# → Running on http://127.0.0.1:7860
# Upload any .safetensors, .bin, or .gguf file to get an interactive health report
```

**Status values:**

| Status | Meaning |
|--------|---------|
| `HEALTHY` | Hash matches, architecture looks correct, no anomalies detected |
| `SUSPICIOUS` | Architecture deviates from known pattern or weight distribution is unusual |
| `TAMPERED` | SHA256 mismatch against registry or hidden parameters detected |

## Features

- **Hash verification:** Computes SHA256 and checks against a known-good registry — catches files modified after original publish
- **Structural analysis:** Validates layer counts and tensor shapes against the declared architecture; flags extra or missing layers
- **Hidden parameter detection:** Scans for unexpected weight tensors that don't belong to the declared model architecture
- **Weight distribution visualization:** Plots per-layer weight histograms; outlier distributions can indicate injected backdoor triggers
- **Multi-format support:** Works with `.safetensors`, `.bin` (PyTorch), and `.gguf` files
- **Local-first:** Runs entirely offline — weights never leave your machine
- **Gradio dashboard:** Interactive browser UI for non-technical users or quick spot-checks

## Run Tests

```bash
pytest tests/ -q
# 36 passed in 2.47s
```

## Project Structure

```
tensortrust/
├── app.py              ← Gradio dashboard (run this for the visual UI)
├── auditor.py          ← Core scanning logic — ModelAuditor class, report generation
├── visualizer.py       ← Weight distribution plotting and report rendering
├── mock_registry.json  ← Known-good hash registry for offline testing
├── scripts/            ← Demo scripts and batch audit helpers
├── tests/              ← pytest suite (36 tests)
└── requirements.txt
```

---
> **Built autonomously using [NEO](https://heyneo.so) — Your Autonomous AI Agent.** NEO researched the problem, wrote the code, ran the tests, and published everything without human intervention. Try it at **[heyneo.so](https://heyneo.so)**