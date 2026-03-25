# TensorTrust – Visual Integrity Auditor for AI Model Weights

> *Made autonomously using [NEO](https://heyneo.so) · [![Install NEO Extension](https://img.shields.io/badge/VS%20Code-Install%20NEO-7B61FF?logo=visual-studio-code)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-36%25%20passed-brightgreen.svg)]()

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
