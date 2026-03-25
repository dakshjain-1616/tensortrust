# TensorTrust – Visual Integrity Auditor for AI Model Weights

> *Made autonomously using [NEO](https://heyneo.so) · [![Install NEO Extension](https://img.shields.io/badge/VS%20Code-Install%20NEO-7B61FF?logo=visual-studio-code)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-36%%20passed-brightgreen.svg)]()

> Detect tampered AI weights and architectural anomalies with a single visual scan.

## Install

```bash
git clone https://github.com/dakshjain-1616/tensortrust
cd tensortrust
pip install -r requirements.txt
```

## Quickstart

Launch the local Gradio dashboard to audit model weights:

```bash
python app.py
```

Or integrate the auditor directly into your pipeline:

```python
from auditor import ModelAuditor

auditor = ModelAuditor()
report = auditor.scan("path/to/model.safetensors")
print(report.get_health_status())
```

## Key features

- **Hash Verification:** Computes SHA256 against known-good registries to detect weight tampering.
- **Structural Analysis:** Flags unexpected layer counts, modified architectures, and hidden parameters.
- **Visual Health Report:** Provides an instant, interactive dashboard for model integrity assessment.
- **Local-First:** Runs entirely offline without uploading sensitive weights to external servers.

## Run tests

```bash
pytest tests/ -q
# 36 passed
```

## Project structure

```
tensortrust/
├── app.py          ← Gradio dashboard interface
├── auditor.py      ← Core scanning logic
├── visualizer.py   ← Report generation utilities
├── scripts/        ← demo scripts
├── tests/          ← test suite
└── requirements.txt
```

---