#!/bin/bash
pip install huggingface_hub==0.20.3 --force-reinstall -q 2>&1
pip install safetensors>=0.4.0 numpy>=1.24.0 matplotlib>=3.7.0 pandas>=2.0.0 python-dotenv>=1.0.0 -q 2>&1
cd /root/projects/tensortrust-visual-integrity-auditor-for && python3 demo.py 2>&1
ls -la outputs/ 2>&1
