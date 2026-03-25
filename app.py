"""
TensorTrust – Visual Integrity Auditor for AI Model Weights
Gradio dashboard: scan HuggingFace model IDs or local paths for
hash mismatches and structural anomalies before inference.

Usage:
    python app.py
    python app.py --model "openai-community/gpt2"  # auto-scan on start
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

# Ensure huggingface_hub compatibility before any HF imports
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gradio as gr

from auditor import TensorTrustAuditor, IntegrityReport
from visualizer import (
    plot_architecture,
    plot_hash_diff,
    plot_layer_groups,
    render_hash_table,
    render_status_badge,
    render_structural_table,
)

# ─── Config from environment ──────────────────────────────────────────────────

APP_HOST = os.getenv("TENSORTRUST_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("TENSORTRUST_PORT", "7860"))
APP_SHARE = os.getenv("TENSORTRUST_SHARE", "false").lower() in ("1", "true", "yes")
HF_TOKEN = os.getenv("HF_TOKEN", None)
CACHE_DIR = os.getenv("TENSORTRUST_CACHE_DIR", None)
REGISTRY_PATH = os.getenv("TENSORTRUST_REGISTRY_PATH", None)

# ─── Auditor singleton ────────────────────────────────────────────────────────

_auditor = TensorTrustAuditor(registry_path=REGISTRY_PATH)


# ─── Scan handler ─────────────────────────────────────────────────────────────

def run_scan(
    model_source: str,
    is_local: bool,
    known_arch: str,
) -> Tuple[str, str, str, plt.Figure, plt.Figure, plt.Figure]:
    """
    Main scan entry-point called by Gradio.
    Returns: (badge_html, hash_html, struct_html, arch_fig, groups_fig, hash_fig)
    """
    model_source = model_source.strip()
    if not model_source:
        empty = _empty_html("Enter a Model ID or local path, then click Scan.")
        return empty, empty, empty, _empty_fig(), _empty_fig(), _empty_fig()

    _auditor.reload_registry()

    if is_local:
        report = _auditor.audit_directory(model_source)
    else:
        report = _auditor.audit_hf_model(
            model_source,
            cache_dir=CACHE_DIR,
            token=HF_TOKEN,
        )

    badge = render_status_badge(report)
    hash_html = render_hash_table(report)
    struct_html = render_structural_table(report)

    arch_fig = plot_architecture(report)
    groups_fig = plot_layer_groups(report)
    hash_fig = plot_hash_diff(report)

    return badge, hash_html, struct_html, arch_fig, groups_fig, hash_fig


def _empty_html(msg: str = "") -> str:
    return f"""
<div style="background:#1e293b;border-radius:10px;padding:24px;
            text-align:center;color:#475569;font-size:14px">
  {msg or "Scan a model to see results"}
</div>"""


def _empty_fig() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.text(0.5, 0.5, "Run a scan to see visualisation",
            ha="center", va="center", color="#475569", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color("#334155")
    fig.tight_layout()
    return fig


# ─── Gradio UI ────────────────────────────────────────────────────────────────

CSS = """
#tensortrust-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border-bottom: 1px solid #334155;
    padding: 20px 24px;
    border-radius: 12px 12px 0 0;
}
.dark-panel {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}
footer { display: none !important; }
"""

HEADER_HTML = """
<div id="tensortrust-header">
  <div style="display:flex;align-items:center;gap:14px">
    <span style="font-size:36px">🛡️</span>
    <div>
      <h1 style="margin:0;font-size:24px;font-weight:800;color:#f1f5f9;
                 letter-spacing:-0.5px">TensorTrust</h1>
      <p style="margin:0;font-size:13px;color:#64748b">
        Visual Integrity Auditor for AI Model Weights
        &nbsp;·&nbsp; Detects hash tampering &amp; structural anomalies
      </p>
    </div>
  </div>
</div>
"""

SCAN_PRESETS = [
    "openai-community/gpt2",
    "facebook/opt-125m",
    "Qwen/Qwen2.5-1.5B-Instruct",
]


def build_interface() -> gr.Blocks:
    with gr.Blocks(
        css=CSS,
        title="TensorTrust — Visual Integrity Auditor",
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.indigo,
            neutral_hue=gr.themes.colors.slate,
        ),
    ) as demo:

        gr.HTML(HEADER_HTML)

        with gr.Row():
            # ── Left: Controls ───────────────────────────────────────────────
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("### Scan Target")

                model_input = gr.Textbox(
                    label="Model ID or Local Path",
                    placeholder="e.g. openai-community/gpt2  or  /path/to/model",
                    lines=1,
                    elem_classes=["dark-panel"],
                )

                is_local = gr.Checkbox(
                    label="Local path (skip HuggingFace download)",
                    value=False,
                )

                known_arch = gr.Dropdown(
                    label="Hint: Known Architecture (optional)",
                    choices=["(auto-detect)", "gpt2-small", "gpt2-medium",
                             "bert-base", "demo-tiny"],
                    value="(auto-detect)",
                )

                scan_btn = gr.Button(
                    "🔍 Scan Model",
                    variant="primary",
                    size="lg",
                )

                gr.Markdown("**Quick Presets**")
                with gr.Row():
                    for p in SCAN_PRESETS:
                        gr.Button(p.split("/")[-1], size="sm").click(
                            fn=lambda _p=p: _p,
                            outputs=model_input,
                        )

                gr.Markdown(
                    """
---
**How it works**

1. Downloads (or reads) model weight files
2. Computes SHA-256 hashes of each file
3. Compares against the mock registry
4. Analyses tensor names & shapes for anomalies
5. Renders this dashboard

**Status legend**

| Badge | Meaning |
|-------|---------|
| ✅ TRUSTED | Hashes match, structure clean |
| 🚨 TAMPERED | File hash mismatch detected |
| ⚠️ WARNING | Suspicious layers / unknown hashes |
| ❌ ERROR | Failed to load the model |
"""
                )

            # ── Right: Results ───────────────────────────────────────────────
            with gr.Column(scale=2):
                status_badge = gr.HTML(
                    value=_empty_html("Enter a model above and click Scan."),
                    label="Overall Status",
                )

                with gr.Tabs():
                    with gr.TabItem("Hash Verification"):
                        hash_html = gr.HTML(
                            value=_empty_html(),
                            label="Hash Check",
                        )
                        hash_fig = gr.Plot(label="Hash Diff Heatmap")

                    with gr.TabItem("Architecture Analysis"):
                        struct_html = gr.HTML(
                            value=_empty_html(),
                            label="Structural Analysis",
                        )
                        arch_fig = gr.Plot(label="Parameter Distribution")
                        groups_fig = gr.Plot(label="Layer Group Breakdown")

        # ── Wire up the scan button ──────────────────────────────────────────
        def _scan(model_src, local_flag, arch_hint):
            arch = "" if arch_hint == "(auto-detect)" else arch_hint
            return run_scan(model_src, local_flag, arch)

        scan_btn.click(
            fn=_scan,
            inputs=[model_input, is_local, known_arch],
            outputs=[status_badge, hash_html, struct_html,
                     arch_fig, groups_fig, hash_fig],
        )

        # Allow pressing Enter in the text box to trigger scan
        model_input.submit(
            fn=_scan,
            inputs=[model_input, is_local, known_arch],
            outputs=[status_badge, hash_html, struct_html,
                     arch_fig, groups_fig, hash_fig],
        )

    return demo


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TensorTrust Visual Integrity Auditor")
    parser.add_argument("--model", type=str, default="",
                        help="Auto-scan this model ID on startup")
    parser.add_argument("--local", action="store_true",
                        help="Treat --model as a local path")
    parser.add_argument("--port", type=int, default=APP_PORT)
    parser.add_argument("--host", type=str, default=APP_HOST)
    parser.add_argument("--share", action="store_true", default=APP_SHARE)
    args = parser.parse_args()

    demo = build_interface()

    print(f"\n🛡️  TensorTrust starting on http://{args.host}:{args.port}")
    if args.model:
        print(f"   Auto-scanning: {args.model}")

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        quiet=False,
    )


if __name__ == "__main__":
    main()
