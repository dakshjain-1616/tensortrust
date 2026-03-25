"""
TensorTrust – Demo Script
Runs all three integrity scenarios without any API keys or internet access.
Produces real output files in outputs/ directory.

Usage:
    python demo.py
"""

import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# ─── Bootstrap: make sure we can import our modules ──────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from auditor import (
    TensorTrustAuditor,
    IntegrityReport,
    build_mock_model_tensors,
    save_mock_model,
    compute_file_hash,
    save_registry,
    SAFETENSORS_AVAILABLE,
)
from visualizer import (
    plot_architecture,
    plot_hash_diff,
    plot_layer_groups,
    render_status_badge,
    render_hash_table,
    render_structural_table,
    _fmt_params,
    _fmt_bytes,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Output directory ─────────────────────────────────────────────────────────

OUTPUTS_DIR = Path(os.getenv("TENSORTRUST_OUTPUT_DIR", "outputs"))
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_FILE = OUTPUTS_DIR / "demo_registry.json"


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _banner(title: str) -> None:
    width = 64
    print("\n" + "─" * width)
    print(f"  {title}")
    print("─" * width)


def _save_figure(fig: plt.Figure, name: str) -> Path:
    dest = OUTPUTS_DIR / name
    fig.savefig(str(dest), dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return dest


def _save_report_json(report: IntegrityReport, name: str) -> Path:
    dest = OUTPUTS_DIR / name
    with open(dest, "w") as f:
        f.write(report.to_json())
    return dest


def _save_html_report(report: IntegrityReport, name: str) -> Path:
    dest = OUTPUTS_DIR / name
    badge = render_status_badge(report)
    hash_html = render_hash_table(report)
    struct_html = render_structural_table(report)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>TensorTrust Report – {report.model_id}</title>
  <style>
    body {{ background:#0f172a; color:#f1f5f9; font-family:'Segoe UI',system-ui,sans-serif;
            margin:0; padding:24px; }}
    h1   {{ color:#6366f1; font-size:22px; }}
    .section {{ margin-bottom:24px; }}
    code {{ background:#1e293b; padding:2px 6px; border-radius:4px; font-size:12px; }}
    table {{ border-collapse:collapse; width:100%; }}
    th,td {{ padding:8px 12px; border:1px solid #334155; font-size:12px; }}
    th {{ background:#334155; }}
  </style>
</head>
<body>
  <h1>🛡️ TensorTrust Integrity Report</h1>
  <p style="color:#64748b;font-size:13px">
    Generated: {datetime.now(timezone.utc).isoformat()} &nbsp;·&nbsp;
    TensorTrust v1.0.0
  </p>
  <div class="section">{badge}</div>
  <div class="section">{hash_html}</div>
  <div class="section">{struct_html}</div>
  <div class="section">
    <h3 style="color:#94a3b8;font-size:14px;letter-spacing:1px">TENSOR LIST</h3>
    <table>
      <thead>
        <tr>
          <th>Name</th><th>Shape</th><th>Dtype</th>
          <th>Params</th><th>Suspicious</th>
        </tr>
      </thead>
      <tbody>
        {''.join(
          f"<tr style='background:{'#ef444422' if t.is_suspicious else ''}'>"
          f"<td><code>{t.name}</code></td>"
          f"<td>{t.shape}</td>"
          f"<td>{t.dtype}</td>"
          f"<td>{t.param_count:,}</td>"
          f"<td>{'⚠️ ' + t.suspicion_reason if t.is_suspicious else '✅'}</td>"
          f"</tr>"
          for t in report.tensors
        )}
      </tbody>
    </table>
  </div>
</body>
</html>"""
    with open(dest, "w") as f:
        f.write(html)
    return dest


def _print_report_summary(report: IntegrityReport) -> None:
    print(f"\n  Status  : {report.status_emoji}  {report.overall_status}")
    print(f"  Model   : {report.model_id}")
    print(f"  Tensors : {report.structural.tensor_count}")
    print(f"  Params  : {_fmt_params(report.structural.total_params)}")
    print(f"  Size    : {_fmt_bytes(report.structural.total_size_bytes)}")
    print(f"  Hash    : {report.hash_check.status} — {report.hash_check.message}")
    print(f"  Struct  : {report.structural.status}")
    if report.structural.warnings:
        for w in report.structural.warnings:
            print(f"            ⚠ {w}")
    if report.structural.injected_layers:
        print(f"  Injected: {report.structural.injected_layers}")
    if report.errors:
        print(f"  Errors  : {report.errors}")
    print(f"  Duration: {report.scan_duration_seconds:.4f}s")


# ─── Scenario 1: Clean model (TRUSTED) ───────────────────────────────────────

def scenario_trusted(work_dir: Path, auditor: TensorTrustAuditor) -> IntegrityReport:
    _banner("SCENARIO 1 — Clean model  →  Expected: ✅ TRUSTED")

    model_dir = work_dir / "clean_model"
    save_mock_model(str(model_dir), filename="model.safetensors", seed=42)

    # Register as known-good
    auditor.register_clean_model(
        str(model_dir),
        model_key="demo/clean-model-v1",
        description="Demo clean GPT-2-tiny weights (seed=42)",
    )
    auditor.reload_registry()

    report = auditor.audit_directory(str(model_dir), model_key="demo/clean-model-v1")
    _print_report_summary(report)
    assert report.overall_status == "TRUSTED", f"Expected TRUSTED, got {report.overall_status}"
    print("  ✓ Assertion passed: overall_status == TRUSTED")
    return report


# ─── Scenario 2: Tampered file (TAMPERED) ────────────────────────────────────

def scenario_tampered(work_dir: Path, auditor: TensorTrustAuditor) -> IntegrityReport:
    _banner("SCENARIO 2 — Modified weights  →  Expected: 🚨 TAMPERED")

    # Start from clean model
    model_dir = work_dir / "tampered_model"
    weight_file = save_mock_model(str(model_dir), filename="model.safetensors", seed=42)

    # Register original as known-good FIRST
    original_hash = compute_file_hash(weight_file)
    registry = auditor.registry
    if "models" not in registry:
        registry["models"] = {}
    registry["models"]["demo/tampered-model-v1"] = {
        "description": "Original weights (before tampering)",
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "files": {"model.safetensors": original_hash},
    }
    save_registry(registry, auditor.registry_path)
    auditor.reload_registry()

    # Now tamper: flip bytes in the weight file
    data = weight_file.read_bytes()
    tampered = bytearray(data)
    # Flip 64 bytes near the middle of the file
    mid = len(tampered) // 2
    for i in range(mid, min(mid + 64, len(tampered))):
        tampered[i] ^= 0xFF
    weight_file.write_bytes(bytes(tampered))

    report = auditor.audit_directory(
        str(model_dir), model_key="demo/tampered-model-v1"
    )
    _print_report_summary(report)
    assert report.overall_status == "TAMPERED", (
        f"Expected TAMPERED, got {report.overall_status}"
    )
    assert report.hash_check.status == "MISMATCH"
    assert len(report.hash_check.mismatched_files) > 0
    print("  ✓ Assertions passed: TAMPERED + hash MISMATCH detected")
    return report


# ─── Scenario 3: Injected layer (WARNING) ────────────────────────────────────

def scenario_injected(work_dir: Path, auditor: TensorTrustAuditor) -> IntegrityReport:
    _banner("SCENARIO 3 — Injected malicious layer  →  Expected: ⚠️ WARNING")

    from safetensors.numpy import save_file as save_sf

    model_dir = work_dir / "injected_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Build base tensors + inject suspicious layers
    tensors = build_mock_model_tensors(seed=42)
    rng = np.random.default_rng(99)

    # Inject suspicious tensors
    tensors["transformer.h.99.backdoor_inject.weight"] = rng.standard_normal(
        (64, 64)
    ).astype(np.float32)
    tensors["__hidden_payload__"] = rng.standard_normal((32,)).astype(np.float32)
    tensors["trojan.trigger.weight"] = rng.standard_normal((16, 64)).astype(np.float32)

    save_sf(tensors, str(model_dir / "model.safetensors"))

    report = auditor.audit_directory(str(model_dir))
    _print_report_summary(report)
    assert report.overall_status == "WARNING", (
        f"Expected WARNING, got {report.overall_status}"
    )
    assert len(report.structural.injected_layers) > 0
    print("  ✓ Assertions passed: WARNING + injected layers detected")
    print(f"     Flagged layers: {report.structural.injected_layers}")
    return report


# ─── Consolidated HTML report ────────────────────────────────────────────────

def _save_summary_report(reports: dict) -> Path:
    dest = OUTPUTS_DIR / "summary_report.html"

    scenario_blocks = ""
    for title, report in reports.items():
        badge = render_status_badge(report)
        hash_html = render_hash_table(report)
        struct_html = render_structural_table(report)
        scenario_blocks += f"""
<div style="border:1px solid #334155;border-radius:12px;padding:20px;margin-bottom:28px">
  <h2 style="color:#94a3b8;font-size:16px;margin-top:0">{title}</h2>
  {badge}{hash_html}{struct_html}
</div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>TensorTrust — Demo Summary Report</title>
  <style>
    body  {{ background:#0f172a;color:#f1f5f9;font-family:'Segoe UI',system-ui,sans-serif;
             margin:0;padding:32px;max-width:960px;margin:0 auto;padding:32px; }}
    h1    {{ color:#6366f1;font-size:26px;margin-bottom:4px; }}
    p     {{ color:#64748b;font-size:13px; }}
    table {{ border-collapse:collapse;width:100%; }}
    th,td {{ padding:8px 12px;border:1px solid #334155;font-size:12px; }}
    th    {{ background:#334155; }}
    code  {{ background:#1e293b;padding:2px 6px;border-radius:4px;font-size:11px; }}
    li    {{ margin:3px 0;font-size:12px; }}
  </style>
</head>
<body>
  <h1>🛡️ TensorTrust — Demo Summary Report</h1>
  <p>Generated: {datetime.now(timezone.utc).isoformat()}</p>
  <p>Three scenarios demonstrating integrity detection capabilities.</p>
  {scenario_blocks}
</body>
</html>"""

    with open(dest, "w") as f:
        f.write(html)
    return dest


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n🛡️  TensorTrust Demo — Visual Integrity Auditor")
    print(f"   Output directory: {OUTPUTS_DIR.resolve()}")
    print(f"   SAFETENSORS available: {SAFETENSORS_AVAILABLE}")

    if not SAFETENSORS_AVAILABLE:
        print("\n❌ safetensors not installed. Run: pip install safetensors")
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="tensortrust_demo_") as tmpdir:
        work_dir = Path(tmpdir)
        registry_path = str(OUTPUTS_DIR / "demo_registry.json")

        # Initialise a fresh registry for the demo
        save_registry({}, registry_path)
        auditor = TensorTrustAuditor(registry_path=registry_path)

        # Run all three scenarios
        report_trusted = scenario_trusted(work_dir, auditor)
        report_tampered = scenario_tampered(work_dir, auditor)
        report_injected = scenario_injected(work_dir, auditor)

        # ── Save JSON reports ─────────────────────────────────────────────────
        _banner("Saving output files")

        j1 = _save_report_json(report_trusted, "report_trusted.json")
        j2 = _save_report_json(report_tampered, "report_tampered.json")
        j3 = _save_report_json(report_injected, "report_injected.json")
        print(f"  ✓ {j1}")
        print(f"  ✓ {j2}")
        print(f"  ✓ {j3}")

        # ── Save per-scenario HTML reports ────────────────────────────────────
        h1 = _save_html_report(report_trusted, "report_trusted.html")
        h2 = _save_html_report(report_tampered, "report_tampered.html")
        h3 = _save_html_report(report_injected, "report_injected.html")
        print(f"  ✓ {h1}")
        print(f"  ✓ {h2}")
        print(f"  ✓ {h3}")

        # ── Save summary HTML ─────────────────────────────────────────────────
        summary = _save_summary_report({
            "Scenario 1 — Clean Model (TRUSTED)": report_trusted,
            "Scenario 2 — Tampered Weights (TAMPERED)": report_tampered,
            "Scenario 3 — Injected Layers (WARNING)": report_injected,
        })
        print(f"  ✓ {summary}")

        # ── Save matplotlib figures ───────────────────────────────────────────
        for scenario_name, report in [
            ("trusted", report_trusted),
            ("tampered", report_tampered),
            ("injected", report_injected),
        ]:
            fig_arch = plot_architecture(report)
            p = _save_figure(fig_arch, f"arch_{scenario_name}.png")
            print(f"  ✓ {p}")

            fig_groups = plot_layer_groups(report)
            p = _save_figure(fig_groups, f"groups_{scenario_name}.png")
            print(f"  ✓ {p}")

            fig_hash = plot_hash_diff(report)
            p = _save_figure(fig_hash, f"hash_{scenario_name}.png")
            print(f"  ✓ {p}")

        # ── Consolidated results.json ─────────────────────────────────────────
        results = {
            "demo_run": datetime.now(timezone.utc).isoformat(),
            "scenarios": {
                "trusted": {
                    "status": report_trusted.overall_status,
                    "tensors": report_trusted.structural.tensor_count,
                    "params": report_trusted.structural.total_params,
                    "hash_status": report_trusted.hash_check.status,
                },
                "tampered": {
                    "status": report_tampered.overall_status,
                    "tensors": report_tampered.structural.tensor_count,
                    "params": report_tampered.structural.total_params,
                    "hash_status": report_tampered.hash_check.status,
                    "mismatched_files": report_tampered.hash_check.mismatched_files,
                },
                "injected": {
                    "status": report_injected.overall_status,
                    "tensors": report_injected.structural.tensor_count,
                    "params": report_injected.structural.total_params,
                    "injected_layers": report_injected.structural.injected_layers,
                    "warnings": report_injected.structural.warnings,
                },
            },
        }
        results_path = OUTPUTS_DIR / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  ✓ {results_path}")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "═" * 64)
    print("  DEMO COMPLETE — All scenarios passed assertions")
    print("═" * 64)
    print(f"\n  Scenario 1 — TRUSTED  : {report_trusted.status_emoji}  {report_trusted.overall_status}")
    print(f"  Scenario 2 — TAMPERED : {report_tampered.status_emoji}  {report_tampered.overall_status}")
    print(f"  Scenario 3 — INJECTED : {report_injected.status_emoji}  {report_injected.overall_status}")
    print(f"\n  Output files saved to: {OUTPUTS_DIR.resolve()}")
    print(f"  Open outputs/summary_report.html for a full visual report.")
    print()


if __name__ == "__main__":
    main()
