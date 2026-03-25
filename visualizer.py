"""
TensorTrust – Visualisation helpers.
Generates matplotlib figures for the Gradio dashboard.
"""

import io
import math
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from auditor import IntegrityReport, TensorInfo


# ─── Palette ──────────────────────────────────────────────────────────────────

PALETTE = {
    "safe": "#22c55e",
    "warn": "#f59e0b",
    "bad": "#ef4444",
    "neutral": "#6b7280",
    "bg": "#0f172a",
    "panel": "#1e293b",
    "text": "#f1f5f9",
    "grid": "#334155",
}


def _apply_dark_style(fig: plt.Figure, ax) -> None:
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["text"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.spines[:].set_color(PALETTE["grid"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.4, alpha=0.7)


# ─── Architecture bar chart ───────────────────────────────────────────────────

def plot_architecture(report: IntegrityReport) -> plt.Figure:
    """Horizontal bar chart: parameter count per tensor (top-30)."""
    tensors = sorted(report.tensors, key=lambda t: t.param_count, reverse=True)[:30]
    if not tensors:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No tensors loaded", ha="center", va="center",
                color=PALETTE["text"], fontsize=12)
        _apply_dark_style(fig, ax)
        return fig

    labels = [t.name[-40:] for t in tensors]  # truncate long names
    values = [t.param_count for t in tensors]
    colors = [PALETTE["bad"] if t.is_suspicious else PALETTE["safe"] for t in tensors]

    fig, ax = plt.subplots(figsize=(9, max(4, len(tensors) * 0.35)))
    bars = ax.barh(range(len(tensors)), values, color=colors, edgecolor=PALETTE["grid"],
                   linewidth=0.5)
    ax.set_yticks(range(len(tensors)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Parameter count", fontsize=9)
    ax.set_title("Parameter Distribution (top 30 tensors)", fontsize=11, fontweight="bold")

    # Legend
    safe_patch = mpatches.Patch(color=PALETTE["safe"], label="Clean")
    bad_patch = mpatches.Patch(color=PALETTE["bad"], label="Suspicious")
    ax.legend(handles=[safe_patch, bad_patch], loc="lower right",
              facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"],
              labelcolor=PALETTE["text"], fontsize=8)

    _apply_dark_style(fig, ax)
    fig.tight_layout()
    return fig


# ─── Layer group treemap / summary ───────────────────────────────────────────

def plot_layer_groups(report: IntegrityReport) -> plt.Figure:
    """Pie/donut chart: parameter share per layer group."""
    groups: Dict[str, int] = {}
    for t in report.tensors:
        parts = t.name.split(".")
        # Use first two path components as group
        group = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
        groups[group] = groups.get(group, 0) + t.param_count

    if not groups:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No tensors", ha="center", va="center",
                color=PALETTE["text"])
        _apply_dark_style(fig, ax)
        return fig

    # Sort and cap at top-10
    sorted_groups = sorted(groups.items(), key=lambda x: x[1], reverse=True)[:10]
    labels = [g[0] for g in sorted_groups]
    sizes = [g[1] for g in sorted_groups]

    cmap = plt.get_cmap("Set3")
    colors = [cmap(i / max(len(labels), 1)) for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        pctdistance=0.82,
        startangle=140,
        wedgeprops=dict(width=0.55, edgecolor=PALETTE["bg"], linewidth=1.5),
    )
    for txt in texts:
        txt.set_color(PALETTE["text"])
        txt.set_fontsize(8)
    for atxt in autotexts:
        atxt.set_color(PALETTE["bg"])
        atxt.set_fontsize(7)
        atxt.set_fontweight("bold")

    ax.set_title("Parameter Share by Layer Group", fontsize=11, fontweight="bold",
                 color=PALETTE["text"])
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    fig.tight_layout()
    return fig


# ─── Hash diff heatmap ────────────────────────────────────────────────────────

def plot_hash_diff(report: IntegrityReport) -> plt.Figure:
    """Visual diff: expected vs computed hashes as colour blocks."""
    hc = report.hash_check
    all_files = sorted(
        set(list(hc.computed_hashes.keys()) + list(hc.expected_hashes.keys()))
    )
    if not all_files:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No hash data available", ha="center", va="center",
                color=PALETTE["text"])
        _apply_dark_style(fig, ax)
        return fig

    fig, axes = plt.subplots(
        len(all_files), 1, figsize=(9, max(2, len(all_files) * 1.1)), squeeze=False
    )
    fig.patch.set_facecolor(PALETTE["bg"])

    for i, fname in enumerate(all_files):
        ax = axes[i][0]
        comp = hc.computed_hashes.get(fname, "")
        exp = hc.expected_hashes.get(fname, "")

        if not exp:
            title = f"{fname}  [no registry entry — UNVERIFIED]"
            color = PALETTE["warn"]
        elif comp == exp:
            title = f"{fname}  ✓ MATCH"
            color = PALETTE["safe"]
        else:
            title = f"{fname}  ✗ MISMATCH"
            color = PALETTE["bad"]

        # Draw a gradient representing the hex hash bytes
        data = np.array(
            [int(comp[j : j + 2] or "aa", 16) for j in range(0, min(64, len(comp)), 2)]
            or [128] * 32,
            dtype=float,
        ).reshape(1, -1)

        ax.imshow(data, aspect="auto", cmap="viridis", vmin=0, vmax=255)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlabel(f"SHA-256: {comp[:32]}…" if comp else "N/A", fontsize=7,
                      color=PALETTE["text"])
        ax.set_title(title, fontsize=8, fontweight="bold", color=color, loc="left")
        ax.spines[:].set_color(color)
        for spine in ax.spines.values():
            spine.set_linewidth(2)

    fig.suptitle("Hash Verification", fontsize=11, fontweight="bold",
                 color=PALETTE["text"], y=1.01)
    fig.tight_layout()
    return fig


# ─── Status badge HTML ────────────────────────────────────────────────────────

def render_status_badge(report: IntegrityReport) -> str:
    """Return an HTML badge for overall status."""
    status = report.overall_status
    emoji = report.status_emoji
    color = report.status_color

    detail_lines = []
    if report.hash_check.status == "MISMATCH":
        detail_lines.append(
            f"<li>Hash mismatch in: {', '.join(report.hash_check.mismatched_files)}</li>"
        )
    if report.structural.injected_layers:
        detail_lines.append(
            f"<li>Suspicious layers: {', '.join(report.structural.injected_layers[:5])}</li>"
        )
    if report.structural.warnings:
        for w in report.structural.warnings[:3]:
            detail_lines.append(f"<li>{w}</li>")
    if report.errors:
        for e in report.errors[:2]:
            detail_lines.append(f"<li>Error: {e}</li>")

    detail_html = (
        f"<ul style='margin:8px 0 0 0;padding-left:16px;font-size:13px'>"
        + "".join(detail_lines)
        + "</ul>"
        if detail_lines
        else ""
    )

    return f"""
<div style="
    background: linear-gradient(135deg, {color}22 0%, {color}11 100%);
    border: 2px solid {color};
    border-radius: 12px;
    padding: 20px 28px;
    margin-bottom: 12px;
    font-family: 'Segoe UI', system-ui, sans-serif;
">
  <div style="display:flex;align-items:center;gap:14px">
    <span style="font-size:40px;line-height:1">{emoji}</span>
    <div>
      <div style="font-size:28px;font-weight:800;color:{color};letter-spacing:1px">
        {status}
      </div>
      <div style="font-size:13px;color:#94a3b8;margin-top:2px">
        Model: <code style="color:#e2e8f0">{report.model_id}</code>
        &nbsp;·&nbsp; Scanned {report.scan_duration_seconds:.3f}s
        &nbsp;·&nbsp; {report.structural.tensor_count} tensors
        &nbsp;·&nbsp; {report.structural.total_params:,} params
      </div>
    </div>
  </div>
  {detail_html}
</div>
"""


def render_hash_table(report: IntegrityReport) -> str:
    """Return HTML table of hash verification results."""
    hc = report.hash_check
    rows = ""
    all_files = sorted(
        set(list(hc.computed_hashes.keys()) + list(hc.expected_hashes.keys()))
    )

    for fname in all_files:
        comp = hc.computed_hashes.get(fname, "N/A")
        exp = hc.expected_hashes.get(fname, "—")
        if exp == "—":
            icon, row_color = "⚠️", "#f59e0b22"
            verdict = "UNVERIFIED"
        elif comp == exp:
            icon, row_color = "✅", "#22c55e22"
            verdict = "MATCH"
        else:
            icon, row_color = "🚨", "#ef444422"
            verdict = "MISMATCH"

        rows += f"""
        <tr style="background:{row_color}">
          <td style="padding:6px 10px;font-weight:600">{icon} {fname}</td>
          <td style="padding:6px 10px;font-family:monospace;font-size:11px">{comp[:40]}…</td>
          <td style="padding:6px 10px;font-family:monospace;font-size:11px">{exp[:40] if exp != '—' else '—'}</td>
          <td style="padding:6px 10px;font-weight:700">{verdict}</td>
        </tr>"""

    if not rows:
        rows = "<tr><td colspan='4' style='padding:12px;text-align:center'>No files scanned</td></tr>"

    return f"""
<div style="margin-top:8px">
  <h3 style="color:#94a3b8;font-size:14px;margin-bottom:6px;letter-spacing:1px">
    HASH VERIFICATION — {hc.status}
  </h3>
  <table style="width:100%;border-collapse:collapse;font-size:12px;color:#e2e8f0;
                background:#1e293b;border-radius:8px;overflow:hidden">
    <thead>
      <tr style="background:#334155">
        <th style="padding:8px 10px;text-align:left">File</th>
        <th style="padding:8px 10px;text-align:left">Computed SHA-256</th>
        <th style="padding:8px 10px;text-align:left">Expected SHA-256</th>
        <th style="padding:8px 10px;text-align:left">Result</th>
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
  <p style="font-size:12px;color:#94a3b8;margin-top:6px">{hc.message}</p>
</div>
"""


def render_structural_table(report: IntegrityReport) -> str:
    """Return HTML table of suspicious tensors and structural warnings."""
    s = report.structural
    warn_html = ""
    if s.warnings:
        items = "".join(f"<li style='margin:3px 0'>{w}</li>" for w in s.warnings)
        warn_html = f"""
        <div style="background:#f59e0b22;border-left:3px solid #f59e0b;
                    padding:10px 14px;border-radius:4px;margin-top:10px">
          <strong style="color:#f59e0b">Structural Warnings</strong>
          <ul style="margin:6px 0 0 0;padding-left:16px;font-size:12px;color:#fcd34d">
            {items}
          </ul>
        </div>"""

    inj_html = ""
    if s.injected_layers:
        items = "".join(
            f"<li style='font-family:monospace;color:#fca5a5;font-size:11px'>{l}</li>"
            for l in s.injected_layers
        )
        inj_html = f"""
        <div style="background:#ef444422;border-left:3px solid #ef4444;
                    padding:10px 14px;border-radius:4px;margin-top:10px">
          <strong style="color:#ef4444">⚠️ Unexpected / Suspicious Layers Detected</strong>
          <ul style="margin:6px 0 0 0;padding-left:16px">{items}</ul>
        </div>"""

    arch_str = s.detected_arch or "Unknown"
    status_color = (
        "#22c55e" if s.status == "CLEAN" else
        "#f59e0b" if s.status == "WARNING" else
        "#ef4444"
    )

    return f"""
<div style="margin-top:12px">
  <h3 style="color:#94a3b8;font-size:14px;margin-bottom:8px;letter-spacing:1px">
    STRUCTURAL ANALYSIS
  </h3>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">
    {_stat_card("Architecture", arch_str, "#6366f1")}
    {_stat_card("Tensors", str(s.tensor_count), "#06b6d4")}
    {_stat_card("Parameters", _fmt_params(s.total_params), "#8b5cf6")}
    {_stat_card("Size", _fmt_bytes(s.total_size_bytes), "#ec4899")}
  </div>
  <div style="margin-top:8px;padding:8px 14px;background:#1e293b;border-radius:6px;
              border-left:4px solid {status_color}">
    <span style="color:{status_color};font-weight:700">{s.status}</span>
    <span style="color:#94a3b8;font-size:12px;margin-left:10px">
      Suspicious tensors: {len(s.suspicious_tensors)} &nbsp;·&nbsp;
      Injected layers: {len(s.injected_layers)}
    </span>
  </div>
  {warn_html}
  {inj_html}
</div>
"""


def _stat_card(label: str, value: str, color: str) -> str:
    return f"""
<div style="background:#1e293b;border-radius:8px;padding:10px 14px;
            border-top:3px solid {color}">
  <div style="font-size:18px;font-weight:700;color:{color}">{value}</div>
  <div style="font-size:11px;color:#94a3b8;margin-top:2px">{label}</div>
</div>"""


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n/1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n/1e6:.2f}M"
    if n >= 1_000:
        return f"{n/1e3:.1f}K"
    return str(n)


def _fmt_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n/(1<<30):.2f} GB"
    if n >= 1 << 20:
        return f"{n/(1<<20):.2f} MB"
    if n >= 1 << 10:
        return f"{n/(1<<10):.1f} KB"
    return f"{n} B"
