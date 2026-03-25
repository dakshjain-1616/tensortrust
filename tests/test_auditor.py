"""
TensorTrust — pytest test suite

Covers:
  1. Valid model → TRUSTED + architecture detected
  2. Tampered safetensor → TAMPERED + hash MISMATCH
  3. Injected layers → WARNING + injected layer names returned
  Plus unit tests for individual helpers.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ─── Ensure project root on path ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from auditor import (
    SAFETENSORS_AVAILABLE,
    TensorTrustAuditor,
    TensorInfo,
    analyze_structure,
    build_mock_model_tensors,
    compute_file_hash,
    compute_tensor_hash,
    load_registry,
    save_mock_model,
    save_registry,
)

# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tmp_root(tmp_path_factory):
    return tmp_path_factory.mktemp("tensortrust_tests")


@pytest.fixture(scope="session")
def registry_path(tmp_root):
    path = tmp_root / "test_registry.json"
    save_registry({}, str(path))
    return str(path)


@pytest.fixture(scope="session")
def auditor(registry_path):
    return TensorTrustAuditor(registry_path=registry_path)


@pytest.fixture(scope="session")
def clean_model_dir(tmp_root, auditor):
    """Create a clean mock model, register it, return its directory."""
    model_dir = tmp_root / "clean_model"
    save_mock_model(str(model_dir), filename="model.safetensors", seed=42)
    auditor.register_clean_model(
        str(model_dir),
        model_key="test/clean-v1",
        description="pytest clean model",
    )
    auditor.reload_registry()
    return model_dir


@pytest.fixture(scope="session")
def tampered_model_dir(tmp_root, auditor, clean_model_dir):
    """Copy clean model, register its hashes, then tamper the file."""
    import shutil

    tampered_dir = tmp_root / "tampered_model"
    tampered_dir.mkdir(parents=True, exist_ok=True)
    src = clean_model_dir / "model.safetensors"
    dst = tampered_dir / "model.safetensors"
    shutil.copy2(src, dst)

    # Record original hash in registry before tampering
    original_hash = compute_file_hash(dst)
    registry = auditor.registry
    if "models" not in registry:
        registry["models"] = {}
    registry["models"]["test/tampered-v1"] = {
        "description": "tampered test model",
        "files": {"model.safetensors": original_hash},
    }
    save_registry(registry, auditor.registry_path)
    auditor.reload_registry()

    # Tamper: flip bytes in the middle of the file
    data = bytearray(dst.read_bytes())
    mid = len(data) // 2
    for i in range(mid, min(mid + 128, len(data))):
        data[i] ^= 0xFF
    dst.write_bytes(bytes(data))

    return tampered_dir


@pytest.fixture(scope="session")
def injected_model_dir(tmp_root):
    """Create a mock model with deliberately suspicious layer names."""
    if not SAFETENSORS_AVAILABLE:
        pytest.skip("safetensors not available")

    from safetensors.numpy import save_file as save_sf

    model_dir = tmp_root / "injected_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    tensors = build_mock_model_tensors(seed=42)
    tensors["backdoor_layer.weight"] = rng.standard_normal((64, 64)).astype(np.float32)
    tensors["__hidden_payload__"] = rng.standard_normal((32,)).astype(np.float32)
    tensors["trojan.trigger.embedding"] = rng.standard_normal((16, 64)).astype(np.float32)
    tensors["inject_hook.weight"] = rng.standard_normal((8, 8)).astype(np.float32)

    save_sf(tensors, str(model_dir / "model.safetensors"))
    return model_dir


# ─── 1. Clean model tests (TRUSTED) ──────────────────────────────────────────

class TestTrustedModel:
    def test_overall_status_trusted(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert report.overall_status == "TRUSTED"

    def test_hash_check_match(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert report.hash_check.status == "MATCH"
        assert len(report.hash_check.mismatched_files) == 0

    def test_structural_clean(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert report.structural.status == "CLEAN"

    def test_no_suspicious_tensors(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert len(report.structural.suspicious_tensors) == 0
        assert len(report.structural.injected_layers) == 0

    def test_tensors_loaded(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert report.structural.tensor_count > 0
        assert report.structural.total_params > 0
        assert report.structural.total_size_bytes > 0

    def test_architecture_detected(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        # demo-tiny model should be detected
        assert report.structural.detected_arch is not None

    def test_no_errors(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert report.errors == []

    def test_status_emoji(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        assert "✅" in report.status_emoji

    def test_json_serialisable(self, auditor, clean_model_dir):
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        d = report.to_dict()
        serialised = json.dumps(d)
        assert len(serialised) > 100
        parsed = json.loads(serialised)
        assert parsed["overall_status"] == "TRUSTED"


# ─── 2. Tampered model tests (TAMPERED) ──────────────────────────────────────

class TestTamperedModel:
    def test_overall_status_tampered(self, auditor, tampered_model_dir):
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        assert report.overall_status == "TAMPERED"

    def test_hash_mismatch_detected(self, auditor, tampered_model_dir):
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        assert report.hash_check.status == "MISMATCH"

    def test_mismatched_files_non_empty(self, auditor, tampered_model_dir):
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        assert len(report.hash_check.mismatched_files) > 0
        assert "model.safetensors" in report.hash_check.mismatched_files

    def test_computed_hash_differs(self, auditor, tampered_model_dir):
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        fname = "model.safetensors"
        computed = report.hash_check.computed_hashes.get(fname, "")
        expected = report.hash_check.expected_hashes.get(fname, "")
        assert computed != expected
        assert len(computed) == 64  # SHA-256 hex = 64 chars

    def test_status_emoji_alarm(self, auditor, tampered_model_dir):
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        assert "🚨" in report.status_emoji


# ─── 3. Injected layer tests (WARNING) ───────────────────────────────────────

class TestInjectedModel:
    def test_overall_status_warning(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        assert report.overall_status == "WARNING"

    def test_injected_layers_detected(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        assert len(report.structural.injected_layers) > 0

    def test_backdoor_name_flagged(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        flagged_names = report.structural.injected_layers
        assert any("backdoor" in n.lower() for n in flagged_names)

    def test_hidden_payload_flagged(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        flagged_names = report.structural.injected_layers
        assert any("hidden_payload" in n.lower() or "__" in n for n in flagged_names)

    def test_trojan_flagged(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        flagged_names = report.structural.injected_layers
        assert any("trojan" in n.lower() for n in flagged_names)

    def test_suspicious_tensor_count(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        assert len(report.structural.suspicious_tensors) >= 3

    def test_warnings_non_empty(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        assert len(report.structural.warnings) > 0

    def test_status_emoji_warning(self, auditor, injected_model_dir):
        report = auditor.audit_directory(str(injected_model_dir))
        assert "⚠️" in report.status_emoji


# ─── 4. Unit tests for helper functions ──────────────────────────────────────

class TestHelpers:
    def test_compute_file_hash_deterministic(self, tmp_root):
        f = tmp_root / "test_hash.bin"
        f.write_bytes(b"hello world")
        h1 = compute_file_hash(f)
        h2 = compute_file_hash(f)
        assert h1 == h2
        assert len(h1) == 64

    def test_compute_file_hash_sha256_known(self, tmp_root):
        f = tmp_root / "known.bin"
        f.write_bytes(b"")
        h = compute_file_hash(f)
        # SHA-256 of empty string
        assert h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    def test_compute_tensor_hash(self):
        arr = np.zeros((4, 4), dtype=np.float32)
        h = compute_tensor_hash(arr)
        assert len(h) == 64
        # Changing the array changes the hash
        arr[0, 0] = 1.0
        h2 = compute_tensor_hash(arr)
        assert h != h2

    def test_build_mock_model_tensors_deterministic(self):
        t1 = build_mock_model_tensors(seed=0)
        t2 = build_mock_model_tensors(seed=0)
        for key in t1:
            assert np.allclose(t1[key], t2[key])

    def test_build_mock_model_tensors_different_seeds(self):
        t1 = build_mock_model_tensors(seed=0)
        t2 = build_mock_model_tensors(seed=1)
        assert not np.allclose(
            t1["transformer.wte.weight"], t2["transformer.wte.weight"]
        )

    def test_build_mock_model_required_keys(self):
        tensors = build_mock_model_tensors()
        assert "transformer.wte.weight" in tensors
        assert "transformer.wpe.weight" in tensors
        assert "lm_head.weight" in tensors

    def test_analyze_structure_clean(self):
        tensors = [
            TensorInfo(name="transformer.h.0.attn.weight",
                       shape=[64, 64], dtype="float32",
                       size_bytes=64*64*4, param_count=64*64),
            TensorInfo(name="transformer.wte.weight",
                       shape=[100, 64], dtype="float32",
                       size_bytes=100*64*4, param_count=100*64),
        ]
        result = analyze_structure(tensors)
        assert result.status == "CLEAN"
        assert result.tensor_count == 2
        assert result.total_params == 64*64 + 100*64

    def test_analyze_structure_suspicious_name(self):
        tensors = [
            TensorInfo(name="transformer.h.0.weight",
                       shape=[64, 64], dtype="float32",
                       size_bytes=64*64*4, param_count=64*64),
            TensorInfo(name="backdoor_weight",
                       shape=[32, 32], dtype="float32",
                       size_bytes=32*32*4, param_count=32*32),
        ]
        result = analyze_structure(tensors)
        assert result.status in ("WARNING", "SUSPICIOUS")
        assert len(result.injected_layers) > 0
        assert "backdoor_weight" in result.injected_layers

    def test_registry_round_trip(self, tmp_root):
        reg_path = str(tmp_root / "rtrip_registry.json")
        data = {"models": {"foo": {"files": {"a.safetensors": "abc123"}}}}
        save_registry(data, reg_path)
        loaded = load_registry(reg_path)
        assert loaded["models"]["foo"]["files"]["a.safetensors"] == "abc123"

    def test_error_report_on_missing_path(self, auditor):
        report = auditor.audit_directory("/nonexistent/path/to/model")
        assert report.overall_status == "ERROR"
        assert len(report.errors) > 0


# ─── 5. Visualizer smoke tests ────────────────────────────────────────────────

class TestVisualizer:
    def test_plot_architecture_returns_figure(self, auditor, clean_model_dir):
        from visualizer import plot_architecture
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        fig = plot_architecture(report)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_render_status_badge_contains_status(self, auditor, clean_model_dir):
        from visualizer import render_status_badge
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        html = render_status_badge(report)
        assert "TRUSTED" in html
        assert "#22c55e" in html  # green

    def test_render_hash_table_match(self, auditor, clean_model_dir):
        from visualizer import render_hash_table
        report = auditor.audit_directory(
            str(clean_model_dir), model_key="test/clean-v1"
        )
        html = render_hash_table(report)
        assert "MATCH" in html

    def test_render_hash_table_mismatch(self, auditor, tampered_model_dir):
        from visualizer import render_hash_table
        report = auditor.audit_directory(
            str(tampered_model_dir), model_key="test/tampered-v1"
        )
        html = render_hash_table(report)
        assert "MISMATCH" in html
