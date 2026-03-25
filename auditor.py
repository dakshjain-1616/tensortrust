"""
TensorTrust – Core Integrity Auditor
Scans model weight files for hash mismatches and structural anomalies.
"""

import hashlib
import json
import os
import re
import struct
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from safetensors import safe_open
    from safetensors.numpy import save_file as _save_np
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─── Suspicious pattern catalogue ────────────────────────────────────────────

SUSPICIOUS_NAME_PATTERNS = [
    (r"backdoor", "Backdoor keyword in layer name"),
    (r"inject", "Injection keyword in layer name"),
    (r"trojan", "Trojan keyword in layer name"),
    (r"poison", "Poison keyword in layer name"),
    (r"shadow", "Shadow/hidden layer keyword"),
    (r"hidden_payload", "Hidden payload detected"),
    (r"\\u[0-9a-fA-F]{4}", "Unicode escape in layer name"),
    (r"[^\x20-\x7E]", "Non-ASCII characters in layer name"),
    (r"^\d+$", "Purely numeric layer name (unusual)"),
    (r"\.{3,}", "Excessive dots in layer name"),
    (r"__[a-z]+__", "Dunder-style hidden layer name"),
]

# Known architecture fingerprints: {arch_key: {expected_layers, param_range}}
KNOWN_ARCHITECTURES: Dict[str, Dict[str, Any]] = {
    "gpt2-small": {
        "description": "GPT-2 Small (117M)",
        "expected_layer_groups": {"h": 12, "lm_head": 1, "transformer": 1},
        "param_range": (100_000_000, 130_000_000),
        "required_keys": ["wte.weight", "wpe.weight", "ln_f.weight"],
    },
    "gpt2-medium": {
        "description": "GPT-2 Medium (345M)",
        "expected_layer_groups": {"h": 24},
        "param_range": (300_000_000, 380_000_000),
        "required_keys": ["wte.weight", "wpe.weight"],
    },
    "bert-base": {
        "description": "BERT Base (110M)",
        "expected_layer_groups": {"encoder.layer": 12},
        "param_range": (100_000_000, 120_000_000),
        "required_keys": ["embeddings.word_embeddings.weight"],
    },
    "demo-tiny": {
        "description": "TensorTrust Demo Tiny Model",
        "expected_layer_groups": {"transformer.h": 2},
        "param_range": (0, 5_000_000),
        "required_keys": ["transformer.wte.weight", "transformer.wpe.weight"],
    },
}


# ─── Data models ─────────────────────────────────────────────────────────────

@dataclass
class TensorInfo:
    name: str
    shape: List[int]
    dtype: str
    size_bytes: int
    param_count: int
    is_suspicious: bool = False
    suspicion_reason: str = ""
    stats: Dict[str, float] = field(default_factory=dict)


@dataclass
class HashCheckResult:
    status: str  # "MATCH" | "MISMATCH" | "UNKNOWN" | "ERROR"
    computed_hashes: Dict[str, str] = field(default_factory=dict)
    expected_hashes: Dict[str, str] = field(default_factory=dict)
    mismatched_files: List[str] = field(default_factory=list)
    unknown_files: List[str] = field(default_factory=list)
    message: str = ""


@dataclass
class StructuralAnalysis:
    status: str  # "CLEAN" | "WARNING" | "SUSPICIOUS"
    tensor_count: int
    total_params: int
    total_size_bytes: int
    detected_arch: Optional[str]
    expected_tensor_count: Optional[int]
    suspicious_tensors: List[TensorInfo] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    layer_groups: Dict[str, int] = field(default_factory=dict)
    injected_layers: List[str] = field(default_factory=list)


@dataclass
class IntegrityReport:
    model_id: str
    scan_timestamp: str
    scan_duration_seconds: float
    overall_status: str  # "TRUSTED" | "TAMPERED" | "WARNING" | "ERROR"
    hash_check: HashCheckResult
    structural: StructuralAnalysis
    tensors: List[TensorInfo]
    file_paths: List[str]
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @property
    def status_emoji(self) -> str:
        return {
            "TRUSTED": "✅",
            "TAMPERED": "🚨",
            "WARNING": "⚠️",
            "ERROR": "❌",
        }.get(self.overall_status, "❓")

    @property
    def status_color(self) -> str:
        return {
            "TRUSTED": "#22c55e",
            "TAMPERED": "#ef4444",
            "WARNING": "#f59e0b",
            "ERROR": "#6b7280",
        }.get(self.overall_status, "#6b7280")


# ─── Hash utilities ───────────────────────────────────────────────────────────

def compute_file_hash(path: Path, algorithm: str = "sha256", chunk_size: int = 65536) -> str:
    """Compute SHA-256 (or other) hash of a file."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_tensor_hash(arr: np.ndarray) -> str:
    """Compute SHA-256 of raw tensor bytes."""
    h = hashlib.sha256()
    h.update(arr.tobytes())
    return h.hexdigest()


# ─── Safetensors loader ───────────────────────────────────────────────────────

def load_safetensors_tensors(path: Path) -> List[TensorInfo]:
    """Load tensor metadata and compute basic stats from a .safetensors file."""
    if not SAFETENSORS_AVAILABLE:
        raise RuntimeError("safetensors library not installed")

    tensors: List[TensorInfo] = []
    with safe_open(str(path), framework="numpy") as f:
        for key in f.keys():
            arr: np.ndarray = f.get_tensor(key)
            shape = list(arr.shape)
            param_count = int(np.prod(shape)) if shape else 1
            size_bytes = arr.nbytes

            # Compute lightweight stats
            flat = arr.flatten().astype(np.float32)
            stats: Dict[str, float] = {}
            if flat.size > 0:
                stats["mean"] = float(np.mean(flat))
                stats["std"] = float(np.std(flat))
                stats["min"] = float(np.min(flat))
                stats["max"] = float(np.max(flat))
                stats["nan_count"] = int(np.sum(np.isnan(flat)))
                stats["inf_count"] = int(np.sum(np.isinf(flat)))

            tensors.append(
                TensorInfo(
                    name=key,
                    shape=shape,
                    dtype=str(arr.dtype),
                    size_bytes=size_bytes,
                    param_count=param_count,
                    stats=stats,
                )
            )
    return tensors


def load_pytorch_tensors(path: Path) -> List[TensorInfo]:
    """Load tensor metadata from a .bin (PyTorch) file."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("torch not installed")

    tensors: List[TensorInfo] = []
    state_dict = torch.load(str(path), map_location="cpu", weights_only=True)

    for key, tensor in state_dict.items():
        arr = tensor.float().numpy()
        shape = list(arr.shape)
        param_count = int(np.prod(shape)) if shape else 1
        size_bytes = arr.nbytes
        flat = arr.flatten()
        stats: Dict[str, float] = {}
        if flat.size > 0:
            stats["mean"] = float(np.mean(flat))
            stats["std"] = float(np.std(flat))
            stats["min"] = float(np.min(flat))
            stats["max"] = float(np.max(flat))
            stats["nan_count"] = int(np.sum(np.isnan(flat)))
            stats["inf_count"] = int(np.sum(np.isinf(flat)))

        tensors.append(
            TensorInfo(
                name=key,
                shape=shape,
                dtype=str(arr.dtype),
                size_bytes=size_bytes,
                param_count=param_count,
                stats=stats,
            )
        )
    return tensors


def discover_weight_files(model_dir: Path) -> List[Path]:
    """Find all weight files (safetensors + pytorch) in a directory."""
    files: List[Path] = []
    for ext in ("*.safetensors", "*.bin", "*.pt", "*.pth"):
        files.extend(model_dir.glob(ext))
    # Filter out optimizer states
    return [f for f in files if "optimizer" not in f.name.lower()]


# ─── Structural analyser ──────────────────────────────────────────────────────

def _count_layer_groups(tensor_names: List[str]) -> Dict[str, int]:
    """Group tensors by layer prefix and count unique indices."""
    groups: Dict[str, int] = {}
    for name in tensor_names:
        # Match patterns like "transformer.h.3.attn..." → group = "transformer.h"
        m = re.match(r"^(.*?\.\d+)", name)
        if m:
            prefix_parts = name.split(".")
            if len(prefix_parts) >= 2:
                # Find the numeric index
                for i, part in enumerate(prefix_parts):
                    if part.isdigit():
                        group_key = ".".join(prefix_parts[:i])
                        idx = int(part)
                        groups[group_key] = max(groups.get(group_key, -1), idx)
                        break
    # Convert max index to count
    return {k: v + 1 for k, v in groups.items()}


def _detect_architecture(
    tensor_names: List[str], total_params: int
) -> Optional[str]:
    """Try to identify the model architecture."""
    name_set = set(tensor_names)

    # GPT-2 signatures
    if any("wte.weight" in n for n in name_set) and any(
        "wpe.weight" in n for n in name_set
    ):
        if total_params < 5_000_000:
            return "demo-tiny"
        elif total_params < 200_000_000:
            return "gpt2-small"
        else:
            return "gpt2-medium"

    # BERT signatures
    if any("word_embeddings.weight" in n for n in name_set) and any(
        "encoder.layer" in n for n in name_set
    ):
        return "bert-base"

    return None


def _check_suspicious_names(
    tensors: List[TensorInfo],
) -> Tuple[List[TensorInfo], List[str]]:
    """Flag tensors whose names match suspicious patterns."""
    flagged: List[TensorInfo] = []
    warnings: List[str] = []

    for t in tensors:
        for pattern, reason in SUSPICIOUS_NAME_PATTERNS:
            if re.search(pattern, t.name, re.IGNORECASE):
                t.is_suspicious = True
                t.suspicion_reason = reason
                flagged.append(t)
                warnings.append(f"Suspicious tensor '{t.name}': {reason}")
                break

    return flagged, warnings


def _check_statistical_anomalies(
    tensors: List[TensorInfo],
) -> Tuple[List[TensorInfo], List[str]]:
    """Flag tensors with NaN/Inf or extreme value distributions."""
    flagged: List[TensorInfo] = []
    warnings: List[str] = []

    for t in tensors:
        if t.stats.get("nan_count", 0) > 0:
            t.is_suspicious = True
            t.suspicion_reason = (
                t.suspicion_reason + "; " if t.suspicion_reason else ""
            ) + f"Contains {t.stats['nan_count']} NaN values"
            if t not in flagged:
                flagged.append(t)
            warnings.append(f"Tensor '{t.name}' contains NaN values")

        if t.stats.get("inf_count", 0) > 0:
            t.is_suspicious = True
            t.suspicion_reason = (
                t.suspicion_reason + "; " if t.suspicion_reason else ""
            ) + f"Contains {t.stats['inf_count']} Inf values"
            if t not in flagged:
                flagged.append(t)
            warnings.append(f"Tensor '{t.name}' contains Inf values")

    return flagged, warnings


def analyze_structure(
    tensors: List[TensorInfo], known_arch: Optional[str] = None
) -> StructuralAnalysis:
    """Run structural analysis on a list of tensors."""
    tensor_names = [t.name for t in tensors]
    total_params = sum(t.param_count for t in tensors)
    total_bytes = sum(t.size_bytes for t in tensors)
    layer_groups = _count_layer_groups(tensor_names)
    detected_arch = known_arch or _detect_architecture(tensor_names, total_params)

    all_suspicious: List[TensorInfo] = []
    all_warnings: List[str] = []
    injected: List[str] = []

    # Check suspicious names
    name_flagged, name_warns = _check_suspicious_names(tensors)
    all_suspicious.extend(name_flagged)
    all_warnings.extend(name_warns)
    injected.extend([t.name for t in name_flagged])

    # Check statistical anomalies
    stat_flagged, stat_warns = _check_statistical_anomalies(tensors)
    for t in stat_flagged:
        if t not in all_suspicious:
            all_suspicious.append(t)
    all_warnings.extend(stat_warns)

    # Cross-check against known architecture
    expected_tensor_count: Optional[int] = None
    if detected_arch and detected_arch in KNOWN_ARCHITECTURES:
        arch = KNOWN_ARCHITECTURES[detected_arch]
        p_min, p_max = arch["param_range"]
        if not (p_min <= total_params <= p_max) and total_params > 0:
            all_warnings.append(
                f"Parameter count {total_params:,} outside expected range "
                f"[{p_min:,}, {p_max:,}] for {arch['description']}"
            )
        for req_key in arch.get("required_keys", []):
            if not any(req_key in n for n in tensor_names):
                all_warnings.append(
                    f"Expected tensor key '{req_key}' not found in model"
                )

    # Determine status
    if injected:
        status = "SUSPICIOUS"
    elif all_warnings:
        status = "WARNING"
    else:
        status = "CLEAN"

    return StructuralAnalysis(
        status=status,
        tensor_count=len(tensors),
        total_params=total_params,
        total_size_bytes=total_bytes,
        detected_arch=detected_arch,
        expected_tensor_count=expected_tensor_count,
        suspicious_tensors=all_suspicious,
        warnings=all_warnings,
        layer_groups=layer_groups,
        injected_layers=injected,
    )


# ─── Registry helpers ─────────────────────────────────────────────────────────

def load_registry(registry_path: Optional[str] = None) -> Dict[str, Any]:
    """Load hash registry from JSON file."""
    if registry_path is None:
        registry_path = os.getenv(
            "TENSORTRUST_REGISTRY_PATH",
            str(Path(__file__).parent / "mock_registry.json"),
        )
    path = Path(registry_path)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def save_registry(registry: Dict[str, Any], registry_path: Optional[str] = None) -> None:
    """Save hash registry to JSON file."""
    if registry_path is None:
        registry_path = os.getenv(
            "TENSORTRUST_REGISTRY_PATH",
            str(Path(__file__).parent / "mock_registry.json"),
        )
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)


# ─── Main auditor ─────────────────────────────────────────────────────────────

class TensorTrustAuditor:
    """Main auditor: combines hash checking + structural analysis."""

    def __init__(self, registry_path: Optional[str] = None):
        self.registry = load_registry(registry_path)
        self.registry_path = registry_path

    def reload_registry(self) -> None:
        self.registry = load_registry(self.registry_path)

    # ── Hash verification ─────────────────────────────────────────────────────

    def _verify_hashes(
        self,
        weight_files: List[Path],
        model_key: Optional[str] = None,
    ) -> HashCheckResult:
        computed: Dict[str, str] = {}
        for wf in weight_files:
            computed[wf.name] = compute_file_hash(wf)

        expected: Dict[str, str] = {}
        if model_key and model_key in self.registry.get("models", {}):
            expected = self.registry["models"][model_key].get("files", {})

        if not expected:
            return HashCheckResult(
                status="UNKNOWN",
                computed_hashes=computed,
                expected_hashes={},
                unknown_files=list(computed.keys()),
                message="No registry entry found; hashes computed but not verified.",
            )

        mismatched: List[str] = []
        for fname, exp_hash in expected.items():
            if fname in computed and computed[fname] != exp_hash:
                mismatched.append(fname)

        status = "MISMATCH" if mismatched else "MATCH"
        return HashCheckResult(
            status=status,
            computed_hashes=computed,
            expected_hashes=expected,
            mismatched_files=mismatched,
            message=(
                f"Hash mismatch in {len(mismatched)} file(s)!"
                if mismatched
                else "All hashes verified successfully."
            ),
        )

    # ── Load tensors from directory ───────────────────────────────────────────

    def _load_tensors_from_dir(
        self, model_dir: Path
    ) -> Tuple[List[TensorInfo], List[Path], List[str]]:
        weight_files = discover_weight_files(model_dir)
        if not weight_files:
            return [], [], [f"No weight files found in {model_dir}"]

        all_tensors: List[TensorInfo] = []
        errors: List[str] = []
        loaded_files: List[Path] = []

        for wf in weight_files:
            try:
                if wf.suffix == ".safetensors":
                    tensors = load_safetensors_tensors(wf)
                elif wf.suffix in (".bin", ".pt", ".pth"):
                    tensors = load_pytorch_tensors(wf)
                else:
                    continue
                all_tensors.extend(tensors)
                loaded_files.append(wf)
            except Exception as exc:
                errors.append(f"Failed to load {wf.name}: {exc}")

        return all_tensors, loaded_files, errors

    # ── Public audit API ──────────────────────────────────────────────────────

    def audit_directory(
        self,
        model_dir: str,
        model_key: Optional[str] = None,
        known_arch: Optional[str] = None,
    ) -> IntegrityReport:
        """Audit all weight files in a directory."""
        start = time.perf_counter()
        model_dir_path = Path(model_dir)
        errors: List[str] = []

        if not model_dir_path.exists():
            return self._error_report(model_dir, f"Path not found: {model_dir}")

        tensors, weight_files, load_errors = self._load_tensors_from_dir(model_dir_path)
        errors.extend(load_errors)

        if not tensors and load_errors:
            return self._error_report(model_dir, "; ".join(load_errors))

        hash_result = self._verify_hashes(weight_files, model_key)
        structural = analyze_structure(tensors, known_arch)

        overall = self._determine_overall_status(hash_result, structural, errors)
        elapsed = time.perf_counter() - start

        return IntegrityReport(
            model_id=model_key or model_dir,
            scan_timestamp=datetime.now(timezone.utc).isoformat(),
            scan_duration_seconds=round(elapsed, 4),
            overall_status=overall,
            hash_check=hash_result,
            structural=structural,
            tensors=tensors,
            file_paths=[str(f) for f in weight_files],
            errors=errors,
        )

    def audit_hf_model(
        self,
        model_id: str,
        cache_dir: Optional[str] = None,
        token: Optional[str] = None,
    ) -> IntegrityReport:
        """Download (or locate cached) HuggingFace model and audit it."""
        cache_dir = cache_dir or os.getenv(
            "TENSORTRUST_CACHE_DIR",
            os.path.expanduser("~/.cache/huggingface/hub"),
        )

        try:
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(
                repo_id=model_id,
                cache_dir=cache_dir,
                token=token,
                ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
            )
            return self.audit_directory(local_dir, model_key=model_id)
        except Exception as exc:
            return self._error_report(model_id, f"HuggingFace download failed: {exc}")

    def register_clean_model(
        self,
        model_dir: str,
        model_key: str,
        description: str = "",
    ) -> None:
        """Register a directory's weight hashes as 'known-good' in the registry."""
        weight_files = discover_weight_files(Path(model_dir))
        file_hashes = {wf.name: compute_file_hash(wf) for wf in weight_files}

        if "models" not in self.registry:
            self.registry["models"] = {}

        self.registry["models"][model_key] = {
            "description": description,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "files": file_hashes,
        }
        save_registry(self.registry, self.registry_path)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _determine_overall_status(
        hash_result: HashCheckResult,
        structural: StructuralAnalysis,
        errors: List[str],
    ) -> str:
        if errors and not hash_result.computed_hashes:
            return "ERROR"
        if hash_result.status == "MISMATCH":
            return "TAMPERED"
        if structural.status == "SUSPICIOUS" or structural.injected_layers:
            return "WARNING"
        if structural.status == "WARNING" or hash_result.status == "UNKNOWN":
            return "WARNING"
        return "TRUSTED"

    @staticmethod
    def _error_report(model_id: str, message: str) -> IntegrityReport:
        return IntegrityReport(
            model_id=model_id,
            scan_timestamp=datetime.now(timezone.utc).isoformat(),
            scan_duration_seconds=0.0,
            overall_status="ERROR",
            hash_check=HashCheckResult(status="ERROR", message=message),
            structural=StructuralAnalysis(
                status="WARNING",
                tensor_count=0,
                total_params=0,
                total_size_bytes=0,
                detected_arch=None,
                expected_tensor_count=None,
            ),
            tensors=[],
            file_paths=[],
            errors=[message],
        )


# ─── Mock model factory (for tests & demo) ───────────────────────────────────

def build_mock_model_tensors(
    n_layers: int = 2,
    hidden_dim: int = 64,
    vocab_size: int = 100,
    seq_len: int = 128,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Build a tiny GPT-2-like tensor dict for demos and tests."""
    rng = np.random.default_rng(seed)

    tensors: Dict[str, np.ndarray] = {
        "transformer.wte.weight": rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32),
        "transformer.wpe.weight": rng.standard_normal((seq_len, hidden_dim)).astype(np.float32),
    }

    for i in range(n_layers):
        base = f"transformer.h.{i}"
        tensors[f"{base}.ln_1.weight"] = np.ones(hidden_dim, dtype=np.float32)
        tensors[f"{base}.ln_1.bias"] = np.zeros(hidden_dim, dtype=np.float32)
        tensors[f"{base}.attn.c_attn.weight"] = rng.standard_normal(
            (hidden_dim, hidden_dim * 3)
        ).astype(np.float32)
        tensors[f"{base}.attn.c_attn.bias"] = np.zeros(hidden_dim * 3, dtype=np.float32)
        tensors[f"{base}.attn.c_proj.weight"] = rng.standard_normal(
            (hidden_dim, hidden_dim)
        ).astype(np.float32)
        tensors[f"{base}.attn.c_proj.bias"] = np.zeros(hidden_dim, dtype=np.float32)
        tensors[f"{base}.ln_2.weight"] = np.ones(hidden_dim, dtype=np.float32)
        tensors[f"{base}.ln_2.bias"] = np.zeros(hidden_dim, dtype=np.float32)
        tensors[f"{base}.mlp.c_fc.weight"] = rng.standard_normal(
            (hidden_dim, hidden_dim * 4)
        ).astype(np.float32)
        tensors[f"{base}.mlp.c_fc.bias"] = np.zeros(hidden_dim * 4, dtype=np.float32)
        tensors[f"{base}.mlp.c_proj.weight"] = rng.standard_normal(
            (hidden_dim * 4, hidden_dim)
        ).astype(np.float32)
        tensors[f"{base}.mlp.c_proj.bias"] = np.zeros(hidden_dim, dtype=np.float32)

    tensors["transformer.ln_f.weight"] = np.ones(hidden_dim, dtype=np.float32)
    tensors["transformer.ln_f.bias"] = np.zeros(hidden_dim, dtype=np.float32)
    tensors["lm_head.weight"] = rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32)

    return tensors


def save_mock_model(
    output_dir: str,
    tensors: Optional[Dict[str, np.ndarray]] = None,
    filename: str = "model.safetensors",
    **kwargs,
) -> Path:
    """Save a mock model to disk as safetensors."""
    if not SAFETENSORS_AVAILABLE:
        raise RuntimeError("safetensors not installed")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if tensors is None:
        tensors = build_mock_model_tensors(**kwargs)

    dest = out / filename
    _save_np(tensors, str(dest))
    return dest
