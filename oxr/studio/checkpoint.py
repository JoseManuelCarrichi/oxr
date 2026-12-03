"""Download OXR-1.0 and open its checkpoint without loading the weights into a GPU."""

from __future__ import annotations

import json
from pathlib import Path
import struct


REPO_ID = "SoMarkAI/OXR-1.0"
MODELSCOPE_ID = "SoMark/OXR-1.0"
DEFAULT_MODEL_DIR = Path("models") / "OXR-1.0"

# Files the vLLM plugin and the layout service both expect.
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "chat_template.jinja",
    "tokenizer.json",
    "modeling_oxr.py",
    "plugins/vllm/pyproject.toml",
    "layout_analysis/last.pth",
    "layout_analysis/metadata.json",
)

_MAX_HEADER_BYTES = 50_000_000


class CheckpointError(RuntimeError):
    """The on-disk model is missing or its checkpoint header cannot be read."""


def inspect_checkpoint(model_dir: Path) -> dict:
    """Read config and the safetensors index. Does not map the weight tensors."""
    path = Path(model_dir).expanduser().resolve()
    missing = [relative for relative in REQUIRED_FILES if not (path / relative).is_file()]
    report: dict = {
        "path": str(path),
        "ready": not missing,
        "missing": missing,
        "model_type": None,
        "architecture": [],
        "dtype": None,
        "checkpoint": None,
    }
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            report["ready"] = False
            report["config_error"] = f"config.json no se puede leer: {error}"
        else:
            architecture = config.get("architectures") or []
            report["model_type"] = config.get("model_type")
            report["architecture"] = list(architecture) if isinstance(architecture, list) else [str(architecture)]
            report["dtype"] = config.get("torch_dtype")
    weights = path / "model.safetensors"
    if weights.is_file():
        try:
            report["checkpoint"] = read_safetensors_index(weights)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            report["ready"] = False
            report["checkpoint_error"] = f"No se pudo abrir model.safetensors: {error}"
    layout_weights = path / "layout_analysis" / "last.pth"
    if layout_weights.is_file():
        report["layout_bytes"] = layout_weights.stat().st_size
    return report


def read_safetensors_index(path: Path) -> dict:
    """Parse the safetensors header and sum tensor spans. The payload stays on disk."""
    with Path(path).open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("la cabecera está incompleta")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length <= 0 or header_length > _MAX_HEADER_BYTES:
            raise ValueError(f"longitud de cabecera inválida ({header_length})")
        header = json.loads(handle.read(header_length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("la cabecera no es un objeto JSON")
    tensors = 0
    nbytes = 0
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise ValueError(f"tensor inválido: {name}")
        start, end = meta["data_offsets"]
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise ValueError(f"offsets inválidos en {name}")
        tensors += 1
        nbytes += end - start
    return {"tensors": tensors, "nbytes": nbytes}


def format_report(report: dict) -> str:
    if not report.get("ready"):
        missing = ", ".join(report.get("missing") or []) or "archivos ilegibles"
        lines = [
            f"Checkpoint incompleto en {report.get('path')}.",
            f"Falta: {missing}.",
        ]
        for key in ("config_error", "checkpoint_error"):
            if report.get(key):
                lines.append(str(report[key]))
        return "\n".join(lines)
    checkpoint = report.get("checkpoint") or {}
    gib = float(checkpoint.get("nbytes") or 0) / (1024 ** 3)
    architecture = ", ".join(report.get("architecture") or []) or "OXR"
    dtype = report.get("dtype") or "bfloat16"
    return "\n".join([
        f"Checkpoint abierto: {architecture} ({dtype})",
        f"Directorio: {report.get('path')}",
        f"Pesos: {checkpoint.get('tensors', 0)} tensores, {gib:.2f} GiB",
        "vLLM carga estos tensores al arrancar el servicio del modelo.",
        "Layout: layout_analysis/last.pth",
    ])


def download_model(model_dir: Path, source: str = "huggingface") -> dict:
    """Download OXR-1.0 into ``model_dir`` and return the checkpoint report."""
    destination = Path(model_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if source == "huggingface":
        try:
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise CheckpointError(
                "Falta huggingface_hub. Instálalo con: pip install -U huggingface_hub"
            ) from error
        snapshot_download(repo_id=REPO_ID, local_dir=str(destination))
    elif source == "modelscope":
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError:
            try:
                from modelscope import snapshot_download
            except ImportError as error:
                raise CheckpointError(
                    "Falta modelscope. Instálalo con: pip install -U modelscope"
                ) from error
        snapshot_download(MODELSCOPE_ID, local_dir=str(destination))
    else:
        raise CheckpointError(f"Origen desconocido: {source}")
    report = inspect_checkpoint(destination)
    if not report["ready"]:
        raise CheckpointError(format_report(report))
    return report
