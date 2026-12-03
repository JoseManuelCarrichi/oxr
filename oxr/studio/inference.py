"""Run a document through the local layout and OXR services and write both outputs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
from urllib.parse import urlparse

import httpx

from oxr.config.settings import settings
from oxr.model.client import model_client
from oxr.model.layout_client import layout_client
from oxr.pipeline.errors import PipelineError
from oxr.pipeline.orchestrator import process_document


DEFAULT_LAYOUT_URL = "http://127.0.0.1:8081"
DEFAULT_OXR_URL = "http://127.0.0.1:8080/v1"


class InferenceUnavailable(RuntimeError):
    """The document cannot be parsed because a local model service is down."""


def safe_stem(file_name: str) -> str:
    name = Path(str(file_name).replace("\\", "/")).name
    stem = Path(name).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-")
    return (cleaned or "documento")[:80]


def configure_endpoints(layout_url: str, oxr_url: str) -> None:
    settings.layout_analyze_model.url = layout_url
    settings.oxr_model.url = oxr_url


async def release_clients() -> None:
    """Drop cached HTTP clients so a URL change is used on the next request."""
    await asyncio.gather(layout_client.aclose(), model_client.aclose())


async def probe(url: str, timeout: float = 1.0) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    origin = f"{parsed.scheme}://{parsed.netloc}"
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            await client.get(origin)
    except httpx.HTTPError:
        return False
    return True


async def services_ready(layout_url: str, oxr_url: str) -> str | None:
    """Return a Spanish explanation when layout or vLLM is not accepting connections."""
    layout_ok, oxr_ok = await asyncio.gather(probe(layout_url), probe(oxr_url))
    if layout_ok and oxr_ok:
        return None
    parts = []
    if not layout_ok:
        parts.append(f"el análisis de layout ({layout_url})")
    if not oxr_ok:
        parts.append(f"el modelo OXR ({oxr_url})")
    target = parts[0] if len(parts) == 1 else f"{parts[0]} ni con {parts[1]}"
    return (
        f"No hay conexión con {target}. "
        "OXR carga los pesos en vLLM (GPU NVIDIA) y el layout en su propio servicio. "
        "Arranca ambos y vuelve a enviar el documento."
    )


def write_outputs(out_dir: Path, file_name: str, result: dict) -> dict[str, Path]:
    outputs = result.get("outputs") if isinstance(result, dict) else None
    markdown = outputs.get("markdown") if isinstance(outputs, dict) else None
    parsed = outputs.get("json") if isinstance(outputs, dict) else None
    if not isinstance(markdown, str) or not isinstance(parsed, dict):
        raise InferenceUnavailable("El pipeline no devolvió Markdown y JSON.")
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(file_name)
    markdown_path = destination / f"{stem}.md"
    json_path = destination / f"{stem}.json"
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"markdown": markdown_path, "json": json_path}


def failure_text(error: Exception) -> str:
    if isinstance(error, PipelineError):
        if error.public_message == "Unable to decode document into valid page images.":
            return "No se pudo leer el documento. Usa un PDF o una imagen válida."
        if error.public_message:
            return error.public_message
        detail = str(error).strip()
        if detail:
            return detail[:600]
    if isinstance(error, (InferenceUnavailable, OSError, ValueError)):
        text = str(error).strip()
        if text:
            return text
    return "No se pudo procesar el documento."


async def infer_document(
    path: Path,
    out_dir: Path,
    *,
    layout_url: str = DEFAULT_LAYOUT_URL,
    oxr_url: str = DEFAULT_OXR_URL,
) -> dict[str, Path]:
    """Parse one local file and write ``.md`` and ``.json`` next to each other."""
    document = Path(path)
    if not document.is_file():
        raise InferenceUnavailable(f"No existe el documento: {document}")
    configure_endpoints(layout_url, oxr_url)
    await release_clients()
    problem = await services_ready(layout_url, oxr_url)
    if problem:
        raise InferenceUnavailable(problem)
    result = await process_document(document.read_bytes(), document.name, ["markdown", "json"])
    return write_outputs(out_dir, document.name, result)
