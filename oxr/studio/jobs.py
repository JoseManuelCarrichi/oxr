"""In-memory studio jobs: show pages as soon as they decode, then the parse."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile

import cv2
import numpy as np

from oxr.pipeline.errors import PipelineError
from oxr.pipeline.orchestrator import _decode_document_images, process_document
from oxr.studio.inference import (
    failure_text,
    release_clients,
    safe_stem,
    services_ready,
    write_outputs,
)


MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_PAGES = 200
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

SAMPLE_MARKDOWN = """# Informe de ejemplo

Este panel es el Markdown del parseo. El documento original queda a la izquierda.

$$
E = mc^2
$$

| Campo | Valor |
| --- | --- |
| Modelo | OXR-1.0 |
| Salidas | Markdown y JSON |
"""

SAMPLE_JSON = {
    "pages": [
        {
            "page_num": 0,
            "page_size": {"w": 1000, "h": 1400},
            "merge_content_from_pre_page": False,
            "blocks": [
                {
                    "idx": 0,
                    "type": "Title",
                    "bbox": [60, 40, 640, 110],
                    "content": "Informe de ejemplo",
                    "format": "plain",
                },
                {
                    "idx": 1,
                    "type": "Text",
                    "bbox": [60, 180, 900, 360],
                    "content": "Este panel es el Markdown del parseo. El documento original queda a la izquierda.",
                    "format": "plain",
                },
                {
                    "idx": 2,
                    "type": "Formula",
                    "bbox": [60, 420, 520, 560],
                    "content": "E = mc^2",
                    "format": "latex",
                },
                {
                    "idx": 3,
                    "type": "Table",
                    "bbox": [60, 640, 900, 980],
                    "content": "<table><tr><th>Campo</th><th>Valor</th></tr><tr><td>Modelo</td><td>OXR-1.0</td></tr><tr><td>Salidas</td><td>Markdown y JSON</td></tr></table>",
                    "format": "html",
                },
            ],
        }
    ]
}


def render_sample_page() -> np.ndarray:
    """Draw a single page so the example has a visible input without a model."""
    image = np.full((1400, 1000, 3), 248, dtype=np.uint8)
    image[:150, :] = (27, 135, 239)
    cv2.putText(
        image, "INFORME DE EJEMPLO", (56, 92),
        cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3, cv2.LINE_AA,
    )
    y = 230
    for width in (820, 760, 800, 540):
        cv2.rectangle(image, (64, y), (64 + width, y + 18), (70, 66, 60), thickness=-1)
        y += 44
    cv2.rectangle(image, (64, 470), (520, 620), (255, 245, 235), thickness=-1)
    cv2.rectangle(image, (64, 470), (520, 620), (27, 135, 239), thickness=2)
    cv2.putText(
        image, "E = mc^2", (96, 560),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 2, cv2.LINE_AA,
    )
    table_top = 700
    cv2.rectangle(image, (64, table_top), (900, 1040), (230, 230, 230), thickness=2)
    cv2.line(image, (64, 790), (900, 790), (230, 230, 230), 2)
    cv2.line(image, (480, table_top), (480, 1040), (230, 230, 230), 2)
    cv2.putText(image, "Campo", (96, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "Valor", (520, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "Modelo", (96, 860), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "OXR-1.0", (520, 860), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "Salidas", (96, 960), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "Markdown + JSON", (520, 960), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    return image


class JobStore:
    def __init__(self, layout_url: str, oxr_url: str):
        self.layout_url = layout_url
        self.oxr_url = oxr_url
        self.root = Path(tempfile.mkdtemp(prefix="oxr-studio-"))
        self.jobs: dict[str, dict] = {}
        self.tasks: dict[str, asyncio.Task] = {}

    def shutdown(self) -> None:
        for task in self.tasks.values():
            task.cancel()
        shutil.rmtree(self.root, ignore_errors=True)

    def public(self, job: dict) -> dict:
        return {
            "id": job["id"],
            "status": job["status"],
            "file_name": job["file_name"],
            "error": job["error"],
            "sample": job["sample"],
            "pages": [
                {
                    "page_num": page["page_num"],
                    "width": page["width"],
                    "height": page["height"],
                    "image_url": f"/api/jobs/{job['id']}/pages/{page['page_num']}",
                }
                for page in job["pages"]
            ],
            "metadata": job["metadata"],
            "result_url": f"/api/jobs/{job['id']}/result" if job["status"] == "success" else None,
            "download_url": f"/api/jobs/{job['id']}/download" if job["status"] == "success" else None,
        }

    def get(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def page_file(self, job_id: str, page_num: int) -> Path:
        job = self.get(job_id)
        for page in job["pages"]:
            if page["page_num"] == page_num:
                return Path(page["path"])
        raise KeyError(page_num)

    def submit(self, file_name: str, data: bytes) -> dict:
        suffix = Path(file_name.replace("\\", "/")).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError("Sube un PDF o una imagen PNG, JPEG, WebP, BMP o TIFF.")
        if not data:
            raise ValueError("El archivo está vacío.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("El archivo supera el límite de 100 MiB.")
        job = self._new_job(file_name, sample=False)
        task = asyncio.create_task(self._run(job["id"], file_name, data))
        self.tasks[job["id"]] = task
        task.add_done_callback(lambda _: self.tasks.pop(job["id"], None))
        return self.public(job)

    def submit_sample(self) -> dict:
        image = render_sample_page()
        job = self._new_job("informe-de-ejemplo.png", sample=True)
        directory = self.root / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "page-0000.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("No se pudo crear la página de ejemplo.")
        height, width = image.shape[:2]
        job["pages"] = [{"page_num": 0, "width": int(width), "height": int(height), "path": str(path)}]
        job["markdown"] = SAMPLE_MARKDOWN
        job["parsed_json"] = SAMPLE_JSON
        job["metadata"] = {"page_num": 1, "sample": True}
        job["status"] = "success"
        return self.public(job)

    def result(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job["status"] != "success":
            raise RuntimeError("not-ready")
        return {
            "file_name": job["file_name"],
            "markdown": job["markdown"],
            "json": job["parsed_json"],
            "metadata": job["metadata"],
            "sample": job["sample"],
        }

    def zip_bytes(self, job_id: str) -> tuple[str, bytes]:
        job = self.get(job_id)
        if job["status"] != "success":
            raise RuntimeError("not-ready")
        stem = safe_stem(job["file_name"])
        paths = write_outputs(
            self.root / job_id,
            job["file_name"],
            {"outputs": {"markdown": job["markdown"], "json": job["parsed_json"]}},
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(paths["markdown"], arcname=f"{stem}.md")
            archive.write(paths["json"], arcname=f"{stem}.json")
        return f"{stem}-oxr.zip", buffer.getvalue()

    def _new_job(self, file_name: str, *, sample: bool) -> dict:
        job_id = uuid.uuid4().hex
        job = {
            "id": job_id,
            "status": "queued",
            "file_name": Path(file_name.replace("\\", "/")).name or "documento",
            "error": None,
            "sample": sample,
            "pages": [],
            "markdown": "",
            "parsed_json": {"pages": []},
            "metadata": {},
        }
        self.jobs[job_id] = job
        return job

    async def _run(self, job_id: str, file_name: str, data: bytes) -> None:
        job = self.jobs[job_id]
        try:
            job["status"] = "decoding"
            images = await asyncio.to_thread(_decode_document_images, data, file_name)
            if len(images) > MAX_PAGES:
                raise PipelineError(
                    f"El documento tiene {len(images)} páginas; el visor acepta hasta {MAX_PAGES}.",
                    public_message=f"El documento tiene {len(images)} páginas. El visor acepta hasta {MAX_PAGES}.",
                )
            directory = self.root / job_id
            directory.mkdir(parents=True, exist_ok=True)
            pages = await asyncio.to_thread(_write_pages, images, directory)
            job["pages"] = pages
            job["status"] = "inferring"
            problem = await services_ready(self.layout_url, self.oxr_url)
            if problem:
                job["status"] = "failed"
                job["error"] = problem
                return
            await release_clients()
            result = await process_document(data, file_name, ["markdown", "json"])
            outputs = result.get("outputs") or {}
            markdown = outputs.get("markdown")
            parsed = outputs.get("json")
            if not isinstance(markdown, str) or not isinstance(parsed, dict):
                raise PipelineError(
                    "El pipeline no devolvió Markdown y JSON.",
                    public_message="El pipeline no devolvió Markdown y JSON.",
                )
            job["markdown"] = markdown
            job["parsed_json"] = parsed
            job["metadata"] = result.get("metadata") or {}
            job["status"] = "success"
        except asyncio.CancelledError:
            job["status"] = "failed"
            job["error"] = "El visor se detuvo antes de terminar este documento."
            raise
        except Exception as error:
            job["status"] = "failed"
            job["error"] = failure_text(error)


def _write_pages(images: list[np.ndarray], directory: Path) -> list[dict]:
    pages = []
    for index, image in enumerate(images):
        path = directory / f"page-{index:04d}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("No se pudo guardar la vista previa de una página.")
        height, width = image.shape[:2]
        pages.append({
            "page_num": index,
            "width": int(width),
            "height": int(height),
            "path": str(path),
        })
    return pages
