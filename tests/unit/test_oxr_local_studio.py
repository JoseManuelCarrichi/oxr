import asyncio
import io
import json
from pathlib import Path
import struct
import sys
import threading
import time
import types
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from oxr.config.settings import settings
from oxr.studio.app import create_app
from oxr.studio.checkpoint import REQUIRED_FILES, download_model, inspect_checkpoint, read_safetensors_index
from oxr.studio.inference import infer_document, safe_stem, write_outputs
from scripts import oxr_local


def _tiny_safetensors() -> bytes:
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
    }
    payload = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(payload)) + payload + b"\0\0\0\0"


def _write_model(destination: Path) -> None:
    for relative in REQUIRED_FILES:
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "model.safetensors":
            path.write_bytes(_tiny_safetensors())
        elif relative == "config.json":
            path.write_text(json.dumps({
                "model_type": "oxr",
                "architectures": ["OXR"],
                "torch_dtype": "bfloat16",
            }), encoding="utf-8")
        else:
            path.write_text("ok", encoding="utf-8")


def _png_bytes() -> bytes:
    success, encoded = cv2.imencode(".png", np.full((32, 24, 3), 255, dtype=np.uint8))
    assert success
    return encoded.tobytes()


def test_safe_stem_strips_paths_and_odd_characters():
    assert safe_stem(r"..\\..\\secreto/informe final.pdf") == "informe-final"
    assert safe_stem("...") == "documento"


def test_inspect_checkpoint_reads_header_without_loading_weights(tmp_path):
    _write_model(tmp_path)
    report = inspect_checkpoint(tmp_path)
    assert report["ready"] is True
    assert report["model_type"] == "oxr"
    assert report["checkpoint"] == {"tensors": 1, "nbytes": 4}
    assert read_safetensors_index(tmp_path / "model.safetensors")["tensors"] == 1


def test_inspect_checkpoint_reports_missing_files(tmp_path):
    report = inspect_checkpoint(tmp_path)
    assert report["ready"] is False
    assert "model.safetensors" in report["missing"]


def test_broken_safetensors_header_is_not_ready(tmp_path):
    _write_model(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"not-a-header")
    report = inspect_checkpoint(tmp_path)
    assert report["ready"] is False
    assert "safetensors" in report["checkpoint_error"]


def test_download_model_uses_huggingface_snapshot(monkeypatch, tmp_path):
    def snapshot_download(repo_id, local_dir):
        assert repo_id == "SoMarkAI/OXR-1.0"
        _write_model(Path(local_dir))

    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    report = download_model(tmp_path / "OXR-1.0")
    assert report["ready"] is True
    assert report["architecture"] == ["OXR"]


def test_write_outputs_creates_markdown_and_json(tmp_path):
    written = write_outputs(
        tmp_path,
        "nota rara.pdf",
        {"outputs": {"markdown": "# Hola", "json": {"pages": [{"page_num": 0}]}}},
    )
    assert written["markdown"].read_text(encoding="utf-8") == "# Hola"
    assert json.loads(written["json"].read_text(encoding="utf-8"))["pages"][0]["page_num"] == 0


def test_infer_document_refuses_to_call_the_pipeline_when_services_are_down(monkeypatch, tmp_path):
    async def unavailable(layout_url, oxr_url):
        return "servicios apagados"

    async def unexpected(*args, **kwargs):
        raise AssertionError("no debe llamar al pipeline")

    monkeypatch.setattr("oxr.studio.inference.services_ready", unavailable)
    monkeypatch.setattr("oxr.studio.inference.process_document", unexpected)
    monkeypatch.setattr(settings.layout_analyze_model, "url", "http://layout.test")
    monkeypatch.setattr(settings.oxr_model, "url", "http://oxr.test/v1")
    document = tmp_path / "nota.png"
    document.write_bytes(_png_bytes())
    with pytest.raises(Exception, match="servicios apagados"):
        asyncio.run(infer_document(document, tmp_path / "out"))


def test_infer_document_writes_both_outputs(monkeypatch, tmp_path):
    async def ready(layout_url, oxr_url):
        return None

    async def process(data, name, formats, **kwargs):
        assert formats == ["markdown", "json"]
        assert name == "acta.png"
        assert data.startswith(b"\x89PNG")
        return {"outputs": {"markdown": "# Acta", "json": {"pages": []}}, "metadata": {"page_num": 1}}

    monkeypatch.setattr("oxr.studio.inference.services_ready", ready)
    monkeypatch.setattr("oxr.studio.inference.process_document", process)
    monkeypatch.setattr(settings.layout_analyze_model, "url", "http://layout.test")
    monkeypatch.setattr(settings.oxr_model, "url", "http://oxr.test/v1")
    document = tmp_path / "acta.png"
    document.write_bytes(_png_bytes())
    written = asyncio.run(infer_document(document, tmp_path / "parsed"))
    assert written["markdown"].read_text(encoding="utf-8") == "# Acta"
    assert json.loads(written["json"].read_text(encoding="utf-8")) == {"pages": []}


def test_cli_help_lists_download_infer_and_serve():
    with pytest.raises(SystemExit) as exc:
        oxr_local.main(["--help"])
    assert exc.value.code == 0


def test_cli_infer_stops_when_the_checkpoint_is_missing(tmp_path):
    with pytest.raises(SystemExit) as exc:
        oxr_local.main([
            "infer", "documento.pdf",
            "--model-dir", str(tmp_path / "vacio"),
            "--out", str(tmp_path / "out"),
        ])
    assert "model.safetensors" in str(exc.value)
    assert "download" in str(exc.value)


@pytest.fixture
def studio(monkeypatch, tmp_path):
    async def offline(url, timeout=1.0):
        return False

    monkeypatch.setattr("oxr.studio.app.probe", offline)
    monkeypatch.setattr(settings.layout_analyze_model, "url", "http://layout.test")
    monkeypatch.setattr(settings.oxr_model, "url", "http://oxr.test/v1")
    app = create_app(
        model_dir=tmp_path / "missing-model",
        layout_url="http://127.0.0.1:8081",
        oxr_url="http://127.0.0.1:8080/v1",
    )
    with TestClient(app) as client:
        yield client


def test_studio_page_offers_markdown_json_and_download(studio):
    page = studio.get("/")
    assert page.status_code == 200
    html = page.text
    assert "Markdown" in html and "JSON" in html
    assert "Descargar ambos" in html
    assert 'id="tab-markdown"' in html and 'id="tab-json"' in html
    assert studio.get("/static/studio.css").status_code == 200
    assert studio.get("/static/studio.js").status_code == 200


def test_studio_status_reports_a_missing_model(studio):
    payload = studio.get("/api/status").json()
    assert payload["model"]["ready"] is False
    assert "model.safetensors" in payload["model"]["missing"]
    assert payload["layout"]["reachable"] is False
    assert payload["oxr"]["reachable"] is False


def test_studio_shows_pages_before_inference_and_downloads_both(monkeypatch, studio):
    release = threading.Event()
    calls = []

    async def ready(layout_url, oxr_url):
        return None

    async def process(data, name, formats, **kwargs):
        calls.append(name)
        while not release.is_set():
            await asyncio.sleep(0.01)
        return {
            "file_name": name,
            "outputs": {"markdown": "# Parseo\n\nTexto.", "json": {"pages": [{"page_num": 0, "blocks": [{"type": "Text"}]}]}},
            "metadata": {"page_num": 1, "processing_time_ms": 12},
        }

    monkeypatch.setattr("oxr.studio.jobs.services_ready", ready)
    monkeypatch.setattr("oxr.studio.jobs.process_document", process)
    response = studio.post("/api/jobs", files={"file": ("acta.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    job_id = response.json()["id"]
    seen = None
    for _ in range(200):
        seen = studio.get(f"/api/jobs/{job_id}").json()
        if seen["pages"] and seen["status"] == "inferring":
            break
        time.sleep(0.01)
    else:
        pytest.fail(f"expected pages during inference, got {seen}")
    assert seen["pages"][0]["width"] == 24
    page = studio.get(seen["pages"][0]["image_url"])
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("image/png")
    release.set()
    final = None
    for _ in range(200):
        final = studio.get(f"/api/jobs/{job_id}").json()
        if final["status"] == "success":
            break
        time.sleep(0.01)
    else:
        pytest.fail(f"expected success, got {final}")
    result = studio.get(final["result_url"]).json()
    assert result["markdown"].startswith("# Parseo")
    assert result["json"]["pages"][0]["blocks"][0]["type"] == "Text"
    package = studio.get(final["download_url"])
    assert package.status_code == 200
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        names = set(archive.namelist())
        assert names == {"acta.md", "acta.json"}
        assert archive.read("acta.md").decode("utf-8").startswith("# Parseo")
        assert json.loads(archive.read("acta.json"))["pages"][0]["page_num"] == 0
    assert calls == ["acta.png"]


def test_studio_keeps_the_page_when_services_are_offline(monkeypatch, studio):
    async def offline(layout_url, oxr_url):
        return "No hay conexión con el modelo OXR."

    async def unexpected(*args, **kwargs):
        raise AssertionError("pipeline")

    monkeypatch.setattr("oxr.studio.jobs.services_ready", offline)
    monkeypatch.setattr("oxr.studio.jobs.process_document", unexpected)
    response = studio.post("/api/jobs", files={"file": ("foto.png", _png_bytes(), "image/png")})
    job_id = response.json()["id"]
    final = None
    for _ in range(200):
        final = studio.get(f"/api/jobs/{job_id}").json()
        if final["status"] in {"success", "failed"}:
            break
        time.sleep(0.01)
    assert final["status"] == "failed"
    assert final["pages"]
    assert "modelo OXR" in final["error"]
    assert studio.get(f"/api/jobs/{job_id}/download").status_code == 409


def test_studio_sample_is_labeled_and_downloadable(studio):
    created = studio.post("/api/sample")
    assert created.status_code == 200
    body = created.json()
    assert body["status"] == "success"
    assert body["sample"] is True
    assert body["pages"]
    result = studio.get(body["result_url"]).json()
    assert "Informe de ejemplo" in result["markdown"]
    assert result["sample"] is True
    package = studio.get(body["download_url"])
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        assert "informe-de-ejemplo.md" in archive.namelist()
        assert "informe-de-ejemplo.json" in archive.namelist()


def test_studio_rejects_unknown_types(studio):
    response = studio.post("/api/jobs", files={"file": ("notas.txt", b"hola", "text/plain")})
    assert response.status_code == 422
