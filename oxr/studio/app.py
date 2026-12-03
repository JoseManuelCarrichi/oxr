"""FastAPI app for the local input/output studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from oxr.studio.checkpoint import inspect_checkpoint
from oxr.studio.inference import configure_endpoints, probe, release_clients
from oxr.studio.jobs import MAX_UPLOAD_BYTES, JobStore


STATIC_DIR = Path(__file__).resolve().parent / "static"
VENDOR_DIR = Path(__file__).resolve().parents[1] / "server" / "demo" / "vendor"
LIB_DIR = Path(__file__).resolve().parents[1] / "server" / "demo" / "lib"


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"message": message}, status_code=status)


def create_app(*, model_dir: Path, layout_url: str, oxr_url: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_endpoints(layout_url, oxr_url)
        await release_clients()
        app.state.model_dir = Path(model_dir)
        app.state.layout_url = layout_url
        app.state.oxr_url = oxr_url
        app.state.jobs = JobStore(layout_url, oxr_url)
        try:
            yield
        finally:
            app.state.jobs.shutdown()
            await release_clients()

    app = FastAPI(title="OXR Studio", docs_url=None, redoc_url=None, lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    async def status(request: Request):
        report = await asyncio.to_thread(inspect_checkpoint, request.app.state.model_dir)
        layout_ok, oxr_ok = await asyncio.gather(
            probe(request.app.state.layout_url),
            probe(request.app.state.oxr_url),
        )
        checkpoint = report.get("checkpoint") or {}
        return {
            "model": {
                "ready": bool(report.get("ready")),
                "path": report.get("path"),
                "missing": report.get("missing") or [],
                "model_type": report.get("model_type"),
                "dtype": report.get("dtype"),
                "architecture": report.get("architecture") or [],
                "tensors": checkpoint.get("tensors"),
                "nbytes": checkpoint.get("nbytes"),
            },
            "layout": {"url": request.app.state.layout_url, "reachable": layout_ok},
            "oxr": {"url": request.app.state.oxr_url, "reachable": oxr_ok},
        }

    @app.post("/api/jobs")
    async def create_job(request: Request, file: UploadFile = File(...)):
        file_name = Path((file.filename or "documento").replace("\\", "/")).name
        data = bytearray()
        try:
            while chunk := await file.read(1024 * 1024):
                data.extend(chunk)
                if len(data) > MAX_UPLOAD_BYTES:
                    return _error("El archivo supera el límite de 100 MiB.", 413)
        finally:
            await file.close()
        try:
            job = request.app.state.jobs.submit(file_name, bytes(data))
        except ValueError as error:
            return _error(str(error), 422)
        except OSError:
            return _error("No se pudo guardar el documento en disco temporal.", 500)
        return job

    @app.post("/api/sample")
    async def create_sample(request: Request):
        try:
            return request.app.state.jobs.submit_sample()
        except OSError:
            return _error("No se pudo crear el ejemplo.", 500)

    @app.get("/api/jobs/{job_id}")
    async def job_status(request: Request, job_id: str):
        try:
            job = request.app.state.jobs.get(job_id)
        except KeyError:
            return _error("Ese documento ya no está en el visor.", 404)
        return request.app.state.jobs.public(job)

    @app.get("/api/jobs/{job_id}/result")
    async def job_result(request: Request, job_id: str):
        try:
            return request.app.state.jobs.result(job_id)
        except KeyError:
            return _error("Ese documento ya no está en el visor.", 404)
        except RuntimeError:
            return _error("El documento todavía se está procesando.", 409)

    @app.get("/api/jobs/{job_id}/pages/{page_num}")
    async def job_page(request: Request, job_id: str, page_num: int):
        try:
            path = request.app.state.jobs.page_file(job_id, page_num)
        except KeyError:
            return _error("Esa página no está disponible.", 404)
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/jobs/{job_id}/download")
    async def job_download(request: Request, job_id: str):
        try:
            filename, payload = request.app.state.jobs.zip_bytes(job_id)
        except KeyError:
            return _error("Ese documento ya no está en el visor.", 404)
        except RuntimeError:
            return _error("El documento todavía se está procesando.", 409)
        except OSError:
            return _error("No se pudo empaquetar Markdown y JSON.", 500)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="studio-static")
    app.mount("/vendor", StaticFiles(directory=VENDOR_DIR), name="studio-vendor")
    app.mount("/lib", StaticFiles(directory=LIB_DIR), name="studio-lib")
    return app
