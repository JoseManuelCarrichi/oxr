#!/usr/bin/env python3
"""Descarga OXR-1.0, abre el checkpoint y parsea documentos a Markdown y JSON.

También sirve un visor en localhost con el documento y el resultado lado a lado.

Ejemplos, desde la raíz del repositorio:

    python scripts/oxr_local.py download
    python scripts/oxr_local.py run documento.pdf --out ./parsed-output
    python scripts/oxr_local.py serve
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oxr.studio.checkpoint import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    CheckpointError,
    download_model,
    format_report,
    inspect_checkpoint,
)
from oxr.studio.inference import (  # noqa: E402
    DEFAULT_LAYOUT_URL,
    DEFAULT_OXR_URL,
    InferenceUnavailable,
    infer_document,
)


def _model_dir(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _add_endpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directorio del checkpoint OXR-1.0")
    parser.add_argument("--layout-url", default=DEFAULT_LAYOUT_URL, help="Servicio de layout (D-FINE)")
    parser.add_argument("--oxr-url", default=DEFAULT_OXR_URL, help="API OpenAI-compatible de vLLM")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oxr_local.py",
        description=(
            "Descarga OXR-1.0, abre el checkpoint local y hace inferencia sobre documentos. "
            "El visor muestra la entrada y la salida lado a lado."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Descarga OXR-1.0 a ./models/OXR-1.0")
    download.add_argument("--dir", dest="model_dir", default=str(DEFAULT_MODEL_DIR))
    download.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")

    infer = commands.add_parser("infer", help="Abre el checkpoint y parsea un documento")
    infer.add_argument("document", type=Path)
    infer.add_argument("--out", type=Path, default=Path("parsed-output"))
    infer.add_argument(
        "--download",
        action="store_true",
        help="Descarga el modelo si el directorio todavía no está completo",
    )
    infer.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    _add_endpoint_args(infer)

    run = commands.add_parser("run", help="Descarga si hace falta, carga el checkpoint y parsea")
    run.add_argument("document", type=Path)
    run.add_argument("--out", type=Path, default=Path("parsed-output"))
    run.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    _add_endpoint_args(run)

    serve = commands.add_parser("serve", help="Sirve el visor en localhost")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    _add_endpoint_args(serve)
    return parser


def ensure_model(model_dir: Path, *, download: bool, source: str) -> dict:
    report = inspect_checkpoint(model_dir)
    if report["ready"]:
        print(format_report(report))
        return report
    if not download:
        raise SystemExit(
            format_report(report)
            + "\n\nDescárgalo con: python scripts/oxr_local.py download"
        )
    print(f"Descargando OXR-1.0 en {model_dir} ...")
    try:
        report = download_model(model_dir, source=source)
    except CheckpointError as error:
        raise SystemExit(str(error)) from error
    print(format_report(report))
    return report


def command_download(args: argparse.Namespace) -> None:
    model_dir = _model_dir(args.model_dir)
    print(f"Descargando OXR-1.0 ({args.source}) en {model_dir} ...")
    try:
        report = download_model(model_dir, source=args.source)
    except CheckpointError as error:
        raise SystemExit(str(error)) from error
    print(format_report(report))


def command_infer(args: argparse.Namespace, *, download: bool) -> None:
    ensure_model(_model_dir(args.model_dir), download=download, source=args.source)
    document = Path(args.document).expanduser().resolve()
    try:
        written = asyncio.run(
            infer_document(
                document,
                Path(args.out).expanduser().resolve(),
                layout_url=args.layout_url,
                oxr_url=args.oxr_url,
            )
        )
    except InferenceUnavailable as error:
        raise SystemExit(str(error)) from error
    print(f"Markdown: {written['markdown']}")
    print(f"JSON:     {written['json']}")


def command_serve(args: argparse.Namespace) -> None:
    if not 0 < args.port <= 65535:
        raise SystemExit("--port tiene que estar entre 1 y 65535")
    import uvicorn

    from oxr.studio.app import create_app

    model_dir = _model_dir(args.model_dir)
    report = inspect_checkpoint(model_dir)
    print(format_report(report))
    app = create_app(model_dir=model_dir, layout_url=args.layout_url, oxr_url=args.oxr_url)
    url = f"http://{args.host}:{args.port}"
    print(f"Visor en {url}")
    print("Suelta un PDF o una imagen. La salida alterna entre Markdown y JSON, y un botón descarga ambos.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "download":
        command_download(args)
    elif args.command == "infer":
        command_infer(args, download=args.download)
    elif args.command == "run":
        command_infer(args, download=True)
    elif args.command == "serve":
        command_serve(args)
    else:
        parser.error(f"comando desconocido: {args.command}")


if __name__ == "__main__":
    main()
