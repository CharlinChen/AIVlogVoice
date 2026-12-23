"""FastAPI application entry point: config, worker, routers, static hosting (docs/design/02 §1)."""
from __future__ import annotations

import logging
import logging.handlers
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api import tasks as tasks_api
from backend.api import speakers as speakers_api
from backend.api import operations as operations_api
from backend.api import segments as segments_api
from backend.api import moss as moss_api
from backend.api import timeline as timeline_api
from backend.config import Config, PROJECT_ROOT, ensure_runtime_dirs, load_config, setup_model_env
from backend.pipeline.models import ModelCache
from backend.services.task_queue import TaskQueue, repair_on_startup
from backend.services.vllm_server import get_vllm_manager
from backend.services.workspace import WorkspaceError, WorkspaceManager

logger = logging.getLogger(__name__)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def configure_logging(cfg: Config) -> None:
    level = getattr(logging, cfg.log_level, logging.INFO)
    root = logging.getLogger()
    if any(getattr(h, "_aivlog", False) for h in root.handlers):
        root.setLevel(level)
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console._aivlog = True  # type: ignore[attr-defined]
    root.addHandler(console)
    try:
        cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            cfg.logs_dir / "app.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        file_handler._aivlog = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)
    except OSError:
        pass
    # quiet noisy third-party loggers
    for noisy in ("uvicorn.access", "httpx", "urllib3", "modelscope", "funasr"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))
    logging.getLogger("funasr").setLevel(level if level <= logging.DEBUG else logging.WARNING)


def _error_response(status_code: int, code: str, message: str, detail: Any = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "detail": detail}},
    )


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()
    ensure_runtime_dirs(cfg)
    setup_model_env(cfg)
    configure_logging(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = WorkspaceManager(cfg.workspaces_dir)
        models = ModelCache(cfg)
        repaired = repair_on_startup(manager)
        if repaired:
            logger.info("repaired %d interrupted task(s) on startup", repaired)
        tq = TaskQueue(cfg, manager, models)
        app.state.aivlog = tasks_api.AppState(cfg, manager, models, tq)
        get_vllm_manager(cfg)  # reconcile any server left by a previous backend process
        tq.start()
        logger.info("AIVlogVoice started (data_dir=%s fake_models=%s)", cfg.data_dir, cfg.fake_models)
        try:
            yield
        finally:
            tq.stop()
            models.release_all()
            try:
                mgr = get_vllm_manager(cfg)
                if mgr.status().get("state") != "stopped":
                    mgr.stop(timeout=10.0)
            except Exception:  # noqa: BLE001
                logger.warning("failed to stop vLLM server on shutdown", exc_info=True)

    app = FastAPI(title="AIVlogVoice", version="0.1.0", lifespan=lifespan)

    app.include_router(tasks_api.router)
    app.include_router(speakers_api.router)
    app.include_router(segments_api.router)
    app.include_router(operations_api.router)
    app.include_router(moss_api.router)
    app.include_router(timeline_api.router)

    # ---------------- exception handlers ----------------
    @app.exception_handler(WorkspaceError)
    async def _workspace_error(_: Request, exc: WorkspaceError):
        return _error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception(_: Request, exc: StarletteHTTPException):
        detail = exc.detail
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            err = detail["error"]
            return _error_response(exc.status_code, err.get("code", "error"), err.get("message", ""), err.get("detail"))
        return _error_response(exc.status_code, "http_error", str(detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        return _error_response(422, "validation_error", "invalid request", jsonable_errors(exc))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.exception("unhandled API error: %s", exc)
        return _error_response(500, "internal_error", "internal server error")

    # ---------------- static frontend (SPA) ----------------
    if FRONTEND_DIST.is_dir():
        assets = FRONTEND_DIST / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str):
            if full_path.startswith("api/") or full_path == "api":
                return _error_response(404, "not_found", "not found")
            candidate = (FRONTEND_DIST / full_path).resolve()
            try:
                candidate.relative_to(FRONTEND_DIST.resolve())
            except ValueError:
                return _error_response(400, "invalid_path", "invalid path")
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            index = FRONTEND_DIST / "index.html"
            if index.is_file():
                return FileResponse(index, media_type="text/html")
            return _error_response(404, "not_found", "not found")

    return app


def jsonable_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    out = []
    for err in exc.errors():
        out.append({"loc": list(err.get("loc", [])), "msg": err.get("msg", ""), "type": err.get("type", "")})
    return out


app = create_app()
