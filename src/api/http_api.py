from contextlib import asynccontextmanager
from uuid import uuid4
import logging
import asyncio
from pathlib import Path
from fastapi import FastAPI, Request, Depends, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from src.rag_app.settings import Settings
from src.rag_app.embedder import create_retrieval_embedder
from src.rag_app.index_store import VectorIndex
from src.rag_app.retriever import Retriever, load_reranker
from src.rag_app.service import RagService
from src.rag_app.llm import OpenAICompatClient, LLMTimeout, LLMUnavailable
from src.rag_app.ingest import build_index
from .schemas import QueryRequest, QueryResponse, UploadResponse

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app):
    s = Settings()
    app.state.settings = s
    app.state.index = None
    app.state.service = None
    app.state.llm = None
    app.state.embedder = None
    app.state.reranker = await run_in_threadpool(load_reranker, s) if s.reranker_enabled else None
    app.state.upload_lock = asyncio.Lock()
    if s.index_dir.exists() and (s.index_dir / "manifest.json").exists():
        e = create_retrieval_embedder(s)
        app.state.embedder = e
        app.state.index = VectorIndex.load(s.index_dir, expected_embedder_name=e.name)
        if app.state.index.n_chunks:
            llm = (
                OpenAICompatClient(
                    s.llm_base_url,
                    s.llm_model,
                    api_key=s.llm_api_key,
                    timeout=s.llm_timeout_s,
                    temperature=s.llm_temperature,
                    max_tokens=s.llm_max_output_tokens,
                )
                if s.llm_base_url and s.llm_model
                else None
            )
            app.state.llm = llm
            app.state.service = RagService(Retriever(app.state.index, e, s, app.state.reranker), llm, s)
    yield
    if app.state.llm:
        await app.state.llm.close()
    if getattr(app.state.embedder, "close", None):
        app.state.embedder.close()


app = FastAPI(title="Baseline RAG API", lifespan=lifespan)


class ApiError(Exception):
    def __init__(self, status_code, code, message):
        self.status_code, self.code, self.message = status_code, code, message


@app.exception_handler(ApiError)
async def api_error(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message, "request_id": getattr(request.state, "request_id", "")}})


def get_service(request: Request):
    return getattr(request.app.state, "service", None)


@app.middleware("http")
async def request_id(request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "invalid_request",
                "message": "Invalid request body",
                "request_id": getattr(request.state, "request_id", ""),
            }
        },
    )


@app.exception_handler(LLMTimeout)
async def timeout_error(request, exc):
    return JSONResponse(
        status_code=504,
        content={
            "error": {
                "code": "llm_timeout",
                "message": "LLM request timed out",
                "request_id": request.state.request_id,
            }
        },
    )


@app.exception_handler(LLMUnavailable)
async def unavailable_error(request, exc):
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "code": "llm_unavailable",
                "message": "LLM is unavailable",
                "request_id": request.state.request_id,
            }
        },
    )


@app.exception_handler(Exception)
async def internal_error(request, exc):
    logging.exception(
        "Unhandled error request_id=%s", getattr(request.state, "request_id", "")
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "Internal server error",
                "request_id": getattr(request.state, "request_id", ""),
            }
        },
    )


@app.post("/v1/rag/query", response_model=QueryResponse)
async def rag_query(req: QueryRequest, request: Request, service=Depends(get_service)):
    if service is None:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "index_not_ready",
                    "message": "Index is not ready",
                    "request_id": request.state.request_id,
                }
            },
        )
    return await service.answer(req, request.state.request_id)


@app.post("/v1/documents/upload", response_model=UploadResponse, status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...)):
    settings = request.app.state.settings
    filename = Path(file.filename or "").name
    if (
        not filename
        or filename.startswith(".")
        or Path(filename).suffix.lower() != ".md"
    ):
        raise ApiError(400, "unsupported_file", "Only Markdown files with a .md extension are supported")
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise ApiError(413, "file_too_large", "Uploaded file is too large")
    if not content.strip():
        raise ApiError(400, "empty_file", "Uploaded file is empty")
    settings.resource_docs_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.resource_docs_dir / filename
    async with request.app.state.upload_lock:
        previous_content = destination.read_bytes() if destination.exists() else None
        temporary = destination.with_name(f".{destination.name}.uploading")
        temporary.write_bytes(content)
        temporary.replace(destination)
        try:
            embedder = request.app.state.embedder
            if embedder is None:
                embedder = create_retrieval_embedder(settings)
                request.app.state.embedder = embedder
            index, files, chunks, document_ids_by_file = await run_in_threadpool(
                build_index, settings.resource_docs_dir, settings, embedder
            )
        except Exception:
            if previous_content is None:
                destination.unlink(missing_ok=True)
            else:
                destination.write_bytes(previous_content)
            raise
        request.app.state.index = index
        if (
            request.app.state.llm is None
            and settings.llm_base_url
            and settings.llm_model
        ):
            request.app.state.llm = OpenAICompatClient(
                settings.llm_base_url,
                settings.llm_model,
                api_key=settings.llm_api_key,
                timeout=settings.llm_timeout_s,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_output_tokens,
            )
        request.app.state.service = RagService(
            Retriever(index, embedder, settings, request.app.state.reranker), request.app.state.llm, settings
        )
    document_ids = document_ids_by_file.get(filename, set())
    uploaded_chunks = [chunk for chunk in chunks if chunk.document_id in document_ids]
    return UploadResponse(
        filename=filename,
        document_id=next(
            iter(document_ids), filename.removesuffix(Path(filename).suffix)
        ),
        n_chunks=len(uploaded_chunks),
        n_documents=len({chunk.document_id for chunk in chunks}),
    )


@app.get("/healthz")
async def healthz(request: Request):
    idx = getattr(request.app.state, "index", None)
    return {
        "status": "ok",
        "index_loaded": idx is not None and idx.n_chunks > 0,
        "n_chunks": idx.n_chunks if idx else 0,
        "llm_configured": getattr(request.app.state, "llm", None) is not None,
        "retrieval_mode": request.app.state.settings.retrieval_mode,
        "reranker_enabled": request.app.state.settings.reranker_enabled,
        "reranker_loaded": getattr(request.app.state, "reranker", None) is not None,
        "reranker_model": getattr(getattr(request.app.state, "reranker", None), "name", None),
    }


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True),
    name="frontend",
)
