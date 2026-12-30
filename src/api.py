"""Local single-user API. Use one worker and bind to loopback only."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import Header, FastAPI, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import Field

from src.generation.llm_client import GenerationError
from src.schemas import RAGResponse, RetrievalResult, StrictModel
from src.service import Library

MAX_BYTES = 100 * 1024 * 1024
logger = logging.getLogger(__name__)


class Query(StrictModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(mode=None):
    @asynccontextmanager
    async def lifespan(app):
        library = Library(mode or os.getenv("EVIDENCERAG_MODE", "full"))
        app.state.library = library
        try:
            yield
        finally:
            library.close()

    api = FastAPI(title="EvidenceRAG", lifespan=lifespan)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @api.get("/health")
    def health():
        return api.state.library.status()

    @api.post("/papers")
    def papers(files: list[UploadFile], x_evidence_upload: str = Header()):
        """Replace the session corpus. The on-disk CLI library stays intact."""
        if x_evidence_upload != "replace":
            raise HTTPException(400, "Set X-Evidence-Upload to replace.")
        if len(files) > 100:
            raise HTTPException(413, "Up to 100 files.")
        remaining = MAX_BYTES
        data = []
        for file in files:
            raw = file.file.read(remaining + 1)
            remaining -= len(raw)
            if remaining < 0:
                raise HTTPException(413, "Limit is 100 MiB combined.")
            data.append(raw)
        try:
            return api.state.library.replace(data)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logger.exception("Indexing failed")
            raise HTTPException(503, "Indexing failed. Check server logs and model availability.") from exc

    def execute(payload, search):
        try:
            return api.state.library.query(payload.question, search)
        except GenerationError as exc:
            raise HTTPException(502, "Generation failed. Check the model server and context limit.") from exc
        except Exception as exc:
            if not api.state.library.status()["ready"]:
                raise HTTPException(409, "Upload papers first.") from exc
            logger.exception("Query failed")
            raise HTTPException(503, "Query failed. See server logs.") from exc

    @api.post("/ask")
    def ask(payload: Query) -> RAGResponse:
        return execute(payload, False)

    @api.post("/search")
    def search(payload: Query) -> RetrievalResult:
        return execute(payload, True)

    return api


app = create_app()
