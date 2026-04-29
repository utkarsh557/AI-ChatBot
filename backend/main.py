from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.rag_pipeline import RAGPipeline


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"

ENV_FILE = BASE_DIR / ".env"
ENV_EXAMPLE_FILE = BASE_DIR / ".env.example"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)
elif ENV_EXAMPLE_FILE.exists():
    # Fallback for local demos if the user edited .env.example instead of .env.
    load_dotenv(ENV_EXAMPLE_FILE)

app = FastAPI(
    title="AI Document Chatbot",
    description="A resume-ready RAG chatbot built with FastAPI, LangChain, Gemini, and FAISS.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_pipeline = RAGPipeline(
    uploads_dir=UPLOADS_DIR,
    vector_store_dir=VECTOR_STORE_DIR,
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    chat_history: List[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=8)


def _message_to_dict(message: ChatMessage) -> dict:
    if hasattr(message, "model_dump"):
        return message.model_dump()
    return message.dict()


def _raise_service_error(exc: Exception, fallback_message: str) -> None:
    message = str(exc)
    lowered = message.lower()

    if "api key" in lowered or "permission_denied" in lowered or "unauthenticated" in lowered:
        raise HTTPException(
            status_code=401,
            detail="Gemini rejected the API key. Check the key in .env and make sure it is active.",
        ) from exc

    if "quota" in lowered or "rate limit" in lowered or "resource_exhausted" in lowered:
        raise HTTPException(
            status_code=429,
            detail="Gemini free-tier quota or rate limit reached. Wait a bit or check your Google AI Studio usage.",
        ) from exc

    if (
        "connection error" in lowered
        or "failed to resolve" in lowered
        or "nodename nor servname provided" in lowered
        or "timed out" in lowered
        or "service unavailable" in lowered
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not connect to Gemini. Check your internet connection, VPN, proxy, "
                "or firewall, then try again."
            ),
        ) from exc

    if "invalid argument" in lowered or "bad request" in lowered:
        raise HTTPException(status_code=400, detail=message) from exc

    raise HTTPException(status_code=500, detail=fallback_message) from exc


@app.on_event("startup")
def startup_event() -> None:
    if rag_pipeline.api_key_configured:
        try:
            rag_pipeline.load_existing_index()
        except Exception:
            # The app can still start even if the stored index cannot be loaded yet.
            pass


@app.get("/health")
def health_check() -> dict:
    indexed_documents = rag_pipeline.list_documents()
    return {
        "status": "ok",
        "gemini_configured": rag_pipeline.api_key_configured,
        "documents_uploaded": len(indexed_documents),
        "index_ready": (VECTOR_STORE_DIR / "index.faiss").exists(),
    }


@app.get("/documents")
def list_documents() -> dict:
    return {"documents": rag_pipeline.list_documents()}


@app.delete("/documents/{filename}")
def delete_document(filename: str) -> dict:
    try:
        summary = rag_pipeline.delete_document(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        _raise_service_error(exc, "Failed to delete the document.")

    return {
        "message": f"{summary['deleted_file']} deleted successfully.",
        **summary,
    }


@app.post("/index")
def rebuild_existing_index() -> dict:
    try:
        summary = rag_pipeline.rebuild_index()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _raise_service_error(exc, "Failed to rebuild the document index.")

    return {
        "message": "Document index rebuilt from uploaded PDFs.",
        **summary,
    }


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

    saved_files: List[str] = []

    for file in files:
        try:
            filename = Path(file.filename or "").name
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"{filename or 'File'} is not a PDF.",
                )

            destination = UPLOADS_DIR / filename
            with destination.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_files.append(filename)
        finally:
            await file.close()

    try:
        summary = rag_pipeline.rebuild_index()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _raise_service_error(exc, "Failed to process uploaded PDFs.")

    return {
        "message": "PDF upload complete and vector index rebuilt.",
        "saved_files": saved_files,
        **summary,
    }


@app.post("/ask")
def ask_question(request: AskRequest) -> dict:
    try:
        result = rag_pipeline.answer_question(
            question=request.question,
            chat_history=[_message_to_dict(message) for message in request.chat_history],
            top_k=request.top_k,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _raise_service_error(exc, "Failed to generate an answer.")

    return result


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
