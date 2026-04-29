from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an AI assistant answering questions about uploaded PDF "
                "documents. Use only the retrieved context when you answer. If the "
                "answer is not present in the context, say that clearly instead of "
                "guessing. Keep the answer concise but helpful, and mention the "
                "supporting source pages when possible."
            ),
        ),
        (
            "human",
            (
                "Conversation history:\n{chat_history}\n\n"
                "Retrieved context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer using the retrieved context."
            ),
        ),
    ]
)


class RAGPipeline:
    """Handles PDF ingestion, vector indexing, retrieval, and answer generation."""

    def __init__(
        self,
        uploads_dir: Path,
        vector_store_dir: Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        llm_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        self.uploads_dir = uploads_dir
        self.vector_store_dir = vector_store_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.llm_model = llm_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
        self.embedding_model = embedding_model or os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "models/gemini-embedding-001",
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.vector_store: Optional[FAISS] = None
        self._embeddings: Optional[GoogleGenerativeAIEmbeddings] = None
        self._llm: Optional[ChatGoogleGenerativeAI] = None

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)

    @property
    def api_key_configured(self) -> bool:
        return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))

    def load_existing_index(self) -> bool:
        index_path = self.vector_store_dir / "index.faiss"
        metadata_path = self.vector_store_dir / "index.pkl"

        if not index_path.exists() or not metadata_path.exists():
            return False

        self.vector_store = FAISS.load_local(
            str(self.vector_store_dir),
            self._get_embeddings(),
            allow_dangerous_deserialization=True,
        )
        return True

    def rebuild_index(self) -> Dict[str, Any]:
        pdf_paths = sorted(self.uploads_dir.glob("*.pdf"))
        if not pdf_paths:
            raise ValueError("No PDF files found. Upload at least one PDF first.")

        documents = self._load_documents(pdf_paths)
        chunks = self.text_splitter.split_documents(documents)
        if not chunks:
            raise ValueError("The uploaded PDFs did not contain readable text.")

        if self.vector_store_dir.exists():
            shutil.rmtree(self.vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store = None

        self.vector_store = FAISS.from_documents(chunks, self._get_embeddings())
        self.vector_store.save_local(str(self.vector_store_dir))

        return {
            "documents_indexed": len(pdf_paths),
            "pages_indexed": len(documents),
            "chunks_indexed": len(chunks),
            "files": [path.name for path in pdf_paths],
        }

    def clear_index(self) -> None:
        if self.vector_store_dir.exists():
            shutil.rmtree(self.vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store = None

    def delete_document(self, filename: str) -> Dict[str, Any]:
        safe_filename = Path(filename).name
        if not safe_filename:
            raise ValueError("Filename is required.")

        target = self.uploads_dir / safe_filename
        if not target.exists():
            raise FileNotFoundError(f"{safe_filename} was not found.")

        target.unlink()

        remaining_pdfs = sorted(self.uploads_dir.glob("*.pdf"))
        if not remaining_pdfs:
            self.clear_index()
            return {
                "deleted_file": safe_filename,
                "documents_indexed": 0,
                "pages_indexed": 0,
                "chunks_indexed": 0,
                "files": [],
                "index_cleared": True,
            }

        summary = self.rebuild_index()
        summary["deleted_file"] = safe_filename
        summary["index_cleared"] = False
        return summary

    def answer_question(
        self,
        question: str,
        chat_history: Optional[Sequence[Dict[str, str]]] = None,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        if self.vector_store is None and not self.load_existing_index():
            raise ValueError("No document index available. Upload a PDF first.")

        retrieved_docs = self.vector_store.similarity_search(cleaned_question, k=top_k)
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant context in the uploaded documents.",
                "sources": [],
            }

        prompt_value = QA_PROMPT.invoke(
            {
                "chat_history": self._format_chat_history(chat_history or []),
                "context": self._format_context(retrieved_docs),
                "question": cleaned_question,
            }
        )
        response = self._get_llm().invoke(prompt_value)

        return {
            "answer": self._coerce_content(response.content).strip(),
            "sources": self._build_sources(retrieved_docs),
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        for path in sorted(self.uploads_dir.glob("*.pdf")):
            stats = path.stat()
            documents.append(
                {
                    "filename": path.name,
                    "size_bytes": stats.st_size,
                    "updated_at": stats.st_mtime,
                }
            )
        return documents

    def _get_embeddings(self) -> GoogleGenerativeAIEmbeddings:
        self._require_api_key()
        if self._embeddings is None:
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=self.embedding_model,
            )
        return self._embeddings

    def _get_llm(self) -> ChatGoogleGenerativeAI:
        self._require_api_key()
        if self._llm is None:
            self._llm = ChatGoogleGenerativeAI(
                model=self.llm_model,
                temperature=0,
                retries=2,
            )
        return self._llm

    def _require_api_key(self) -> None:
        if not self.api_key_configured:
            raise RuntimeError(
                "GOOGLE_API_KEY is not configured. Add it to your environment or .env file."
            )

    def _load_documents(self, pdf_paths: Sequence[Path]) -> List[Document]:
        documents: List[Document] = []

        for pdf_path in pdf_paths:
            loader = PyPDFLoader(str(pdf_path), mode="page")
            pages = loader.load()
            for page in pages:
                page_number = page.metadata.get("page")
                if isinstance(page_number, int):
                    page.metadata["page"] = page_number + 1
                page.metadata["source"] = pdf_path.name
                page.metadata["filepath"] = str(pdf_path)
            documents.extend(pages)

        return documents

    def _format_chat_history(self, chat_history: Sequence[Dict[str, str]]) -> str:
        if not chat_history:
            return "No previous conversation."

        lines: List[str] = []
        for message in chat_history:
            role = message.get("role", "user").strip().title()
            content = message.get("content", "").strip()
            if content:
                lines.append(f"{role}: {content}")
        return "\n".join(lines) if lines else "No previous conversation."

    def _format_context(self, documents: Sequence[Document]) -> str:
        blocks: List[str] = []
        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page", "Unknown page")
            content = " ".join(document.page_content.split())
            blocks.append(
                f"[Chunk {index}]\nSource: {source}\nPage: {page}\nContent: {content}"
            )
        return "\n\n".join(blocks)

    def _build_sources(self, documents: Sequence[Document]) -> List[Dict[str, Any]]:
        seen: set[tuple[str, Any, str]] = set()
        sources: List[Dict[str, Any]] = []

        for document in documents:
            filename = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page")
            preview = " ".join(document.page_content.split())[:220]
            key = (str(filename), page, preview)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "filename": filename,
                    "page": page,
                    "preview": preview,
                }
            )

        return sources

    def _coerce_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content)
