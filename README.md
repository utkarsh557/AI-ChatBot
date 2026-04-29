# AI Document Chatbot

A resume-ready RAG (Retrieval-Augmented Generation) project that lets users upload PDF files, index them into FAISS, and ask grounded questions through a clean chat UI.

## Tech Stack

- Python
- FastAPI
- LangChain
- Gemini API
- FAISS
- HTML, CSS, JavaScript frontend

## Features

- Upload one or more PDFs from the browser
- Extract PDF text with LangChain's `PyPDFLoader`
- Split content into chunks with `RecursiveCharacterTextSplitter`
- Generate embeddings with Gemini
- Store and search vectors with FAISS
- Ask questions against the uploaded documents
- Preserve short chat history for context-aware follow-up questions
- Show source file names and page numbers in answers
- Serve the frontend and API from one FastAPI app

## Project Structure

```text
project/
├── backend/
│   ├── main.py
│   └── rag_pipeline.py
├── data/
│   ├── uploads/
│   └── vector_store/
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## How It Works

1. Upload one or more PDF files.
2. The backend loads pages with `PyPDFLoader`.
3. Text is split into chunks using `RecursiveCharacterTextSplitter`.
4. Gemini embeddings convert chunks into vectors.
5. FAISS stores the vectors locally.
6. When the user asks a question, the app retrieves the most relevant chunks.
7. The retrieved context is sent to the LLM to generate a grounded answer.

## Local Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
```

### 4. Start the FastAPI server

```bash
uvicorn backend.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## API Endpoints

### `POST /upload`

Upload one or more PDF files and rebuild the FAISS index.

### `POST /ask`

Ask a question about the indexed PDFs.

Example request:

```json
{
  "question": "What is this document about?",
  "chat_history": [],
  "top_k": 4
}
```

### `GET /documents`

Returns the list of uploaded PDFs.

### `GET /health`

Returns service health plus document and configuration status.

## Postman Testing Ideas

- Upload a PDF with `POST /upload`
- Ask `What is this document about?`
- Ask `Summarize page 2`
- Ask `What are the key action items?`

## Resume Value

This project demonstrates:

- Retrieval-Augmented Generation (RAG)
- Vector databases and semantic search
- FastAPI backend development
- LLM integration with LangChain
- Full-stack thinking with a working UI
- Source-grounded AI answers

## Next Upgrades

- Add response streaming with Server-Sent Events or WebSockets
- Swap FAISS for Pinecone in production
- Add authentication and per-user document spaces
- Track chat sessions in a database
- Support DOCX and TXT in addition to PDF
