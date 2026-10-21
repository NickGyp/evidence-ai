# Evidence AI

**An evidence-grounded document research assistant built with Python and FastAPI.**

Evidence AI is an AI Engineering portfolio project focused on building a document question-answering platform using retrieval-augmented generation (RAG).

The goal is to enable users to upload documents, ask questions in natural language, and receive answers supported by verifiable source references.

## Current Features

- REST API built with FastAPI
- PDF upload endpoint with basic file validation and size restrictions
- PDF text extraction using PyMuPDF
- Page-level metadata preservation
- Word-based text chunking with configurable overlap
- Interactive API documentation through Swagger UI
- Persistent document and chunk storage using SQLite
- Document retrieval by unique ID
- Automated API tests using pytest and isolated test databases

## Planned Features

- Multilingual text embeddings
- Semantic search and vector retrieval
- LLM-powered question answering
- Source citations and retrieval evaluation
- User-friendly frontend
- Docker deployment

## Tech Stack

Python, FastAPI, SQLite, PyMuPDF, pytest, HTTPX.

Additional technologies will be introduced as the project develops.

## Getting Started

Create and activate a Python virtual environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the development server from the project root:

```bash
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to explore the API.

To install development dependencies and run the automated tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

## API Endpoints

| Method | Endpoint                     | Description                                |
| ------ | ---------------------------- | ------------------------------------------ |
| GET    | `/health`                  | Check API availability                     |
| POST   | `/documents/upload`        | Upload, validate, process, and store a PDF |
| GET    | `/documents/{document_id}` | Retrieve stored document metadata by ID    |

## Project Status

**Early development — PDF ingestion, persistent SQLite storage, and document retrieval completed.**

The application currently supports PDF validation, text extraction, chunking, persistent document storage, and metadata retrieval through REST API endpoints. Multilingual embeddings, semantic search, and RAG-based question answering are planned for upcoming development stages.
