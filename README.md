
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

## Planned Features

- Document and chunk storage
- Multilingual text embeddings
- Semantic search and vector retrieval
- LLM-powered question answering
- Source citations and retrieval evaluation
- User-friendly frontend
- Docker deployment

## Tech Stack

Python, FastAPI, PyMuPDF.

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

## API Endpoints

| Method | Endpoint              | Description                                       |
| ------ | --------------------- | ------------------------------------------------- |
| GET    | `/health`           | Check API availability                            |
| POST   | `/documents/upload` | Validate a PDF, extract text, and generate chunks |

## Project Status

**Early development — PDF ingestion prototype completed.**

The current application supports PDF parsing and text chunking. Embeddings, semantic retrieval, and RAG-based answering are not yet implemented.
