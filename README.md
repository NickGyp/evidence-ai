# Evidence AI

**An evidence-grounded, multilingual document research assistant built with Python, FastAPI, and Sentence Transformers.**

Evidence AI is an AI Engineering portfolio project focused on developing a reliable document retrieval and question-answering system.

The project combines document processing, multilingual semantic search, persistent vector storage, and fault-aware background processing, with the goal of supporting retrieval-augmented generation (RAG).

Users can upload PDF documents and search their contents using natural-language queries, including cross-lingual queries. The system retrieves relevant text passages alongside their source document and page metadata.

**Current status:** PDF ingestion, automated embedding generation, multilingual semantic search, and foundational embedding recovery mechanisms are implemented. LLM-generated answers with citations are under development.

## Key Features

### Document Processing

- PDF upload and validation through a FastAPI REST API
- File type validation and 10 MB upload limit
- Text extraction using PyMuPDF
- Page-level metadata preservation
- Sentence-aware text chunking with configurable overlap
- Persistent storage of documents and chunks in SQLite

### Multilingual Semantic Search

- Multilingual sentence embeddings using Sentence Transformers
- Cross-lingual semantic similarity between Greek and English
- Persistent embedding storage using SQLite
- Cosine-similarity-based document retrieval
- Configurable top-k retrieval
- Search results containing relevant text, similarity scores, document IDs, filenames, and page numbers

**Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dimensional vectors).

### Automated Embedding Processing

- Automatic embedding generation after PDF ingestion
- Background processing using FastAPI BackgroundTasks
- Document processing statuses: `pending`, `processing`, `ready`, and `failed`
- Processing start timestamps and detection of potentially stale tasks

### Reliability and Data Integrity

- Atomic document claims to prevent duplicate task ownership
- Unique claim tokens for individual embedding attempts
- Token-validated task completion
- Transactional embedding persistence and status updates
- Automatic transaction rollback on database errors
- Validation of chunk ownership and embedding completeness
- Rejection of duplicate and missing chunk embeddings
- Controlled recovery of stale embedding tasks through token rotation
- Protection against outdated workers overwriting results after losing ownership

Recovery functionality is currently invoked explicitly. Automated scheduling, retry policies, and production-grade concurrency handling remain future improvements.

### Automated Testing

- Automated testing using pytest
- Isolated temporary SQLite databases
- API endpoint and input validation tests
- Database migration and persistence tests
- Embedding generation and semantic search tests
- Transaction rollback, claim ownership, and recovery tests

**Latest verified test suite: 67 passing tests.**

## Architecture

The current retrieval pipeline follows this workflow:

```text
PDF Upload
    |
    v
PDF Validation & Text Extraction
    |
    v
Sentence-Aware Chunking
    |
    v
SQLite Document & Chunk Storage
    |
    v
Background Embedding Generation
    |
    v
Multilingual Sentence Transformer
    |
    v
Token-Validated Embedding Persistence
    |
    v
SQLite Vector Storage
    |
    v
Semantic Search (Cosine Similarity)
    |
    v
Ranked Results + Source Metadata
```

The embedding processing layer includes atomic claims, status tracking, and transactional completion to support reliable processing and controlled recovery.

The planned RAG layer will extend retrieval with grounded natural-language answer generation and source citations.

## Tech Stack

| Component             | Technology                     |
| --------------------- | ------------------------------ |
| Backend API           | Python, FastAPI                |
| PDF Processing        | PyMuPDF                        |
| Text Processing       | Custom sentence-aware chunking |
| Embedding Model       | Sentence Transformers          |
| Machine Learning      | PyTorch                        |
| Database              | SQLite                         |
| Vector Retrieval      | NumPy, cosine similarity       |
| Background Processing | FastAPI BackgroundTasks        |
| Testing               | pytest, HTTPX                  |
| Version Control       | Git, GitHub                    |

The current architecture uses SQLite-based vector storage and retrieval to keep the project lightweight and easy to run locally.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/NickGyp/evidence-ai.git
cd evidence-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the API

Run from the project root:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive Swagger documentation:

`http://127.0.0.1:8000/docs`

The multilingual embedding model may be downloaded automatically on first use.

### 5. Run the tests

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the full test suite:

```bash
python -m pytest tests/ -q
```

## API Endpoints

| Method | Endpoint                     | Description                                                                  |
| ------ | ---------------------------- | ---------------------------------------------------------------------------- |
| GET    | `/health`                  | Check API availability                                                       |
| POST   | `/documents/upload`        | Validate, process, and store a PDF; initiate background embedding generation |
| GET    | `/documents/{document_id}` | Retrieve document metadata and embedding status                              |
| GET    | `/search`                  | Retrieve semantically relevant document chunks                               |

### Example: Semantic Search

```http
GET /search?query=artificial%20intelligence&top_k=3
```

Search results include similarity scores and source metadata so retrieved information can be traced to its original document.

The `/search` endpoint currently returns retrieved passages, not LLM-generated answers.

## Development Roadmap

### Completed

- [X] PDF ingestion and validation
- [X] Text extraction and sentence-aware chunking
- [X] SQLite document persistence
- [X] Multilingual embeddings
- [X] Semantic search with source metadata
- [X] Automated background embedding generation
- [X] Embedding status tracking
- [X] Atomic claims and token-validated completion
- [X] Transactional vector persistence and rollback
- [X] Embedding completeness validation
- [X] Foundational stale-task recovery
- [X] Automated regression tests

### Planned

- [ ] Recovery concurrency testing and retry policies
- [ ] Systematic retrieval evaluation and optimization
- [ ] LLM-powered question answering using RAG
- [ ] Grounded answers with verifiable source citations
- [ ] Document listing, management, and deletion
- [ ] User-friendly frontend
- [ ] Docker packaging
- [ ] CI, deployment, and additional production hardening

## Project Status

**Active development — functional multilingual retrieval backend.**

Evidence AI currently provides an end-to-end pipeline from PDF ingestion to multilingual semantic retrieval, supported by persistent storage and automated tests.

Development is focused on strengthening reliability, evaluating retrieval performance, and implementing grounded LLM-based question answering.

The long-term objective is to build a practical, maintainable document research assistant that demonstrates both applied NLP capabilities and backend AI engineering principles.
