# NATO Doctrine RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for querying NATO military doctrine documents using natural language.

## Features

- **Advanced PDF Processing**: IBM Docling + pdfplumber for optimal text extraction
- **Smart Chunking**: Semantic chunking with overlap and metadata preservation
- **Vector Search**: Milvus with HNSW indexing for fast similarity search
- **Embeddings**: nomic-embed-text (768-dim) via Ollama
- **LLM**: gemma3 for natural language generation
- **Modern UI**: React + Vite chat interface with source citations
- **Containerized**: Full podman-compose deployment

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed system design.

## Prerequisites

1. **Podman & Podman Compose**
   ```bash
   # Install podman and podman-compose
   sudo dnf install podman podman-compose  # Fedora
   ```

2. **Ollama** (running on host)
   ```bash
   # Install Ollama
   curl -fsSL https://ollama.com/install.sh | sh

   # Pull required models
   ollama pull nomic-embed-text
   ollama pull gemma3
   ```

3. **System Resources**
   - RAM: 8GB minimum (16GB recommended)
   - Storage: 20GB for documents + vectors
   - CPU: 4+ cores recommended

## Quick Start

### 1. Clone and Setup

```bash
cd /home/leif/workspace/rag

# Ensure Ollama is running
systemctl status ollama  # or: ollama serve

# Verify models are available
ollama list
```

### 2. Build and Start Services

```bash
# Build and start all services
podman-compose up -d --build

# Check service status
podman-compose ps

# View logs
podman-compose logs -f backend
```

Services will be available at:
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Milvus**: localhost:19530

### 3. Ingest Documents

The documents in the `docs/` folder need to be processed and indexed.

**Option A: Via API**

```bash
# Trigger ingestion via API endpoint
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"force_reindex": false}'
```

**Option B: Via Python Script**

```bash
# Enter the backend container
podman exec -it rag-backend /bin/bash

# Run ingestion script
python -m app.scripts.ingest
```

**Option C: Manual Python**

Create `backend/app/scripts/ingest.py`:

```python
import sys
sys.path.insert(0, '/app')

from app.ingestion import PDFProcessor, AdvancedChunker, EmbeddingService
from app.retrieval import MilvusVectorStore
from pathlib import Path
import json

# Initialize components
embedder = EmbeddingService(model="nomic-embed-text")
vector_store = MilvusVectorStore(host="milvus", port="19530")
vector_store.connect()
vector_store.create_collection(drop_existing=False)
vector_store.create_index()
vector_store.load_collection()

processor = PDFProcessor(use_docling=True)
chunker = AdvancedChunker(max_tokens=512, overlap_tokens=50)

# Process all PDFs
docs_dir = Path("/app/docs")
pdf_files = list(docs_dir.glob("*.pdf"))

print(f"Processing {len(pdf_files)} PDFs...")

for pdf_file in pdf_files:
    print(f"\nProcessing: {pdf_file.name}")

    # Extract text
    pages = processor.process_pdf(str(pdf_file))

    # Chunk
    chunks = chunker.chunk_pages(pages, pdf_file.name)

    # Embed
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_batch(texts)

    # Prepare data
    chunk_data = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_dict = {
            "vector": embedding,
            "text": chunk.text,
            "document_name": pdf_file.name,
            "page_number": chunk.page_number,
            "section_heading": chunk.section_heading or "",
            "chunk_index": chunk.chunk_index,
            "metadata_json": json.dumps(chunk.metadata)
        }
        chunk_data.append(chunk_dict)

    # Insert
    vector_store.insert_chunks(chunk_data)
    print(f"Inserted {len(chunk_data)} chunks")

print("\nIngestion complete!")
```

Then run:
```bash
podman exec -it rag-backend python /app/scripts/ingest.py
```

### 4. Start Chatting

1. Open http://localhost:3000
2. Ask questions about NATO doctrine
3. View source citations with document references

Example queries:
- "What are NATO's strategic commands?"
- "Explain force protection procedures"
- "What is the role of Allied Command Operations?"

## Project Structure

```
rag/
├── docs/                      # Your PDF documents (40 NATO doctrine PDFs)
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI application
│   │   ├── models/           # Pydantic schemas
│   │   ├── ingestion/        # PDF processing, chunking, embedding
│   │   ├── retrieval/        # Vector search, RAG retrieval
│   │   └── llm/              # Ollama integration
│   ├── requirements.txt
│   └── Containerfile
├── frontend/
│   ├── src/
│   │   ├── components/       # React components
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── Containerfile
├── compose.yaml              # Podman compose configuration
├── ARCHITECTURE.md           # Detailed architecture
├── PLAN.md                   # Original plan
└── README.md                 # This file
```

## API Endpoints

### Chat
```bash
POST /api/chat
{
  "message": "What are NATO's strategic commands?",
  "top_k": 5,
  "include_sources": true
}
```

### Streaming Chat
```bash
POST /api/chat/stream
# Returns NDJSON stream
```

### Ingest Documents
```bash
POST /api/ingest
{
  "document_paths": null,  # null = all docs
  "force_reindex": false
}
```

### Health Check
```bash
GET /api/health
```

## Configuration

### Environment Variables

Backend (`backend/.env`):
```bash
MILVUS_HOST=milvus
MILVUS_PORT=19530
OLLAMA_HOST=http://host.containers.internal:11434
EMBEDDING_MODEL=nomic-embed-text
LOG_LEVEL=INFO
```

### Chunking Parameters

Modify in `backend/app/ingestion/chunker.py`:
```python
AdvancedChunker(
    max_tokens=512,      # Max tokens per chunk
    overlap_tokens=50,   # Overlap between chunks
    min_chunk_tokens=50  # Minimum chunk size
)
```

### Vector Search Parameters

Modify in `backend/app/retrieval/vector_store.py`:
```python
# HNSW index parameters
{
    "M": 16,              # Links per node (higher = better recall)
    "efConstruction": 200 # Build quality (higher = better index)
}

# Search parameters
{
    "ef": 64  # Search quality (higher = better recall)
}
```

## Optimization Tips

### 1. Chunking Strategy
- **Larger chunks** (1024 tokens): Better context, fewer chunks
- **Smaller chunks** (256 tokens): More precise retrieval, more chunks
- **More overlap** (100 tokens): Better context preservation, larger vectors

### 2. Embedding Model
- **nomic-embed-text**: 768-dim, good balance
- **mxbai-embed-large**: 1024-dim, higher quality
- Trade-off: dimension vs speed

### 3. Retrieval Parameters
- **top_k**: Number of chunks to retrieve (5-10 recommended)
- **score_threshold**: Minimum similarity (0.5-0.7)
- **context_window**: Include adjacent chunks (±1 recommended)

### 4. LLM Parameters
- **temperature**: Lower (0.3-0.5) for factual answers
- **max_tokens**: 2048 for detailed responses

## Troubleshooting

### Ollama Connection Issues

```bash
# Check Ollama is running on host
systemctl status ollama
# or
ps aux | grep ollama

# Test from container
podman exec -it rag-backend curl http://host.containers.internal:11434/api/tags
```

### Milvus Not Starting

```bash
# Check Milvus logs
podman-compose logs milvus

# Ensure dependencies are healthy
podman-compose ps

# Restart Milvus stack
podman-compose restart etcd minio milvus
```

### Out of Memory

```bash
# Reduce batch size in embedder
# Edit backend/app/ingestion/embedder.py
EmbeddingService(batch_size=16)  # Default: 32

# Reduce chunk size
AdvancedChunker(max_tokens=256)  # Default: 512
```

### Slow Ingestion

```bash
# Process documents in batches
# Increase embedding batch size if you have RAM
EmbeddingService(batch_size=64)

# Use parallel processing (future enhancement)
```

## Development

### Run Backend Locally

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt

# Run with hot reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Run Frontend Locally

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

### Run Tests

```bash
# Backend tests (create tests/ directory)
cd backend
pytest tests/

# Frontend tests
cd frontend
npm test
```

## Performance Benchmarks

**Ingestion** (40 NATO PDFs, ~5000 pages):
- PDF Processing: ~30 min (with Docling)
- Chunking: ~2 min
- Embedding: ~15 min (32 batch size)
- Total: ~45 min

**Query** (single question):
- Embedding: ~200ms
- Vector Search: ~50ms
- LLM Generation: ~2-5s (gemma3)
- Total: ~3-6s

## Future Enhancements

1. **Query Expansion**: Use LLM to generate alternative phrasings
2. **Hybrid Search**: Combine dense vectors + BM25 sparse retrieval
3. **Reranking**: Cross-encoder for top-k refinement
4. **Multi-modal**: Extract and index images/diagrams
5. **Filters**: Search by document, section, date range
6. **Redis Cache**: Cache frequent queries and embeddings
7. **Feedback Loop**: Learn from user interactions
8. **Authentication**: Add user auth and sessions

## License

This project is for research and educational purposes.

## Support

For issues or questions:
1. Check logs: `podman-compose logs -f`
2. Review ARCHITECTURE.md for system design
3. Check API docs: http://localhost:8000/docs

---

Built with Docling, Milvus, Ollama, FastAPI, and React.
