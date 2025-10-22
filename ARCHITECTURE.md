# RAG System Architecture

## Overview
A production-grade Retrieval-Augmented Generation (RAG) system for NATO doctrine documents, optimized for semantic search and question answering.

## System Components

### 1. Document Processing Pipeline (Python)
**Purpose**: Extract, chunk, and embed PDF documents

**Key Technologies**:
- **IBM Docling**: Advanced PDF parsing with layout understanding (tables, figures, hierarchies)
- **pdfplumber**: Fallback extraction for complex PDFs
- **Chunking Strategy** (Hybrid Approach):
  - **Semantic Chunking**: Split on document structure (sections, paragraphs)
  - **Recursive Character Splitting**: Max 512 tokens per chunk
  - **Overlap**: 50 tokens between chunks to preserve context
  - **Metadata Preservation**: Document name, page number, section heading, chunk position

**Processing Flow**:
```
PDF → Docling Parser → Structure Extraction → Semantic Chunking →
Token-based Splitting → Overlap Creation → Metadata Tagging → Embeddings
```

### 2. Embedding Service
**Model**: nomic-embed-text (via Ollama or standalone)
- **Dimensions**: 768
- **Max Tokens**: 2048
- **Advantages**: Open-source, long context, trained for retrieval tasks

### 3. Vector Database (Milvus)
**Schema Design**:
```python
Collection: nato_doctrine
Fields:
  - id: int64 (primary key)
  - vector: float_vector[768]
  - text: varchar
  - document_name: varchar
  - page_number: int64
  - section_heading: varchar
  - chunk_index: int64
  - metadata: json
```

**Indexing**: HNSW (Hierarchical Navigable Small World)
- **Metric**: Cosine Similarity
- **Parameters**: M=16, efConstruction=200 (balanced speed/accuracy)

### 4. Backend API (FastAPI)
**Endpoints**:
- `POST /api/chat`: Chat interface with RAG
- `POST /api/ingest`: Trigger document ingestion
- `GET /api/documents`: List indexed documents
- `GET /api/health`: Health check

**RAG Query Pipeline**:
```
User Query → Embed Query → Vector Search (top-k=5) →
Rerank Results → Context Assembly → LLM Prompt → Stream Response
```

**Advanced Features**:
- **Hybrid Search**: Combine vector similarity + BM25 keyword matching
- **Query Rewriting**: Expand user query for better retrieval
- **Context Windowing**: Include adjacent chunks for coherence
- **Source Attribution**: Return document references with answers

### 5. LLM Inference (Ollama)
**Model**: gemma3 (already available as systemd service)
**Prompt Template**:
```
You are an expert on NATO military doctrine. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I cannot find this information in the provided documents."

Context:
{retrieved_chunks}

Question: {user_question}

Answer:
```

### 6. Frontend (React + Vite)
**Features**:
- Clean chat interface
- Message history
- Source citations with document/page references
- Streaming responses
- Loading states

## Deployment Architecture (Podman Compose)

```yaml
Services:
  1. milvus-etcd: Metadata storage for Milvus
  2. milvus-minio: Object storage for Milvus
  3. milvus-standalone: Vector database
  4. embedding-service: nomic-embed-text via Ollama
  5. backend: FastAPI application
  6. frontend: Nginx serving React app
```

**Network**:
- All services on `rag-network` bridge network
- Frontend exposed on port 3000
- Backend exposed on port 8000
- Milvus exposed on port 19530

## Data Flow

### Ingestion Phase
```
docs/*.pdf → Python Processor → Docling/pdfplumber →
Chunks + Metadata → Embedding Service → Milvus
```

### Query Phase
```
User Question → Frontend → Backend API → Embed Query →
Milvus Search → Retrieve Context → Ollama (gemma3) →
Generate Answer → Return with Sources → Frontend Display
```

## Key Optimizations

### Chunking Strategy
1. **Hierarchical Chunking**: Preserve document structure
2. **Semantic Boundaries**: Split on natural breaks (paragraphs, sections)
3. **Overlap**: 50-token overlap to prevent information loss at boundaries
4. **Metadata Enrichment**: Store section headings, page numbers for context

### Embedding Strategy
1. **Batch Processing**: Embed in batches of 32 for efficiency
2. **Normalization**: L2 normalize vectors for cosine similarity
3. **Caching**: Cache embeddings to avoid recomputation

### Retrieval Strategy
1. **Hybrid Search**: Combine dense (vector) + sparse (BM25) retrieval
2. **Reranking**: Use cross-encoder for top-k refinement (optional)
3. **MMR (Maximal Marginal Relevance)**: Diversify retrieved chunks
4. **Context Window**: Include ±1 adjacent chunks for coherence

### Performance Considerations
- **Milvus Index**: HNSW for fast approximate nearest neighbor search
- **Connection Pooling**: Reuse database connections
- **Async Processing**: Non-blocking I/O for API endpoints
- **Caching**: Redis for frequent queries (future enhancement)

## Directory Structure
```
rag/
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI app
│   │   ├── ingestion/
│   │   │   ├── processor.py  # PDF processing
│   │   │   ├── chunker.py    # Advanced chunking
│   │   │   └── embedder.py   # Embedding generation
│   │   ├── retrieval/
│   │   │   ├── search.py     # Vector search
│   │   │   └── reranker.py   # Result reranking
│   │   ├── llm/
│   │   │   └── ollama.py     # Ollama integration
│   │   └── models/
│   │       └── schemas.py    # Pydantic models
│   ├── requirements.txt
│   └── Containerfile
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── Chat.jsx
│   │   │   ├── Message.jsx
│   │   │   └── SourceCitation.jsx
│   │   └── main.jsx
│   ├── package.json
│   ├── vite.config.js
│   └── Containerfile
├── docs/                      # Your PDF documents
├── compose.yaml              # Podman compose config
├── PLAN.md
└── ARCHITECTURE.md
```

## Future Enhancements
1. **Query Expansion**: Use LLM to generate alternative phrasings
2. **Feedback Loop**: Learn from user interactions
3. **Multi-modal**: Extract and index images/diagrams
4. **Filters**: Search by specific documents or sections
5. **Redis Cache**: Cache frequent queries and embeddings
