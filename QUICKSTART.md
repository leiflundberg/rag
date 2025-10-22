# Quick Start Guide

Get your NATO Doctrine RAG system running in 5 minutes.

## Prerequisites Check

```bash
# 1. Check Podman
podman --version
# Should show: podman version 4.x or higher

# 2. Check Podman Compose
podman-compose --version
# Should show: podman-compose version 1.x or higher

# 3. Check Ollama
systemctl status ollama
# Should show: active (running)

# 4. Check Ollama models
ollama list
# Should show: nomic-embed-text and gemma3
```

## Install Missing Prerequisites

### Install Ollama Models

```bash
ollama pull nomic-embed-text
ollama pull gemma3
```

If Ollama is not installed:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

## Setup Steps

### 1. Navigate to Project

```bash
cd /home/leif/workspace/rag
```

### 2. Start Services

```bash
# Build and start all containers
make build
make up

# Or without make:
podman-compose up -d --build

# Wait for services to be healthy (30-60 seconds)
make logs
```

### 3. Verify Services

```bash
# Check all services are running
podman-compose ps

# Should see:
# - milvus-etcd (healthy)
# - milvus-minio (healthy)
# - milvus-standalone (healthy)
# - rag-backend (running)
# - rag-frontend (running)

# Check health endpoint
make health

# Or:
curl http://localhost:8000/api/health
```

### 4. Ingest Documents

This will process all 40 PDFs in the `docs/` folder:

```bash
# Run ingestion (takes ~30-60 minutes)
make ingest

# Or:
podman exec -it rag-backend python -m app.scripts.ingest

# Monitor progress in another terminal:
make logs-backend
```

### 5. Open Chat Interface

```bash
# Open in your browser:
firefox http://localhost:3000

# Or:
xdg-open http://localhost:3000
```

## Verify It's Working

### Test Query via UI

1. Go to http://localhost:3000
2. Type: "What are NATO's strategic commands?"
3. Wait for response (3-6 seconds)
4. Should see answer with source citations

### Test Query via API

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are NATO strategic commands?",
    "top_k": 5,
    "include_sources": true
  }' | python -m json.tool
```

## Common Issues

### Issue: Ollama connection fails

**Solution:**
```bash
# Check Ollama is running
systemctl status ollama

# If not running:
sudo systemctl start ollama

# Test from backend container:
make test-ollama
```

### Issue: Milvus not healthy

**Solution:**
```bash
# Check Milvus logs
make logs-milvus

# Restart Milvus stack
podman-compose restart etcd minio milvus

# Wait 30 seconds and check again
podman-compose ps
```

### Issue: Frontend can't connect to backend

**Solution:**
```bash
# Check backend is running
make logs-backend

# Verify backend is accessible
curl http://localhost:8000/api/health

# Restart frontend
podman-compose restart frontend
```

### Issue: Out of memory during ingestion

**Solution:**
Edit `backend/app/ingestion/embedder.py` and reduce batch size:
```python
EmbeddingService(batch_size=16)  # Default: 32
```

## Next Steps

1. **Read Full Documentation**: See [README.md](README.md)
2. **Understand Architecture**: See [ARCHITECTURE.md](ARCHITECTURE.md)
3. **Customize Settings**: Edit chunking/embedding parameters
4. **Add More Documents**: Drop PDFs in `docs/` and re-run ingestion

## Daily Usage

```bash
# Start system
make up

# Open chat
firefox http://localhost:3000

# Stop system
make down

# View logs
make logs
```

## Performance Tips

- **First query**: Slower (~10s) due to cold start
- **Subsequent queries**: Faster (~3-6s)
- **Batch ingestion**: Process documents in groups if low on RAM
- **Index optimization**: Adjust HNSW parameters for speed/accuracy trade-off

## Support

Having issues? Check:
1. `make logs` for error messages
2. http://localhost:8000/docs for API documentation
3. README.md for detailed troubleshooting

---

Enjoy querying NATO doctrine with natural language!
