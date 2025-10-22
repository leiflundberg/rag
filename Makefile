.PHONY: help build up down restart logs clean ingest health dev-up dev-down dev-backend dev-ingest dev-ingest-bg dev-ingest-logs dev-ingest-tail dev-ingest-stop dev-stop-ingest dev-ingest-status drop dev-drop

# Use podman compose (built-in) instead of podman-compose
COMPOSE = podman compose

help:
	@echo "NATO Doctrine RAG - Available Commands"
	@echo "======================================"
	@echo "Production Commands:"
	@echo "  make build      - Build all containers"
	@echo "  make up         - Start all services"
	@echo "  make down       - Stop all services"
	@echo "  make restart    - Restart all services"
	@echo "  make logs       - View logs (all services)"
	@echo "  make logs-backend - View backend logs"
	@echo "  make logs-frontend - View frontend logs"
	@echo "  make logs-milvus - View Milvus logs"
	@echo ""
	@echo "Development Commands:"
	@echo "  make dev-up              - Start dev services (Milvus + frontend only)"
	@echo "  make dev-down            - Stop dev services"
	@echo "  make dev-backend         - Run backend locally (requires dev-up first)"
	@echo "  make dev-ingest          - Run document ingestion locally (foreground)"
	@echo "  make dev-ingest-bg       - Run document ingestion in background"
	@echo "  make dev-ingest-status   - Check if ingestion is running"
	@echo "  make dev-ingest-tail     - Follow ingestion logs in real-time"
	@echo "  make dev-ingest-logs     - View full ingestion log"
	@echo "  make dev-stop-ingest     - Stop background ingestion"
	@echo ""
	@echo "Utility Commands:"
	@echo "  make ingest     - Run document ingestion (production)"
	@echo "  make drop       - Drop and recreate Milvus collection (production)"
	@echo "  make dev-drop   - Drop and recreate Milvus collection (development)"
	@echo "  make health     - Check system health"
	@echo "  make clean      - Remove containers and volumes"
	@echo "  make shell-backend - Open shell in backend container"
	@echo "  make test-ollama - Test Ollama connection"

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

restart:
	$(COMPOSE) restart

logs:
	$(COMPOSE) logs -f

logs-backend:
	$(COMPOSE) logs -f backend

logs-frontend:
	$(COMPOSE) logs -f frontend

logs-milvus:
	$(COMPOSE) logs -f milvus

ingest:
	@echo "Running document ingestion..."
	podman exec -it rag-backend python -m app.scripts.ingest

drop:
	@echo "Dropping and recreating Milvus collection (production)..."
	podman exec -it rag-backend python -c "from app.retrieval.vector_store import MilvusVectorStore; store = MilvusVectorStore(); store.connect(); store.create_collection(drop_existing=True); store.create_index(); print('Collection recreated successfully!')"

dev-drop:
	@echo "Dropping and recreating Milvus collection (development)..."
	@echo "Make sure Milvus is running (make dev-up)"
	@echo ""
	cd backend && bash -c 'set -a && source .env.dev && set +a && python -c "from app.retrieval.vector_store import MilvusVectorStore; store = MilvusVectorStore(); store.connect(); store.create_collection(drop_existing=True); store.create_index(); print(\"Collection recreated successfully!\")"'

dev-ingest:
	@echo "Running document ingestion (development mode)..."
	@echo "Make sure Milvus is running (make dev-up)"
	@echo ""
	cd backend && bash -c 'set -a && source .env.dev && set +a && python -m app.scripts.ingest'

dev-ingest-bg:
	@echo "Starting document ingestion in background..."
	@echo "Make sure Milvus is running (make dev-up)"
	@echo ""
	@mkdir -p logs
	@TIMESTAMP=$$(date +%Y%m%d%H%M) && \
	LOGFILE="logs/$${TIMESTAMP}_ingest_shell.log" && \
	cd backend && nohup bash -c 'set -a && source .env.dev && set +a && python -m app.scripts.ingest' > ../$${LOGFILE} 2>&1 & \
	echo "Ingestion started in background!" && \
	echo "Log file: $${LOGFILE}" && \
	echo "- View progress: cat $${LOGFILE}" && \
	echo "- Follow live:   tail -f $${LOGFILE}" && \
	echo "- Stop process:  make dev-ingest-stop" && \
	sleep 1 && \
	if [ -f "$${LOGFILE}" ]; then echo "\nFirst few lines:"; head -n 10 "$${LOGFILE}"; fi

dev-ingest-logs:
	@LATEST_LOG=$$(ls -t logs/*_ingest*.log 2>/dev/null | head -n 1); \
	if [ -n "$${LATEST_LOG}" ]; then \
		echo "Viewing: $${LATEST_LOG}"; \
		cat "$${LATEST_LOG}"; \
	else \
		echo "No ingestion log found. Has ingestion been started?"; \
	fi

dev-ingest-tail:
	@LATEST_LOG=$$(ls -t logs/*_ingest*.log 2>/dev/null | head -n 1); \
	if [ -n "$${LATEST_LOG}" ]; then \
		echo "Following: $${LATEST_LOG}"; \
		tail -f "$${LATEST_LOG}"; \
	else \
		echo "No ingestion log found. Has ingestion been started?"; \
	fi

dev-ingest-stop:
	@echo "Stopping ingestion process..."
	@pkill -f "python -m app.scripts.ingest" && echo "Ingestion process stopped" || echo "No ingestion process found"

dev-stop-ingest: dev-ingest-stop

dev-ingest-status:
	@echo "Checking ingestion status..."
	@LATEST_LOG=$$(ls -t logs/*_ingest*.log 2>/dev/null | head -n 1); \
	if pgrep -f "python -m app.scripts.ingest" > /dev/null; then \
		echo "✓ Ingestion is RUNNING (PID: $$(pgrep -f 'python -m app.scripts.ingest'))"; \
		if [ -n "$${LATEST_LOG}" ]; then \
			echo "\nLatest log: $${LATEST_LOG}"; \
			echo "\nLast 5 lines of log:"; \
			tail -n 5 "$${LATEST_LOG}"; \
		fi \
	else \
		echo "✗ Ingestion is NOT running"; \
		if [ -n "$${LATEST_LOG}" ]; then \
			echo "\nLatest log: $${LATEST_LOG}"; \
			echo "\nLast 10 lines of log:"; \
			tail -n 10 "$${LATEST_LOG}"; \
		fi \
	fi

health:
	@echo "Checking system health..."
	@curl -s http://localhost:8000/api/health | python -m json.tool

clean:
	$(COMPOSE) down -v
	@echo "Containers and volumes removed"

shell-backend:
	podman exec -it rag-backend /bin/bash

test-ollama:
	@echo "Testing Ollama connection from backend container..."
	podman exec -it rag-backend curl -s http://host.containers.internal:11434/api/tags

# Development commands
dev-up:
	@echo "Starting development environment (Milvus + frontend only)..."
	$(COMPOSE) -f compose.dev.yaml up -d
	@echo ""
	@echo "Development services started!"
	@echo "Now run 'make dev-backend' in another terminal to start the backend"

dev-down:
	$(COMPOSE) -f compose.dev.yaml down

dev-backend:
	@echo "Starting backend in development mode..."
	@echo "Make sure you have run 'make dev-up' first!"
	@echo ""
	cd backend && bash -c 'set -a && source .env.dev && set +a && python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000'

dev-frontend:
	cd frontend && npm run dev

install-backend:
	cd backend && uv pip install -r requirements.txt

install-frontend:
	cd frontend && npm install
