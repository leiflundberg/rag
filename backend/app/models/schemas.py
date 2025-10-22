from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class DocumentChunk(BaseModel):
    """Represents a chunk of text from a document"""
    text: str
    document_name: str
    page_number: int
    section_heading: Optional[str] = None
    chunk_index: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EmbeddedChunk(DocumentChunk):
    """Document chunk with embedding vector"""
    vector: List[float]


class ChatMessage(BaseModel):
    """Chat message from user or assistant"""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    """Request for chat endpoint"""
    message: str
    conversation_history: List[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)
    include_sources: bool = True


class SourceReference(BaseModel):
    """Reference to source document"""
    document_name: str
    page_number: int
    section_heading: Optional[str] = None
    text_snippet: str
    relevance_score: float


class ChatResponse(BaseModel):
    """Response from chat endpoint"""
    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    processing_time: float


class IngestionRequest(BaseModel):
    """Request to ingest documents"""
    document_paths: Optional[List[str]] = None  # If None, process all in docs/
    force_reindex: bool = False


class IngestionStatus(BaseModel):
    """Status of document ingestion"""
    status: str
    documents_processed: int
    chunks_created: int
    total_embeddings: int
    errors: List[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """Information about an indexed document"""
    name: str
    page_count: int
    chunk_count: int
    indexed_at: datetime
