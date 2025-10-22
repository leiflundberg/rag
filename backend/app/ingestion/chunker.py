"""
Advanced chunking strategies for optimal RAG performance.

Implements a hybrid approach:
1. Semantic chunking based on document structure
2. Recursive character splitting with token limits
3. Overlap between chunks to preserve context
4. Metadata preservation for better retrieval
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import tiktoken
from loguru import logger


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    page_number: int
    section_heading: Optional[str] = None
    chunk_index: int = 0
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class AdvancedChunker:
    """
    Advanced chunking with semantic awareness and optimal token management.

    Key Features:
    - Respects document structure (sections, paragraphs)
    - Token-based splitting (not just characters)
    - Configurable overlap to preserve context
    - Metadata enrichment for better retrieval
    """

    def __init__(
        self,
        max_tokens: int = 512,
        overlap_tokens: int = 50,
        min_chunk_tokens: int = 50,
        model_name: str = "gpt-3.5-turbo"  # For tokenization
    ):
        """
        Initialize chunker with token-based parameters.

        Args:
            max_tokens: Maximum tokens per chunk
            overlap_tokens: Tokens to overlap between chunks
            min_chunk_tokens: Minimum tokens for a valid chunk
            model_name: Tokenizer model (for counting tokens)
        """
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_chunk_tokens = min_chunk_tokens

        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to cl100k_base (GPT-3.5/GPT-4)
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

        logger.info(
            f"Chunker initialized: max_tokens={max_tokens}, "
            f"overlap={overlap_tokens}, min={min_chunk_tokens}"
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.tokenizer.encode(text))

    def extract_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract sections from text based on heading patterns.

        Returns: List of (heading, content) tuples
        """
        # Common heading patterns in NATO documents
        heading_patterns = [
            r'^([A-Z][A-Z\s]{3,})\s*$',  # ALL CAPS headings
            r'^(\d+\.\s+[A-Z][^\n]{5,})\s*$',  # Numbered headings
            r'^(Chapter\s+\d+[^\n]*)\s*$',  # Chapter headings
            r'^(Section\s+\d+[^\n]*)\s*$',  # Section headings
            r'^(Annex\s+[A-Z][^\n]*)\s*$',  # Annex headings
        ]

        sections = []
        current_heading = None
        current_content = []

        lines = text.split('\n')

        for line in lines:
            is_heading = False

            # Check if line matches any heading pattern
            for pattern in heading_patterns:
                match = re.match(pattern, line.strip(), re.MULTILINE)
                if match:
                    # Save previous section
                    if current_heading is not None:
                        sections.append((
                            current_heading,
                            '\n'.join(current_content)
                        ))

                    current_heading = match.group(1).strip()
                    current_content = []
                    is_heading = True
                    break

            if not is_heading:
                current_content.append(line)

        # Add final section
        if current_heading is not None:
            sections.append((current_heading, '\n'.join(current_content)))

        # If no sections found, treat entire text as one section
        if not sections:
            sections.append(("Document", text))

        return sections

    def split_on_paragraphs(self, text: str) -> List[str]:
        """Split text on paragraph boundaries"""
        # Split on double newlines or multiple spaces
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def split_on_sentences(self, text: str) -> List[str]:
        """Split text on sentence boundaries"""
        # Simple sentence splitter (can be improved with nltk)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def recursive_split(
        self,
        text: str,
        max_tokens: int,
        separators: Optional[List[str]] = None
    ) -> List[str]:
        """
        Recursively split text using increasingly fine-grained separators.

        Hierarchy: paragraphs -> sentences -> words
        """
        if separators is None:
            separators = ['\n\n', '\n', '. ', ' ']

        # Base case: text is small enough
        if self.count_tokens(text) <= max_tokens:
            return [text]

        # Try current separator
        if not separators:
            # Last resort: split by characters
            tokens = self.tokenizer.encode(text)
            chunks = []
            for i in range(0, len(tokens), max_tokens):
                chunk_tokens = tokens[i:i + max_tokens]
                chunks.append(self.tokenizer.decode(chunk_tokens))
            return chunks

        separator = separators[0]
        splits = text.split(separator)

        chunks = []
        current_chunk = []
        current_tokens = 0

        for split in splits:
            split_tokens = self.count_tokens(split)

            # If single split is too large, recursively split it
            if split_tokens > max_tokens:
                # Save current chunk first
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                    current_chunk = []
                    current_tokens = 0

                # Recursively split the large piece
                sub_chunks = self.recursive_split(
                    split,
                    max_tokens,
                    separators[1:]
                )
                chunks.extend(sub_chunks)

            # If adding this split would exceed max, save current chunk
            elif current_tokens + split_tokens > max_tokens:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                current_chunk = [split]
                current_tokens = split_tokens

            # Add to current chunk
            else:
                current_chunk.append(split)
                current_tokens += split_tokens

        # Add final chunk
        if current_chunk:
            chunks.append(separator.join(current_chunk))

        return chunks

    def create_overlapping_chunks(self, chunks: List[str]) -> List[str]:
        """
        Add overlap between consecutive chunks for context preservation.
        """
        if len(chunks) <= 1:
            return chunks

        overlapped_chunks = []

        for i, chunk in enumerate(chunks):
            chunk_text = chunk

            # Add overlap from previous chunk (suffix)
            if i > 0:
                prev_tokens = self.tokenizer.encode(chunks[i - 1])
                if len(prev_tokens) > self.overlap_tokens:
                    overlap_tokens = prev_tokens[-self.overlap_tokens:]
                    overlap_text = self.tokenizer.decode(overlap_tokens)
                    chunk_text = overlap_text + " " + chunk_text

            overlapped_chunks.append(chunk_text)

        return overlapped_chunks

    def chunk_document(
        self,
        text: str,
        document_name: str,
        page_number: int = 1
    ) -> List[Chunk]:
        """
        Main chunking method: combines semantic + token-based strategies.

        Process:
        1. Extract sections (semantic structure)
        2. Split sections into token-limited chunks
        3. Add overlap between chunks
        4. Enrich with metadata
        """
        chunks = []
        chunk_index = 0

        # Extract sections
        sections = self.extract_sections(text)
        logger.info(f"Extracted {len(sections)} sections from {document_name}")

        for section_heading, section_content in sections:
            # Skip empty sections
            if not section_content.strip():
                continue

            # Split section into chunks
            section_chunks = self.recursive_split(
                section_content,
                self.max_tokens
            )

            # Add overlap
            section_chunks = self.create_overlapping_chunks(section_chunks)

            # Create Chunk objects with metadata
            for chunk_text in section_chunks:
                # Skip chunks that are too small
                if self.count_tokens(chunk_text) < self.min_chunk_tokens:
                    continue

                chunk = Chunk(
                    text=chunk_text.strip(),
                    page_number=page_number,
                    section_heading=section_heading,
                    chunk_index=chunk_index,
                    metadata={
                        "document_name": document_name,
                        "token_count": self.count_tokens(chunk_text),
                        "char_count": len(chunk_text)
                    }
                )
                chunks.append(chunk)
                chunk_index += 1

        if chunks:
            avg_tokens = sum(c.metadata['token_count'] for c in chunks) / len(chunks)
            logger.info(
                f"Created {len(chunks)} chunks from {document_name} "
                f"(avg {avg_tokens:.0f} tokens/chunk)"
            )
        else:
            logger.warning(f"No chunks created from {document_name} - text may be too short")

        return chunks

    def chunk_pages(
        self,
        pages: List[Dict[str, Any]],
        document_name: str
    ) -> List[Chunk]:
        """
        Chunk a list of pages from a document.

        Args:
            pages: List of dicts with 'text' and 'page_number' keys
            document_name: Name of the source document

        Returns:
            List of Chunk objects
        """
        all_chunks = []

        for page in pages:
            page_text = page.get('text', '')
            page_num = page.get('page_number', 1)

            if not page_text.strip():
                continue

            chunks = self.chunk_document(
                text=page_text,
                document_name=document_name,
                page_number=page_num
            )
            all_chunks.extend(chunks)

        # Re-index all chunks sequentially
        for i, chunk in enumerate(all_chunks):
            chunk.chunk_index = i

        return all_chunks


# Example usage
if __name__ == "__main__":
    chunker = AdvancedChunker(max_tokens=512, overlap_tokens=50)

    sample_text = """
    CHAPTER 1: INTRODUCTION

    This is a sample NATO doctrine document. It contains important information
    about military operations and procedures.

    1.1 Purpose

    The purpose of this document is to provide guidance on operational procedures.
    This section explains the key objectives and scope.

    1.2 Scope

    This document applies to all NATO member forces. It covers tactical and
    strategic operations in various domains.
    """

    chunks = chunker.chunk_document(sample_text, "sample.pdf", page_number=1)

    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i} ---")
        print(f"Section: {chunk.section_heading}")
        print(f"Tokens: {chunk.metadata['token_count']}")
        print(f"Text: {chunk.text[:100]}...")
