"""
PDF processing using IBM Docling and pdfplumber.

Strategy:
1. Try Docling first (better structure understanding)
2. Fallback to pdfplumber for complex/scanned PDFs
3. Extract text with layout and metadata preservation
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import pdfplumber
from loguru import logger

try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    DOCLING_AVAILABLE = True
except ImportError:
    logger.warning("Docling not available, will use pdfplumber only")
    DOCLING_AVAILABLE = False


class PDFProcessor:
    """
    Processes PDF documents with fallback strategies.

    Priority:
    1. Docling: Advanced layout understanding, tables, figures
    2. pdfplumber: Reliable text extraction for complex PDFs
    """

    def __init__(self, use_docling: bool = True):
        """
        Initialize PDF processor.

        Args:
            use_docling: Whether to attempt Docling first (if available)
        """
        self.use_docling = use_docling and DOCLING_AVAILABLE

        if self.use_docling:
            # Configure Docling with optimal settings for NATO docs
            # Note: Newer versions of Docling use different API
            try:
                # Try newer API first
                from docling.document_converter import PdfFormatOption

                self.docling_converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_options=PdfPipelineOptions(
                                do_ocr=True,  # Enable OCR for scanned pages
                                do_table_structure=True  # Extract tables
                            )
                        )
                    }
                )
            except (ImportError, TypeError):
                # Fallback to simpler initialization
                self.docling_converter = DocumentConverter()

            logger.info("Initialized with Docling + pdfplumber")
        else:
            self.docling_converter = None
            logger.info("Initialized with pdfplumber only")

    def extract_with_docling(self, pdf_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Extract text using Docling with proper page tracking.

        Returns:
            List of page dicts with 'text' and 'page_number', or None if failed
        """
        if not self.docling_converter:
            return None

        try:
            logger.info(f"Processing {pdf_path} with Docling")
            result = self.docling_converter.convert(pdf_path)

            # Use Docling's built-in page tracking via provenance information
            # Each item has .prov[0].page_no which tells us which page it's on
            page_texts = {}  # page_no -> list of text items

            # Iterate through all document items and group by page
            for item, level in result.document.iterate_items():
                if hasattr(item, 'text') and item.text:
                    # Get page number from provenance
                    if hasattr(item, 'prov') and len(item.prov) > 0:
                        page_no = item.prov[0].page_no

                        if page_no not in page_texts:
                            page_texts[page_no] = []

                        page_texts[page_no].append(item.text)

            # Convert to list of page dicts
            pages = []
            for page_no in sorted(page_texts.keys()):
                page_text = '\n'.join(page_texts[page_no])
                pages.append({
                    'text': page_text,
                    'page_number': page_no,
                    'metadata': {
                        'extraction_method': 'docling',
                        'item_count': len(page_texts[page_no])
                    }
                })

            logger.info(f"Docling extracted {len(pages)} pages from {pdf_path}")
            return pages if pages else None

        except Exception as e:
            logger.warning(f"Docling extraction failed for {pdf_path}: {e}")
            return None

    def extract_with_pdfplumber(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract text using pdfplumber (fallback method).

        Returns:
            List of page dicts with 'text' and 'page_number'
        """
        pages = []

        try:
            logger.info(f"Processing {pdf_path} with pdfplumber")

            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # Extract text
                    text = page.extract_text() or ""

                    # Extract tables separately for better formatting
                    tables = page.extract_tables()
                    table_text = []

                    for table in tables:
                        # Convert table to text representation
                        for row in table:
                            row_text = ' | '.join(str(cell) if cell else '' for cell in row)
                            table_text.append(row_text)

                    # Combine regular text and tables
                    full_text = text
                    if table_text:
                        full_text += '\n\nTABLES:\n' + '\n'.join(table_text)

                    pages.append({
                        'text': full_text,
                        'page_number': page_num,
                        'metadata': {
                            'extraction_method': 'pdfplumber',
                            'table_count': len(tables),
                            'width': page.width,
                            'height': page.height
                        }
                    })

            logger.info(f"pdfplumber extracted {len(pages)} pages from {pdf_path}")
            return pages

        except Exception as e:
            logger.error(f"pdfplumber extraction failed for {pdf_path}: {e}")
            raise

    def process_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Process a PDF file with fallback strategy.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of page dicts with 'text', 'page_number', and 'metadata'
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # Try Docling first
        if self.use_docling:
            pages = self.extract_with_docling(pdf_path)
            if pages:
                return pages
            logger.info(f"Falling back to pdfplumber for {pdf_path}")

        # Fallback to pdfplumber
        return self.extract_with_pdfplumber(pdf_path)

    def process_directory(self, directory: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Process all PDFs in a directory.

        Args:
            directory: Path to directory containing PDFs

        Returns:
            Dict mapping filename to list of page dicts
        """
        directory_path = Path(directory)
        pdf_files = list(directory_path.glob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDF files in {directory}")

        results = {}
        errors = []

        for pdf_file in pdf_files:
            try:
                pages = self.process_pdf(str(pdf_file))
                results[pdf_file.name] = pages
                logger.info(f"Successfully processed {pdf_file.name}")
            except Exception as e:
                error_msg = f"Failed to process {pdf_file.name}: {e}"
                logger.error(error_msg)
                errors.append(error_msg)

        logger.info(
            f"Processed {len(results)}/{len(pdf_files)} PDFs successfully"
        )

        if errors:
            logger.warning(f"Encountered {len(errors)} errors")

        return results

    def get_document_info(self, pdf_path: str) -> Dict[str, Any]:
        """
        Get basic information about a PDF.

        Returns:
            Dict with page_count and file_size
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                return {
                    'page_count': len(pdf.pages),
                    'file_size': os.path.getsize(pdf_path),
                    'filename': os.path.basename(pdf_path)
                }
        except Exception as e:
            logger.error(f"Failed to get info for {pdf_path}: {e}")
            return {}


# Example usage
if __name__ == "__main__":
    processor = PDFProcessor()

    # Process single PDF
    # pages = processor.process_pdf("docs/AJP21.pdf")
    # print(f"Extracted {len(pages)} pages")
    # print(f"First page preview: {pages[0]['text'][:200]}...")

    # Process directory
    results = processor.process_directory("../../../docs")
    print(f"\nProcessed {len(results)} documents:")
    for filename, pages in results.items():
        print(f"  {filename}: {len(pages)} pages")
