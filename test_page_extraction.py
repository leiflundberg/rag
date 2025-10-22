#!/usr/bin/env python3
"""
Test script to verify Docling page extraction
"""
import sys
sys.path.insert(0, 'backend')

from pathlib import Path
from app.ingestion.processor import PDFProcessor

def test_page_extraction():
    """Test that pages are extracted correctly"""
    processor = PDFProcessor(use_docling=True)

    # Find a PDF to test
    docs_dir = Path("docs")
    pdf_files = sorted(docs_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found in docs/")
        return

    pdf_path = pdf_files[0]
    print(f"Testing with: {pdf_path.name}")
    print("=" * 70)

    # Process the PDF
    pages = processor.process_pdf(str(pdf_path))

    print(f"\n✓ Extracted {len(pages)} pages\n")

    # Show first 3 pages
    for i, page in enumerate(pages[:3], 1):
        print(f"--- Page {page['page_number']} ---")
        print(f"Method: {page['metadata'].get('extraction_method', 'unknown')}")
        print(f"Text length: {len(page['text'])} chars")
        print(f"Preview: {page['text'][:200]}...")
        print()

    if len(pages) > 3:
        print(f"... and {len(pages) - 3} more pages")

    print("\n✓ Test complete!")

if __name__ == "__main__":
    test_page_extraction()
