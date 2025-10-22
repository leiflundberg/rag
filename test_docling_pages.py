"""
Test script to explore Docling's page structure
"""

from docling.document_converter import DocumentConverter
from pathlib import Path

# Find a sample PDF
docs_dir = Path("docs")
pdf_files = list(docs_dir.glob("*.pdf"))

if pdf_files:
    test_pdf = pdf_files[0]
    print(f"Testing with: {test_pdf}")

    # Initialize Docling
    converter = DocumentConverter()

    # Convert document
    result = converter.convert(str(test_pdf))

    # Explore the result structure
    print(f"\n=== Document Structure ===")
    print(f"Type of result: {type(result)}")
    print(f"Type of document: {type(result.document)}")

    # Check if pages exist
    if hasattr(result.document, 'pages'):
        print(f"\n✓ document.pages exists!")
        print(f"Type: {type(result.document.pages)}")
        print(f"Number of pages: {len(result.document.pages)}")

        # Iterate through pages
        for page_idx, page in enumerate(result.document.pages):
            print(f"\n--- Page {page_idx} ---")
            print(f"Page type: {type(page)}")

            # Check attributes
            if hasattr(page, 'page_no'):
                print(f"  page_no: {page.page_no}")
            if hasattr(page, 'size'):
                print(f"  size: {page.size}")

            # Try to export page text
            try:
                page_text = page.export_to_markdown()
                print(f"  Text length: {len(page_text)} chars")
                print(f"  Preview: {page_text[:100]}...")
            except:
                try:
                    page_text = page.export_to_text()
                    print(f"  Text length: {len(page_text)} chars")
                    print(f"  Preview: {page_text[:100]}...")
                except:
                    print(f"  Could not export page text directly")

            # Show first 2 pages only
            if page_idx >= 1:
                print(f"\n... ({len(result.document.pages)} total pages)")
                break
    else:
        print("\n✗ document.pages does not exist")
        print(f"Available attributes: {dir(result.document)}")

else:
    print("No PDF files found in docs/ directory")
