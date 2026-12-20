import argparse  # Parses command-line arguments (such as --pdf)
import hashlib  # Computes SHA-256 hashes to generate deterministic vector IDs
from pathlib import Path  # Object-oriented filesystem path handling
import pymupdf as fitz  # PyMuPDF library for reading PDF files and extracting page text
from app.knowledge import ensure_index, embed  # Pinecone index helper and text embedding function


def chunks(text, size=1100, overlap=180):  # Splits text into overlapping character windows
    text = ' '.join(text.split())  # Normalize whitespace (collapse newlines, tabs, and extra spaces)
    step = size-overlap  # Distance between the start of consecutive chunks
    return [text[i:i+size] for i in range(0,len(text),step) if len(text[i:i+size]) > 80]  # Keep chunks longer than 80 chars


def main():
    parser = argparse.ArgumentParser()  # Create CLI argument parser
    parser.add_argument('--pdf', default='data/medical_book.pdf')  # Optional path to input PDF
    args = parser.parse_args()  # Read parsed CLI arguments
    pdf = Path(args.pdf)  # Convert path string to Path object
    if not pdf.exists():  # Stop early if the target PDF does not exist
        raise SystemExit(f'PDF not found: {pdf}')
    index = ensure_index()  # Ensure the Pinecone index exists and return its handle
    with fitz.open(pdf) as doc:  # Open the PDF document safely with context management
        batch = []  # Accumulates (id, text, metadata) tuples before upserting
        for page_number, page in enumerate(doc, start=1):  # Iterate 1-indexed through PDF pages
            for part, content in enumerate(chunks(page.get_text()), start=1):  # Extract and chunk text on the page
                key = hashlib.sha256(f'{pdf.name}:{page_number}:{part}:{content}'.encode()).hexdigest()  # Unique ID for deduplication/re-runs
                batch.append((key,content,{'page':page_number,'text':content,'file':pdf.name}))  # Queue chunk + metadata
                if len(batch) >= 50:  # Flush batch to Pinecone every 50 chunks
                    vectors = embed([b[1] for b in batch])  # Embed all chunk texts in the batch
                    index.upsert(vectors=[{'id':b[0],'values':v,'metadata':b[2]} for b,v in zip(batch,vectors)])  # Upload vectors + metadata
                    batch=[]  # Clear batch after successful upsert
            if page_number % 50 == 0:  # Log progress every 50 pages
                print(f'Indexed pages: {page_number}/{len(doc)}',flush=True)
        if batch:  # Upsert any remaining chunks that didn't fill a 50-item batch
            vectors=embed([b[1] for b in batch])  # Embed remaining chunk texts
            index.upsert(vectors=[{'id':b[0],'values':v,'metadata':b[2]} for b,v in zip(batch,vectors)])  # Upload final batch
    print('Ingestion complete')  # Confirm ingestion finished
if __name__ == '__main__': main()  # Run main() only when executed as a script