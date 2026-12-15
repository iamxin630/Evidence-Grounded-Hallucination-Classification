"""PDF parsing utilities for HW3: Hallucination Type Classification.

Usage:
    from parse import parse_paper
    chunks = parse_paper("paper_5087", split="train")
"""

import os
import re
import json

import fitz  # PyMuPDF

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "parsed")

CHUNK_SIZE = 500   # target characters per chunk
MIN_PARA_LEN = 30  # ignore very short paragraphs / headers


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove only problematic invisible/control characters.
    
    Keep all visible Unicode (letters, symbols, math). Only remove:
    - Null bytes and control characters (except \n, \t, \r)
    - Excessive whitespace
    
    This preserves mathematical notation, Greek letters, etc.
    """
    # Remove null bytes and dangerous control chars (except whitespace)
    cleaned = []
    for char in text:
        code = ord(char)
        # Remove: null, SEL, bel, backspace, FF, others (except tab, newline, CR)
        if code == 0 or (1 <= code <= 8) or (11 <= code <= 12) or (14 <= code <= 31) or code == 127:
            continue  # Skip control characters
        cleaned.append(char)
    
    result = ''.join(cleaned)
    
    # Normalise excessive whitespace but keep intentional line breaks
    result = re.sub(r'[ \t]+', ' ', result)  # Multiple spaces -> single
    result = re.sub(r'\n\s*\n\s*\n+', '\n\n', result)  # Multiple blank lines -> double
    
    return result


def extract_text(pdf_path: str) -> str:
    """Extract all text from a PDF using PyMuPDF and clean it."""
    try:
        doc = fitz.open(pdf_path)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        text = "\n".join(pages)
        return clean_text(text)  # Clean special characters
    except Exception as exc:
        print(f"[parse] Warning: could not parse {pdf_path}: {exc}")
        return ""


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = 100) -> list[str]:
    """Split extracted text into manageable chunks with overlap to prevent info loss.

    Strategy:
    1. Normalise whitespace.
    2. Split on blank lines (paragraph boundaries).
    3. Accumulate paragraphs into chunks of ≤ chunk_size characters.
    4. If a single paragraph exceeds chunk_size, split it at sentence boundaries.
    5. Add overlap between chunks to prevent critical info being cut between chunks.
    
    Args:
        text: Input text to chunk
        chunk_size: Target chunk size in characters
        overlap: Number of characters to overlap between consecutive chunks (prevents info loss)
    """
    # Normalise
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if len(p) >= MIN_PARA_LEN]

    chunks: list[str] = []
    current = ""

    def flush(buf: str) -> None:
        buf = buf.strip()
        if buf:
            chunks.append(buf)

    def split_long_para(para: str) -> list[str]:
        """Split a paragraph longer than chunk_size at sentence boundaries."""
        sentences = re.split(r"(?<=[.!?])\s+", para)
        sub_chunks: list[str] = []
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) + 1 <= chunk_size:
                buf = (buf + " " + sent).strip() if buf else sent
            else:
                flush(buf)
                if sub_chunks or chunks:
                    sub_chunks.append(buf.strip()) if buf.strip() else None
                buf = sent[:chunk_size]  # hard truncate runaway sentence
        if buf:
            sub_chunks.append(buf.strip())
        return sub_chunks

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = (current + "\n" + para).strip() if current else para
        else:
            flush(current)
            current = ""
            if len(para) > chunk_size:
                for sc in split_long_para(para):
                    flush(sc)
            else:
                current = para

    flush(current)
    
    # Add overlap between consecutive chunks to prevent information loss
    if overlap > 0 and len(chunks) > 1:
        overlapped_chunks: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i-1]
            curr_chunk = chunks[i]
            # Extract last `overlap` chars from previous chunk
            overlap_text = prev_chunk[-overlap:] if len(prev_chunk) >= overlap else prev_chunk
            # Prepend overlap to current chunk
            combined = overlap_text + " " + curr_chunk
            overlapped_chunks.append(combined)
        return overlapped_chunks
    
    return chunks


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------

def _cache_path(paper_id: str, split: str, cache_dir: str) -> str:
    return os.path.join(cache_dir, split, f"{paper_id}.json")


def _pdf_path(paper_id: str, split: str, data_dir: str) -> str:
    return os.path.join(data_dir, "paper_evidence", split, f"{paper_id}.pdf")


def parse_paper(
    paper_id: str,
    split: str,
    data_dir: str = DATA_DIR,
    cache_dir: str = CACHE_DIR,
) -> list[str]:
    """Return text chunks for *paper_id* (results are cached to disk).

    Args:
        paper_id: e.g. "paper_5087"
        split:    "train", "dev", or "test"
        data_dir: root data directory
        cache_dir: directory where JSON caches are stored
    """
    cp = _cache_path(paper_id, split, cache_dir)

    if os.path.exists(cp):
        with open(cp, "r", encoding="utf-8") as fh:
            return json.load(fh)

    pdf = _pdf_path(paper_id, split, data_dir)
    if not os.path.exists(pdf):
        return []

    text = extract_text(pdf)
    result = chunk_text(text)

    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False)

    return result


def find_split(paper_id: str, data_dir: str = DATA_DIR) -> str | None:
    """Return the split folder that contains *paper_id*'s PDF, or None."""
    for split in ("test", "train", "dev"):
        if os.path.exists(_pdf_path(paper_id, split, data_dir)):
            return split
    return None


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    pid = sys.argv[1] if len(sys.argv) > 1 else "paper_5087"
    sp = sys.argv[2] if len(sys.argv) > 2 else "train"
    cks = parse_paper(pid, sp)
    print(f"paper_id={pid}, split={sp}, chunks={len(cks)}")
    for i, c in enumerate(cks[:3]):
        print(f"\n--- chunk {i} ({len(c)} chars) ---\n{c[:300]}")
