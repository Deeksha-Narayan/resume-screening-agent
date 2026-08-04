"""
parser.py

Reads resumes from disk in whatever format they arrive in (PDF, DOCX, or
plain text) and returns clean, normalized text. This is the only module
that touches the filesystem for resume content, so if a new file format
needs support later, this is the one place to change.
"""

from __future__ import annotations

import re
from pathlib import Path

import docx
import pdfplumber

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class UnsupportedFileTypeError(Exception):
    pass


def extract_text_from_pdf(path: Path) -> str:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            chunks.append(page_text)
    return "\n".join(chunks)


def extract_text_from_docx(path: Path) -> str:
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    # also pull text out of any tables (some resumes use table layouts)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    return "\n".join(parts)


def extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def clean_text(text: str) -> str:
    """Collapse excess whitespace while preserving line breaks (useful for
    section-based extraction later)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_resume_file(path: Path) -> str:
    """Dispatch to the right extractor based on file extension and return
    cleaned text."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        raw = extract_text_from_pdf(path)
    elif ext == ".docx":
        raw = extract_text_from_docx(path)
    elif ext == ".txt":
        raw = extract_text_from_txt(path)
    else:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}' for {path.name}. "
            f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    return clean_text(raw)


def list_resume_files(directory: Path) -> list[Path]:
    directory = Path(directory)
    files = [
        p for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files
