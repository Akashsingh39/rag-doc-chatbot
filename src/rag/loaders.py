"""Load documents and return text blocks with metadata (source file + page)."""
from pathlib import Path
from typing import Dict, List, Tuple

Block = Tuple[str, Dict]

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def load_file(path: str) -> List[Block]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED)}")
    if ext == ".pdf":
        return _load_pdf(p)
    if ext == ".docx":
        return _load_docx(p)
    return _load_text(p)


def _load_pdf(p: Path) -> List[Block]:
    from pypdf import PdfReader

    reader = PdfReader(str(p))
    blocks = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append((text, {"source": p.name, "page": i}))
    return blocks


def _load_docx(p: Path) -> List[Block]:
    from docx import Document

    doc = Document(str(p))
    text = "\n\n".join(par.text for par in doc.paragraphs if par.text.strip())
    return [(text, {"source": p.name, "page": 0})] if text else []


def _load_text(p: Path) -> List[Block]:
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, {"source": p.name, "page": 0})] if text else []
