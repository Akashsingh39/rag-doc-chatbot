"""Paragraph-aware text chunking with overlap."""
import re
from typing import List


def _split_long(paragraph: str, size: int) -> List[str]:
    """Split an oversized paragraph on sentence boundaries, hard-splitting as a last resort."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    out, current = [], ""
    for s in sentences:
        while len(s) > size:  # a single giant "sentence"
            if current:
                out.append(current)
                current = ""
            out.append(s[:size])
            s = s[size:]
        if not current:
            current = s
        elif len(current) + 1 + len(s) <= size:
            current += " " + s
        else:
            out.append(current)
            current = s
    if current:
        out.append(current)
    return out


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Pack paragraphs into chunks of about `chunk_size` characters.

    Each new chunk starts with the tail (~`overlap` chars) of the previous one
    so ideas that straddle a boundary are still retrievable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: List[str] = []
    for p in paragraphs:
        pieces.extend([p] if len(p) <= chunk_size else _split_long(p, chunk_size))

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 2 + len(piece) <= chunk_size:
            current += "\n\n" + piece
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1:]  # start on a word boundary
            current = f"{tail}\n\n{piece}" if tail else piece
    if current:
        chunks.append(current)
    return chunks
