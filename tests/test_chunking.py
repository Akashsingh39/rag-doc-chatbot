import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "rag"))
from chunking import chunk_text  # noqa: E402


def test_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_single_chunk():
    assert chunk_text("Hello world.", 800, 100) == ["Hello world."]


def test_chunks_respect_size_bound():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    size, overlap = 400, 80
    chunks = chunk_text(text, size, overlap)
    assert len(chunks) > 1
    assert all(len(c) <= size + overlap + 2 for c in chunks)


def test_overlap_carries_context():
    text = "\n\n".join(f"Section {i} " + "alpha " * 50 for i in range(6))
    chunks = chunk_text(text, 400, 100)
    assert len(chunks) > 1
    tail_word = chunks[0].split()[-1]
    assert tail_word in chunks[1][:150]


def test_giant_sentence_is_hard_split():
    chunks = chunk_text("x" * 2500, 500, 50)
    assert len(chunks) >= 5


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("abc", 100, 100)
    with pytest.raises(ValueError):
        chunk_text("abc", 0, 0)
