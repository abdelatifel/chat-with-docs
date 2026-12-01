"""Turn a PDF into overlapping text chunks that remember which page they came from."""

import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    page: int  # 1-based, as a person would count


def read_pdf(path) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_pages(pages: list[tuple[int, str]], size: int = 180, overlap: int = 40) -> list[Chunk]:
    """Split each page into windows of `size` words that overlap by `overlap` words.

    Chunks never cross a page boundary, so every answer can point to exactly one page.
    The overlap keeps a sentence that falls on a cut from being lost.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    step = size - overlap
    for page, text in pages:
        words = text.split()
        for start in range(0, max(len(words) - overlap, 1), step):
            piece = " ".join(words[start:start + size])
            if piece:
                chunks.append(Chunk(piece, page))
    return chunks
