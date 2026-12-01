"""Build the prompt from retrieved chunks and let an open LLM answer with page citations."""

import re

from docqa.ingest import Chunk

SYSTEM = (
    "You answer questions about a document using only the numbered sources below. "
    "After each claim, cite the source like [1] or [2]. "
    "If the sources don't contain the answer, say you couldn't find it in the document. Keep it short."
)


def build_messages(question: str, hits: list[tuple[Chunk, float]]) -> list[dict]:
    sources = "\n\n".join(f"[{i}] (page {c.page}) {c.text}" for i, (c, _) in enumerate(hits, start=1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
    ]


def cited_pages(answer: str, hits: list[tuple[Chunk, float]]) -> list[int]:
    """Map [n] citations in the answer back to page numbers; ignore citations that don't exist."""
    pages = []
    for n in re.findall(r"\[(\d+)\]", answer):
        i = int(n) - 1
        if 0 <= i < len(hits) and hits[i][0].page not in pages:
            pages.append(hits[i][0].page)
    return pages


_NOT_FOUND = re.compile(r"(could ?n[o']t find|not (?:found|mentioned|in the (?:document|text|sources))|no information)", re.I)


def source_line(answer: str, hits: list[tuple[Chunk, float]]) -> str:
    """The line shown under every answer.

    Small models often ignore the instruction to cite [1], [2]. When that happens we
    still show the pages of the passages the answer was generated from, and say so,
    instead of showing nothing. A "couldn't find it" answer gets no pages.
    """
    if _NOT_FOUND.search(answer):
        return ""
    pages = cited_pages(answer, hits)
    if pages:
        return "Source pages: " + ", ".join(map(str, pages))
    retrieved = sorted({c.page for c, _ in hits})
    return "Based on passages from pages: " + ", ".join(map(str, retrieved))


class Generator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline(
            "text-generation", model=model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def __call__(self, messages: list[dict], max_new_tokens: int = 300) -> str:
        out = self.pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()
