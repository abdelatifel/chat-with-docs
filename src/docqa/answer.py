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
