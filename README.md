# Chat with Your Documents

[![tests](https://github.com/abdelatifel/chat-with-docs/actions/workflows/tests.yml/badge.svg)](https://github.com/abdelatifel/chat-with-docs/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdelatifel/chat-with-docs/blob/main/notebooks/colab_run.ipynb)

Upload a PDF, ask it questions, and get answers that tell you which page they came from.

I built this because I kept skimming long PDFs (papers, lecture notes, contracts) looking for one detail. A normal chatbot would happily make something up. This one is only allowed to answer from the document, and it has to cite the page, so you can check.

Everything runs on open-source models. No API keys, and your document never leaves the machine the app runs on.

## Demo

I tested it on the [NIST AI Risk Management Framework](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf) (48 pages, a public US government document) with the default Qwen2.5-1.5B model, running on a plain CPU:

![Demo screenshot](docs/demo.png)

| Question | Answer | Pages shown | Time |
|---|---|---|---|
| What are the four functions of the AI RMF Core? | GOVERN, MAP, MEASURE, and MANAGE | 8, 25, 38 | 31 s |
| What characteristics make an AI system trustworthy? | All 7 characteristics, correctly listed | 5, 7, 17 | 33 s |
| Who won the 2018 FIFA World Cup? | "I could not find this information in the given text." | none | 28 s |

All three answers are correct, and the third one shows the most important behaviour: when the answer isn't in the document, it says so instead of making something up.

Two honest observations:

- **The small model ignores the citation instruction.** It's asked to cite sources as [1], [2] but doesn't. So when there are no citations, the app falls back to listing the pages of the passages the answer was generated from ("Based on passages from pages ...").
- **Not every listed page holds the answer.** I checked against the PDF: pages 8 and 25 do contain all four functions, and page 17 lists the trustworthiness traits, but pages 38, 5 and 7 are only loosely related passages that the search also pulled in. A reranking step would make this tighter (see below).

## How it works

This is retrieval-augmented generation (RAG), kept deliberately small so every step is easy to follow:

```
PDF ──► text per page ──► chunks of ~180 words ──► embeddings
                                                       │
question ──► embedding ──► 4 most similar chunks ◄─────┘
                                │
                     prompt with numbered sources
                                │
                     Qwen2.5-1.5B-Instruct ──► answer with [1], [2] ──► page numbers
```

A few choices I made on purpose:

- **Chunks never cross a page boundary**, so each citation points to exactly one page. Neighbouring chunks overlap by 40 words, so a sentence that falls on a cut isn't lost.
- **No vector database.** One PDF is a few hundred chunks, and a single matrix multiplication finds the nearest ones instantly. Swapping in FAISS later would only change one function.
- **The model is asked to cite sources like [1].** I map those numbers back to pages myself instead of trusting the model to write page numbers, and citations to sources that don't exist are ignored. If it doesn't cite at all, the app shows the pages of the retrieved passages instead.
- **It's allowed to say "I couldn't find it."** The prompt tells it to say so instead of guessing.

## Run it

**On Colab (free GPU):** click the badge above and run all cells. You get a public link you can open on your phone.

**Locally:**

```bash
git clone https://github.com/abdelatifel/chat-with-docs.git
cd chat-with-docs
pip install -r requirements.txt
python app.py               # opens on http://127.0.0.1:7860
```

It also runs on CPU, just slower.

**On Hugging Face Spaces:** create a new Gradio Space and upload `app.py`, `requirements.txt` and the `src/` folder. A free CPU Space is enough for testing.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover chunking (overlap, page numbers, edge cases), retrieval (with a tiny fake embedding model, so no downloads) and citation-to-page mapping.

## Files

```
app.py                 Gradio interface
src/docqa/ingest.py    PDF → page text → overlapping chunks
src/docqa/retrieve.py  embeddings + cosine-similarity search
src/docqa/answer.py    prompt building, LLM call, citation parsing
notebooks/colab_run.ipynb
tests/
```

## What I'd add next

- A small evaluation set of questions with known answers, to measure retrieval hit rate and answer correctness instead of eyeballing them
- Support for scanned PDFs (OCR)
- Reranking the retrieved chunks with a cross-encoder
