"""Gradio app: upload a PDF, ask questions, get answers with page numbers.

Run locally:      python app.py
Hugging Face:     create a Gradio Space and upload app.py, requirements.txt and src/
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr

from docqa.answer import Generator, build_messages, cited_pages
from docqa.ingest import chunk_pages, read_pdf
from docqa.retrieve import VectorIndex, sentence_transformer_embedder

embed = sentence_transformer_embedder()
# On a machine without a GPU, set DOCQA_MODEL=Qwen/Qwen2.5-0.5B-Instruct for faster (simpler) answers.
generate = Generator(os.environ.get("DOCQA_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))


def load_pdf(file, state):
    if file is None:
        return "Upload a PDF to start.", None
    pages = read_pdf(file)
    if not pages:
        return "I couldn't read any text from this PDF (it might be scanned images).", None
    index = VectorIndex(chunk_pages(pages), embed)
    return f"Ready: {len(pages)} pages, {len(index.chunks)} chunks. Ask away.", index


def ask(question, history, index):
    if index is None:
        return history + [{"role": "user", "content": question},
                          {"role": "assistant", "content": "Please upload a PDF first."}], ""
    hits = index.search(question, k=4)
    answer = generate(build_messages(question, hits))
    pages = cited_pages(answer, hits)
    if pages:
        answer += "\n\nSource pages: " + ", ".join(str(p) for p in pages)
    return history + [{"role": "user", "content": question}, {"role": "assistant", "content": answer}], ""


with gr.Blocks(title="Chat with your documents") as demo:
    gr.Markdown("## Chat with your documents\nUpload a PDF and ask questions. Answers come only from the document and show the pages they're based on.")
    index_state = gr.State(None)
    with gr.Row():
        pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
        status = gr.Textbox(label="Status", interactive=False)
    chat = gr.Chatbot(type="messages", height=420)
    question = gr.Textbox(label="Your question", placeholder="What is the main conclusion?")
    pdf.change(load_pdf, [pdf, index_state], [status, index_state])
    question.submit(ask, [question, chat, index_state], [chat, question])

if __name__ == "__main__":
    demo.launch()
