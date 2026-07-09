import atexit
import os

import gradio as gr
from dotenv import load_dotenv

from ingest_data import get_client, ingest_pdf
from rag_system import ask

load_dotenv()

client = get_client()
atexit.register(client.close)


def _filename(f):
    return os.path.basename(f.name if hasattr(f, "name") else f)


def handle_upload(files):
    if not files:
        return "No files uploaded."
    logs = []
    for f in files:
        path = f.name if hasattr(f, "name") else f
        try:
            n = ingest_pdf(client, path)
            logs.append(f"✅ {_filename(f)}: {n} chunks indexed")
        except Exception as e:
            logs.append(f"❌ {_filename(f)}: {e}")
    return "\n".join(logs)


def handle_question(question, history):
    if not question.strip():
        return history, ""

    try:
        answer, sources = ask(client, question)
    except Exception as e:
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"Something went wrong: {e}"},
        ]
        return history, ""

    if sources:
        source_lines = "\n".join(
            f"- {s['source']} (page {s['page']})" for s in sources
        )
        reply = f"{answer}\n\n**Sources:**\n{source_lines}"
    else:
        reply = answer

    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
    return history, ""


with gr.Blocks(title="PDF RAG") as demo:
    gr.Markdown("# 📄 PDF RAG\nUpload PDFs, then ask questions about them.")

    with gr.Tab("Upload"):
        file_input = gr.File(file_count="multiple", file_types=[".pdf"], label="PDFs")
        upload_btn = gr.Button("Ingest")
        upload_status = gr.Textbox(label="Status", lines=6)
        upload_btn.click(handle_upload, inputs=file_input, outputs=upload_status)

    with gr.Tab("Ask"):
        chatbot = gr.Chatbot(label="Q&A", height=450)
        question_box = gr.Textbox(label="Your question", placeholder="Ask something about your PDFs...")
        ask_btn = gr.Button("Ask")
        ask_btn.click(handle_question, inputs=[question_box, chatbot], outputs=[chatbot, question_box])
        question_box.submit(handle_question, inputs=[question_box, chatbot], outputs=[chatbot, question_box])

if __name__ == "__main__":
    demo.launch()