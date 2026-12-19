"""Launch the local MedDialog interface."""

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

from pipeline import MAX_BYTES, NotePipeline, OllamaDrafter, PipelineError, WhisperTranscriber


def create_app(pipeline=None):
    if pipeline is None:
        pipeline = NotePipeline(
            WhisperTranscriber(os.getenv("WHISPER_MODEL", "base")),
            OllamaDrafter(os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"),
                          os.getenv("OLLAMA_MODEL", "gemma3:4b")),
        )
    with gr.Blocks(title="MedDialog", analytics_enabled=False,
                   delete_cache=(60, 600)) as app:
        gr.Markdown(
            "# MedDialog\n"
            "Turn a recorded conversation into a transcript and a draft note. "
            "Use synthetic or appropriately authorised audio only. "
            "This is a research demo, not a clinical tool. Verify the draft against the recording."
        )
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload")
        submit = gr.Button("Generate draft", variant="primary")
        with gr.Row():
            transcript = gr.Textbox(label="Whisper transcript", lines=12, interactive=False)
            note = gr.Textbox(label="Draft note · review required", lines=12, interactive=False)
        status = gr.Textbox(label="Status", interactive=False)

        def generate(path):
            try:
                words, draft = pipeline(path)
                return words, draft, "Draft ready for review."
            except PipelineError as exc:
                return "", "", str(exc)

        submit.click(generate, inputs=audio, outputs=[transcript, note, status],
                     api_name="generate_note", concurrency_limit=1)
    return app.queue(max_size=4)


if __name__ == "__main__":
    create_app().launch(
        server_name="0.0.0.0" if os.getenv("MEDDIALOG_CONTAINER") == "1" else "127.0.0.1",
        server_port=7860, share=False, show_error=False, max_file_size=MAX_BYTES,
        enable_monitoring=False,
    )
