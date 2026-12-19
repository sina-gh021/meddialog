# MedDialog: from conversation to draft note

I started MedDialog to see if a recorded conversation could be turned into a structured draft note using models running on my own machine. The app keeps the transcript and the draft side by side so you can check what the model wrote against the source.

**Research and portfolio demo.** It is not a diagnosis tool, a clinical records system, or a clinically validated service. Test it with synthetic audio. Do not expose it to the public internet or use it for patient care.

## How it works

1. Record or upload a short English conversation in Gradio.
2. FFmpeg decodes it to mono audio and Whisper produces a transcript.
3. The app sends the transcript to a self-hosted Ollama instance. Gemma returns a JSON draft with sections for the complaint, history, examination, and any assessment or plan explicitly stated in the conversation.
4. The app validates the JSON and presents the draft next to the transcript. Empty sections are skipped.

This is transcription followed by structured generation, not RAG. Validation checks the shape of the result, not whether each statement is true. Whisper can mishear names, numbers, and negations, and the language model can omit details or invent them. The draft always needs human review.

## Run it locally

Install Python 3.12, FFmpeg on PATH, and [Ollama](https://ollama.com/). Make sure Ollama is running, then:

~~~text
ollama pull gemma3:4b
python -m venv .venv
~~~

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell. Then:

~~~text
python -m pip install -r requirements.txt
python app.py
~~~

Open **http://127.0.0.1:7860**. Whisper downloads its base checkpoint on the first valid recording. The default Gemma model is a downloaded baseline. To run against the original fine-tuned build, create or import it into your own Ollama installation and set `OLLAMA_MODEL=m-gemma:latest` (PowerShell: `$env:OLLAMA_MODEL = "m-gemma:latest"`). The original weights are not distributed here. If the default model is too large for your machine, pull gemma3:1b and set OLLAMA_MODEL to that tag instead; the generated drafts may differ.

For a quick manual check, record a fictional exchange: “Clinician: What brings you in today? Patient: I’ve been feeling tired since last week.” The draft should record what was said without inventing an examination, diagnosis or plan.

## Run with Docker Compose

~~~sh
docker compose up -d ollama
docker compose exec ollama ollama pull gemma3:4b
docker compose up --build meddialog
~~~

Compose publishes the UI on loopback only and does not publish Ollama's port. The app container runs as a non-root user. Model caches persist in separate volumes; the app's audio cache uses temporary memory within the container. The container is a local deployment target, not a hosted service. The health check verifies that the UI responds, not that the requested model has been loaded. Allow a few gigabytes of free disk for images and model downloads. CPU inference can be slow.

| Environment variable | Default | What it changes |
| --- | --- | --- |
| `WHISPER_MODEL` | `base` | Whisper checkpoint |
| `WHISPER_DEVICE` | `cpu` | Local device for Whisper |
| `OLLAMA_MODEL` | `gemma3:4b` | Installed Ollama model name |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Trusted self-hosted endpoint; Compose uses the internal service |

## Test and review

~~~sh
python -m unittest -v
~~~

The end-to-end smoke test uploads a synthetic WAV through Gradio, decodes it with FFmpeg, sends a test transcript through a local stand-in for Ollama, validates the structured response, and checks the displayed result. The smaller tests cover invalid inputs, invalid JSON schema responses and model timeouts. These tests do not measure clinical accuracy.

The app has no database and does not intentionally log note text. Gradio temporarily caches audio uploads and periodically removes old cache files; it does not delete them immediately. Keep Ollama local, do not enable share links, and use only synthetic or properly authorised audio. The default upload limit is 25 MiB and five minutes. This repository contains the app and tests only, not the original dialogues, generated reports, working notebooks, model weights or adapter.

The original project also includes offline data preparation and a Gemma 3n LoRA research workflow. Those local experiments are separate from this release and are not needed to run the app.
