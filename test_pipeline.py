"""The default tests use synthetic inputs and a local stand-in for Ollama."""

import json
import shutil
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from gradio_client import Client, handle_file

from app import create_app
from pipeline import DraftNote, NotePipeline, OllamaDrafter, PipelineError, decode_audio

TRANSCRIPT = "Patient: I came in to discuss the tiredness I mentioned last week."
DRAFT = {field: [] for field in DraftNote.model_fields}
DRAFT["presenting_complaint"] = ["The patient reports tiredness."]


class StubOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received = (self.path, data)
        result = json.dumps({"response": json.dumps(DRAFT)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def log_message(self, *_):
        pass


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the audio test")
class TestEndToEnd(unittest.TestCase):
    def test_upload_decode_generate_and_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic-tone.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x01\x04\xff\xfb" * 8_000)

            def fake_whisper(upload):
                self.assertEqual(len(decode_audio(upload)), 16_000)
                return TRANSCRIPT

            with ThreadingHTTPServer(("127.0.0.1", 0), StubOllama) as ollama:
                worker = threading.Thread(target=ollama.serve_forever, daemon=True)
                worker.start()
                try:
                    pipeline = NotePipeline(
                        fake_whisper, OllamaDrafter(f"http://127.0.0.1:{ollama.server_port}", "test")
                    )
                    app = create_app(pipeline)
                    try:
                        _, url, _ = app.launch(server_name="127.0.0.1", prevent_thread_lock=True,
                                               quiet=True, show_error=False)
                        output = Client(url, verbose=False).predict(handle_file(str(path)),
                                                                   api_name="/generate_note")
                        self.assertEqual(output[0], TRANSCRIPT)
                        self.assertIn("The patient reports tiredness.", output[1])
                        self.assertNotIn("Stated plan", output[1])
                        self.assertEqual(output[2], "Draft ready for review.")
                        endpoint, payload = ollama.received
                        self.assertEqual(endpoint, "/api/generate")
                        self.assertEqual(json.loads(payload["prompt"]), {"transcript": TRANSCRIPT})
                        self.assertFalse(payload["stream"])
                        self.assertEqual(payload["format"]["additionalProperties"], False)
                    finally:
                        app.close()
                finally:
                    ollama.shutdown()
                    worker.join()


class TestPipeline(unittest.TestCase):
    def test_empty_audio_does_not_call_models(self):
        transcribe, draft = Mock(), Mock()
        with self.assertRaisesRegex(PipelineError, "upload"):
            NotePipeline(transcribe, draft)(None)
        transcribe.assert_not_called()
        draft.assert_not_called()

    def test_empty_transcript_does_not_call_ollama(self):
        draft = Mock()
        with self.assertRaisesRegex(PipelineError, "no|speech"):
            NotePipeline(lambda path: "  ", draft)("sample.wav")
        draft.assert_not_called()

    def test_invalid_model_output_is_rejected(self):
        with patch("requests.Session.post") as post:
            post.return_value.ok = True
            post.return_value.is_redirect = False
            post.return_value.json.return_value = {"response": '{"stated_plan":[123]}'}
            with self.assertRaisesRegex(PipelineError, "invalid structured output"):
                OllamaDrafter("http://127.0.0.1:11434", "test")(TRANSCRIPT)

    def test_timeout_is_a_friendly_error(self):
        with patch("requests.Session.post", side_effect=requests.Timeout):
            with self.assertRaisesRegex(PipelineError, "took too long"):
                OllamaDrafter("http://127.0.0.1:11434", "test")(TRANSCRIPT)

    def test_unexpected_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            DraftNote.model_validate({**DRAFT, "medical_advice": ["Unexpected field"]})

    def test_unsupported_file_type(self):
        with self.assertRaisesRegex(PipelineError, "Choose a WAV"):
            decode_audio("example.txt")


if __name__ == "__main__":
    unittest.main()
