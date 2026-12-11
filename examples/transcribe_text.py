""" Text transcription: a sentence -> its pictos and its speech (the text is copied, not generated).

Usage (from the repo root): uv run python examples/transcribe_text.py
"""
from common import run
from panta_gen.data_processing.collate_infer import Text2AllInferTranscribe

run(Text2AllInferTranscribe, {"text_input": "Je voudrais boire un verre d'eau."}, name="transcribe_text")
