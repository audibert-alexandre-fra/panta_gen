""" Speech transcription: audio -> its transcription (text), then the pictos and the speech of this text.

Usage (from the repo root): uv run python examples/transcribe_speech.py
"""
from common import EXAMPLE_SPEECH, run
from panta_gen.data_processing.collate_infer import SpeechToAllInferTranscribe

run(SpeechToAllInferTranscribe, {"speech_path_input": EXAMPLE_SPEECH}, name="transcribe_speech")
