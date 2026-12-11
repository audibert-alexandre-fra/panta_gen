""" Speech question: the model answers (text), then gives the pictos and the speech of its answer.

Usage (from the repo root): uv run python examples/question_speech.py
"""
from common import EXAMPLE_SPEECH, run
from panta_gen.data_processing.collate_infer import SpeechToAllInferInstruct

run(SpeechToAllInferInstruct, {"speech_path_input": EXAMPLE_SPEECH}, name="question_speech")
