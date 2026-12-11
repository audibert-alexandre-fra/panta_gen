""" Text question: the model answers (text), then gives the pictos and the speech of its answer.

Usage (from the repo root): uv run python examples/question_text.py
"""
from common import run
from panta_gen.data_processing.collate_infer import TextToAllInferInstruct

run(TextToAllInferInstruct, {"text_input": "Pourquoi il faut se brosser les dents ?"}, name="question_text")
