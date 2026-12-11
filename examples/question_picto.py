""" Picto question: the model answers (text), then gives the pictos and the speech of its answer.

Usage (from the repo root): uv run python examples/question_picto.py
"""
from common import EXAMPLE_PICTOS, run
from panta_gen.data_processing.collate_infer import PictoToAllInferInstruct

run(PictoToAllInferInstruct, {"pictos_path_input": EXAMPLE_PICTOS}, name="question_picto")
