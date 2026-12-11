""" Picto transcription: pictograms -> their sentence (text), then the pictos and the speech of this sentence.

Usage (from the repo root): uv run python examples/transcribe_picto.py
"""
from common import EXAMPLE_PICTOS, run
from panta_gen.data_processing.collate_infer import PictoToAllInferTranscribe

run(PictoToAllInferTranscribe, {"pictos_path_input": EXAMPLE_PICTOS}, name="transcribe_picto")
