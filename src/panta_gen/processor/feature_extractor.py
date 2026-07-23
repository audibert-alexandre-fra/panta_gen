""" Features Extractor is used to for audio pre-processing"""
from transformers import FeatureExtractionMixin


class PantaFeatureExtractor(FeatureExtractionMixin):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


