""" Features Extractor is used to for audio pre-processing"""
from transformers import FeatureExtractionMixin


class PantaFeatureExtractor(FeatureExtractionMixin):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


if __name__ == '__main__':
    model = "openai/whisper-large-v3"
    feature_extractor = PantaFeatureExtractor.from_pretrained(model)
    print(feature_extractor)