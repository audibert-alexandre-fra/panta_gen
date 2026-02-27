import os
from pathlib import Path
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

from panta_gen.data_processing.utils import audio_preprocess


path_to_data = Path(__file__).resolve().parent.parent.parent.parent / "audio"

feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
all_similarity = []
for file_name in os.listdir(str(path_to_data)):
    path_ground_true = os.path.join(path_to_data, "ref.mp3")
    path_generated = os.path.join(path_to_data, file_name)
    ground_true = audio_preprocess(path_ground_true, sample_rate_expected=16000)
    generated = audio_preprocess(path_generated, sample_rate_expected=16000)
    inputs = feature_extractor([ground_true, generated], sampling_rate=16000, return_tensors="pt", padding=True)
    embeddings = model(**inputs).embeddings
    embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    sim = torch.cosine_similarity(embeddings[0:1].detach().cpu(), embeddings[1:2].detach().cpu())
    print(sim, file_name)