import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer, Text2PictoInstruct, Text2SpeechInstruct, Text2SpeechInstructInferenceGenerate, Text2SpeechInstructInferenceNoGenerate, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.evaluation.metrics import eval_audio_generation, evaluate_picto_generation, evaluate_text_generation
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.evaluation.utils import build_model, build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import soundfile as sf




if __name__ == '__main__':
    sentence = "Pantagruel est un super projet composé de Alexandre, François, Benoît, Lorraine et Didier ."
    name_config = "config_picto_instruct.yaml"
    checkpoint_name = "text_to_speech_ft_1e4"
    device = get_available_device()
    checkpoint_path = (
        Path(__file__).resolve().parent.parent
        / "training"
        / "checkpoints"
        / f"{checkpoint_name}"
    )
    config = read_config(
        Path(__file__).resolve().parent.parent
        / "config"
        / f"{name_config}"
    )
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )

    model = build_model_instruct(
        checkpoints_path=checkpoint_path,
    )
    model.to(device)
    collate = Text2SpeechInstructInferenceNoGenerate(processor)
    data = collate([{"text": sentence}])[0]
    print(data)
    model.eval()
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    print(data)
    global_tokens = SPEAKER_TOKENS.to(device).reshape(1, -1)
    output = model.generate(
        **data,
        processor=processor,
        output_picto=False,
        output_speech=True,
        global_tokens=global_tokens,
        max_length_audio=1500,
        max_length_text=70,
    )
    processor.decode_audio(
        global_tokens=global_tokens,
        semantic_tokens=output["audio"]["audio"],
        save_audio=True,
        folder_path="single_sentence"
    )
