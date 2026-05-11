import os
from pathlib import Path
from jiwer import process
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer, Text2PictoInstruct, Text2SpeechInstruct, Text2SpeechInstructInferenceFromSingleVoice, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.evaluation import eval_text_to_speech
from panta_gen.evaluation.metrics import eval_audio_generation, evaluate_picto_generation, evaluate_text_generation
from panta_gen.evaluation.utils import build_model
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import soundfile as sf



def eval_text_to_speech_single(model: nn.Module, processor: PantaProcessor, processed_data, device="cpu"):
    model.eval()
    all_global_tokens = []
    all_semantic_tokens = []
    all_text = []
    all_path_audio_ground_truth = []
    (data, ground_truth) =  processed_data
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    global_tokens, _ = processor.encode_audio(ground_truth["speech"])
    global_tokens = torch.stack(global_tokens)
    output = model.generate(
        **data,
        processor=processor,
        output_picto=False,
        output_speech=True,
        global_tokens=global_tokens.to(device),#global_tokens.to(device),#torch.stack(global_tokens).to(device),
        max_length_audio=1_000
    )
    all_global_tokens.extend(global_tokens)
    all_semantic_tokens.extend(output["audio"]["audio"])
    all_text.extend(ground_truth["text"])
    all_path_audio_ground_truth.extend(ground_truth["speech"])
    all_text_dict = {f"{i}.wav": text for i, text in enumerate(all_text)}
    processor.decode_audio(
        global_tokens=all_global_tokens,
        semantic_tokens=all_semantic_tokens,
        save_audio=True
    )
    repository = 'ground_truth_speech'
    if os.path.exists(repository):
        import shutil
        shutil.rmtree(repository)
    os.makedirs(repository, exist_ok=True)
    for i, audio_path in enumerate(all_path_audio_ground_truth):
        audio_array = audio_preprocess(audio_path, sample_rate_expected=processor.audio_tokenizer.sampling_rate)
        sf.write(repository+f"/{i}.wav", audio_array, samplerate=processor.audio_tokenizer.sampling_rate)
    print(all_text_dict)
    print(processor.tokenizer.decode(
        output["text"],
        skip_special_tokens=True
        )
    )



if __name__ == '__main__':
    checkpoint_name = "text_to_speech_instuct"
    name_config = "config_instruct_multi_gpu_text_to_speech.yaml"
    path_to_voice = "lou.wav"
    generate_answere = False
    phrase = [
    "Coucou moi c'est Lou. J'adore les chats, l'escalade, Valentin et les jeux de société. Et je suis ravi de faire votre connaissance !",
    ]
    device = get_available_device()
    checkpoint_path = (
        Path(__file__).resolve().parent.parent
        / "training"
        / "checkpoints"
        / f"{checkpoint_name}"
    )
    checkpoint_path = str(checkpoint_path)
    if not os.path.exists(checkpoint_path+".safetensors"):
        raise Exception(f"Checkpoint {checkpoint_path} not found")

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

    model = build_model(
        checkpoints_path=checkpoint_path,
        processor=processor,
        config=config
    )
    print(model.dtype)
    raise
    model.to(device)
    collate = Text2SpeechInstructInferenceFromSingleVoice(processor=processor)
    processed_data = collate(batch=phrase, path_to_voice=path_to_voice, generate_answere=generate_answere)
    results = eval_text_to_speech_single(model=model, processor=processor, processed_data=processed_data, device=device)
    print(results)
