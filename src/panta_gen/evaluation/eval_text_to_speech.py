import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.metrics import evaluate_picto_generation, evaluate_text_generation
from panta_gen.evaluation.utils import build_model
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device


def preprocess(list_picto = list[list[str]]) -> list[list[str]]:
    return [
        [str(single_picto) if not str(single_picto).endswith(".png")
         else str(single_picto)[:-4] 
         for single_picto in pictos]
         for pictos in list_picto 
    ]

def eval_text_to_speech(model: nn.Module, processor: PantaProcessor, dataloader, device="cpu"):
    all_generated = []
    all_ground_truth = []
    model.eval()
    for (data, ground_truth) in dataloader:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        global_tokens, semantic_tokens = processor.encode_audio(ground_truth["speech"])
        output = model.generate(
            **data,
            processor=processor,
            output_picto=False,
            output_speech=True,
            global_tokens=global_tokens.to(device),
            max_length_audio=500
        )
        print(global_tokens)
        processor.decode_audio(
            global_tokens=output["audio"]["global_tokens"],
            semantic_tokens=output["audio"]["audio"],
            save_audio=True
        )
        print(ground_truth["text"])



if __name__ == '__main__':
    name_config = "config_test_common_voice.yaml"
    checkpoint_name = "test_speech_only_step_100000"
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

    model.to(device)
    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "datasets"
        / "test_processed.json"
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    dataset_simple = dataset.split_dataset(nb_samples_val=4)
    collate = TextToAllInfer(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset_simple,
        batch_size=4,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_text_to_speech(model=model, processor=processor, dataloader=dataloader, device=device)
    print(results)
