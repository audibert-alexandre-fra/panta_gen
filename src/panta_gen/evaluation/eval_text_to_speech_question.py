import argparse
import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer, Text2PictoInstruct, Text2SpeechInstruct, Text2SpeechInstructInferenceGenerate, Text2SpeechInstructInferenceNoGenerate, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import audio_preprocess, read_json
from panta_gen.evaluation.metrics import eval_audio_generation, evaluate_picto_generation, evaluate_text_generation
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.evaluation.utils import build_model, build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import soundfile as sf



def eval_text_to_speech(model: nn.Module, processor: PantaProcessor, dataloader, device="cpu", output_folder="audio", generate=True):
    model.eval()
    all_global_tokens = []
    all_semantic_tokens = []
    all_text_generated = []
    for index, (data, ground_truth) in enumerate(dataloader):
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        global_tokens = SPEAKER_TOKENS.to(device).repeat(len(data["input_ids"]), 1)
        print(data)
        output = model.generate(
            **data,
            processor=processor,
            output_picto=False,
            output_speech=True,
            global_tokens=global_tokens,
            max_length_audio=1500,
            max_length_text=120,
        )
        all_global_tokens.extend(global_tokens)
        all_text_generated.extend(output["text"])
        all_semantic_tokens.extend(output["audio"]["audio"])
    processor.decode_audio(
        global_tokens=all_global_tokens,
        semantic_tokens=all_semantic_tokens,
        save_audio=True,
        folder_path=output_folder
    )
    if generate:
        for index, text in enumerate(processor.decode(all_text_generated, skip_special_tokens=True)):
            with open(f"{output_folder}/{index}.txt", "w") as f:
                f.write(text)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process dataset with config file")
    parser.add_argument(
        "--generated", "-g",
        default="true",
        type=str,
    )
    args = parser.parse_args()
    name_config = "config_picto_instruct.yaml"
    checkpoint_name = "text_to_speech_ft_1e4"
    generate = 'true' == args.generated.lower()
    if generate:
        dataset_name = "data_question_instruct.json"
    else:
        dataset_name = "data_question_instruct.json" #"data_answere.json"
    output_folder = checkpoint_name + "_" + str(generate)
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

    model = build_model_instruct(
        checkpoints_path=checkpoint_path,
    )

    model.to(device)
    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "dev"
        / "filter_instruct"
        / dataset_name
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    if generate:
        collate = Text2SpeechInstructInferenceGenerate(processor)
    else:
        collate = Text2SpeechInstructInferenceNoGenerate(processor)

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_text_to_speech(model=model, processor=processor, dataloader=dataloader, device=device, output_folder=output_folder, generate=generate)
    if not generate:
        data_json = read_json(json_path)
        for index, data in enumerate(data_json):
            with open(f"{output_folder}/{index}.txt", "w") as f:
                f.write(data["text"])
