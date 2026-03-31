import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.evaluation.metrics import eval_audio_generation, evaluate_picto_generation, evaluate_text_generation
from panta_gen.evaluation.utils import build_model
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import soundfile as sf


def preprocess(list_picto = list[list[str]]) -> list[list[str]]:
    return [
        [str(single_picto) if not str(single_picto).endswith(".png")
         else str(single_picto)[:-4] 
         for single_picto in pictos]
         for pictos in list_picto 
    ]

def eval_text_to_speech(model: nn.Module, processor: PantaProcessor, dataloader, device="cpu"):
    model.eval()
    all_global_tokens = []
    all_semantic_tokens = []
    all_text = []
    all_path_audio_ground_truth = []
    for (data, ground_truth) in dataloader:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        global_tokens, semantic_tokens = processor.encode_audio(ground_truth["speech"])
        global_tokens = torch.stack(global_tokens)
        # global_tokens = torch.tensor([2387, 3125, 1666, 3633,  481,   81, 3117, 1687, 3509, 1151, 3651, 3910,
        #  817, 3396, 3260,  465, 2239, 2993, 3956, 2622, 1444,  188, 3837, 3142,
        # 1860,  789, 3760,  538,  730,  460,  437, 3685], dtype=torch.int32).repeat(2, 1).to(device)
        output = model.generate(
            **data,
            processor=processor,
            output_picto=False,
            output_speech=True,
            global_tokens=None,#global_tokens.to(device),#torch.stack(global_tokens).to(device),
            max_length_audio=1_000
        )
        all_global_tokens.extend(global_tokens)
        print(output)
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
    return eval_audio_generation(
        ground_true_folder_path=repository,
        generated_true_folder_path="audio",
        text_groud_true=all_text_dict
    )



if __name__ == '__main__':
    name_config = "config_test_common_voice.yaml"
    checkpoint_name = "speech_only_step_10000"
    dataset_name = "train_test_short.json"
    max_nb_exemples = 4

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
        / dataset_name
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    dataset_simple = dataset.split_dataset(nb_samples_val=max_nb_exemples)
    collate = TextToAllInfer(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset_simple,
        batch_size=2,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_text_to_speech(model=model, processor=processor, dataloader=dataloader, device=device)
    print(results)
