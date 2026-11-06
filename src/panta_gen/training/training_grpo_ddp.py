""" GRPO fine-tuning of the model in DDP, on pre-tokenized datasets """
import logging
from pathlib import Path

import torch
import torch.distributed as dist

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils import build_dataloader_pre_tokenize, build_datasets_pre_tokenize, set_seed
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, setup_ddp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

current_path = Path(__file__).resolve().parent
folder_to_save = current_path / "checkpoints"


def trainer_grpo(config: dict) -> None:
    ### Initialize the distributed environment ###
    local_device, rank, world_size, local_rank, is_main_process = setup_ddp(type_ddp=config["training"]["type_ddp"])
    # One seed per rank: the answers must be sampled differently on each GPU. The data sharding does not depend on it
    # (GlobalTaskDistributedSampler has its own generator)
    set_seed(config["training"]["seed"] + rank)
    display_string_log_multi_gpu(f"Nb gpu: {world_size}", rank=rank)
    display_string_log_multi_gpu(f"Device use: {local_device}", rank=rank)

    ### Build the processor ###
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )

    ### Build the datasets and the dataloaders ###
    dataset_training, dataset_val, dataset_eval_train = build_datasets_pre_tokenize(config_datasets=config["datasets"], current_path=current_path)
    dataloader_train, dataloader_val, dataloader_eval_train, sampler_training = build_dataloader_pre_tokenize(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        dataset_eval_train=dataset_eval_train,
        processor=processor,
        config=config,
        rank=rank,
        world_size=world_size
    )

    ### Build the model ###
    path_to_load = str(current_path.parent / "pre_trained_weights" / config["training"]["training_load_init"])
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True, torch_dtype=torch.float32)
    display_string_log_multi_gpu(f"Model loaded from {path_to_load}, dtype of the model {model.dtype}", rank=rank)
    if config["training"]["init_model"]["name"] is not None:
        display_string_log_multi_gpu(f"Load model with pre-trained weigths from {config['training']['init_model']['name']}", rank=rank)
        model.load_model_safetensors(name_to_load=str(folder_to_save / config["training"]["init_model"]["name"]))
    else:
        display_string_log_multi_gpu("Not use our previous checkpoints", rank=rank)
    # fp32 master weights, the compute will be done in bf16 (autocast)
    model.to(device=local_device, dtype=torch.float32)
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)

    dist.barrier()
    dist.destroy_process_group()
