from collections import defaultdict
from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.model.model import PantaMultiModal, PantaMultiModalOutput, build_config
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import build_dataset, build_sub_batch, get_available_device, get_dtype
import logging
logging.basicConfig(level=logging.INFO)
import torch
print(torch.backends.cuda.flash_sdp_enabled())  # True = possible


def trainer(config: dict) -> None:
    current_path = Path(".").resolve().parent
    device = get_available_device()
    logging.info(f" Device use: {device}")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    logging.info(f"==== Création du Dataset ====")
    dataset_training, dataset_val = build_dataset(config["datasets"], current_path=current_path)
    logging.info(f"Dataset training: {dataset_training}")
    sampler = GlobalTaskDistributedSampler(
        datasets=dataset_training,
        batch_size=config["training"]["batch_size"],
        rank=0,
        world_size=1,
        shuffle=True, 
        apply_upsampling=config["training"]["apply_upsampling"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader_train = torch.utils.data.DataLoader(
        dataset_training,
        sampler=sampler,
        batch_size=config["training"]["batch_size"],
        collate_fn=collate_fn
    )
    sampler_val = GlobalTaskDistributedSampler(
        datasets=dataset_val,
        batch_size=config["training"]["batch_size"],
        rank=0,
        world_size=1,
        shuffle=False, 
        apply_upsampling=False
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=config["training"]["batch_size"],
        collate_fn=collate_fn
    )
    logging.info(f"Modality info {dataset_training.modality_info()}")
    logging.info(f"==== Création du Model ====")
    config_model = build_config(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
        num_hidden_layers_audio=config["model"]["num_hidden_layers_audio"],
        num_hidden_layers_picto=config["model"]["num_hidden_layers_picto"],
        nb_start_layer_audio_decoder=config["model"]["nb_start_layer_audio_decoder"],
        nb_start_layer_picto_decoder=config["model"]["nb_start_layer_picto_decoder"],
        text_token_id_audio=processor.text_id_token_audio,
        text_token_id_picto=processor.text_id_token_picto,
        vocab_size_audio=processor.vocab_size_audio,
        vocab_size_picto=processor.vocab_size_picto
    )
    model = PantaMultiModal(config_model)
    if not config["training"]["init_model"]["from_scratch"]:
        logging.info(f"==== Load model with pre-trained weigths from original model ====")
        model.init_from_pretrained(
            name_text_model=config["model"]["text_model"]["name"],
            name_audio_model=config["model"]["audio_model"]["name"]
        )
    if config["training"]["init_model"]["path"] is not None:
        logging.info(f"==== Load model with pre-trained weigths from {config['training']['init_model']['path']} ====")
        model.load_model(name=config["training"]["init_model"]["path"])
    model.log_nb_param_model()
    model.to(device=device, dtype=get_dtype(str_dtype=config["model"]["dtype"]))
    logging.info(f"==== Mise en place de l'optimizer ====")
    optimizers, schedulers = model.get_optimiers_schedulers(
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        name_optimizer=config["training"]["name_optimizer"],
        name_scheduler=config["training"]["name_scheduler"],
        nb_steps=config["training"]["nb_steps"],
        training_type=config["training"]["training_type"],
        min_learning_rate=config["training"]["min_learning_rate"],
        modality_info=dataset_training.modality_info()
    )
    model.manage_grad(training_type=config["training"]["training_type"])
    bfloat16_training = torch.cuda.is_bf16_supported()
    logging.info(" The training will be in fp16" if bfloat16_training else " The training will be in fp32")
    logging.info(f"==== Training ====")
    model.train()
    epochs = 0
    steps = 0
    # Gradient accumulation: To avoid error, accumulate gradients will be done inside the batch, i.e the batch will be decomposed into sub batchs
    # implicite constraintes: batch size should be multiple of gradient_accumulation_steps
    assert config["training"]["batch_size"] % config["training"]["gradient_accumulation_steps"] == 0
    effective_batch_size = config["training"]["batch_size"] // config["training"]["gradient_accumulation_steps"]
    while steps < config["training"]["nb_steps"]:
        epochs += 1
        sampler.set_epoch(epochs)
        
        for batch in dataloader_train:
            task = batch.pop("task")
            for optimizer in optimizers[task]:
                optimizer.zero_grad()
            
            batch = {k: v.to(device) for k, v in batch.items()}
            for sub_batch in build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=effective_batch_size, batch=batch, task=task, config=config_model):
                if bfloat16_training:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_avg_loss()
                else:
                    output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                    loss = output.compute_avg_loss()
                # Correct gradient scaling for accumulation
                (loss / config["training"]["gradient_accumulation_steps"]).backward()
                print(output.to_dict())
            print(loss, task)
            for optimizer in optimizers[task]:
                optimizer.step()
            for scheduler in schedulers[task]:
                scheduler.step()
            steps += 1
            if steps >= config["training"]["nb_steps"]:
                break
            if steps % config["training"]["steps_evaluate_model"] == 0:
                model.eval()
                model.save_model(name=config["training"]["name_model_save"] + "_step_" + str(steps))
                with torch.no_grad:
                    count_task = defaultdict(int)
                    total_loss = defaultdict(float)
                    for batch in dataloader_val:
                        task = batch.pop("task")
                        batch = {k: v.to(device) for k, v in batch.items()}
                        output = model(**batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_avg_loss()
                        total_loss[task] += loss.item()
                        count_task[task] += 1
                    # Normalize loss
                    for task in total_loss:
                        total_loss[task] /= count_task[task]
                    logging.info(f"==== Validation loss: {total_loss} ====")
                    model.train()
    model.save_model(name=config["training"]["model_name"])



if __name__ == '__main__':
    json_path = Path(".").resolve().parent / "data_exemples" / "text_picto.json"
    config = read_config(Path("/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/config/config.yaml"))
    trainer(config=config)