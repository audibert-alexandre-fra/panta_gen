""" FSDP2 training on pre-tokenized datasets, with a gradient clipping per module and a dynamic normalization of the
losses for the instruct tasks.

Same as training_fully_sharded_pre_tokenize.py, except for the instruct tasks (picto2textpictospeech,
text2textpictospeech):
- the text model, the audio decoder and the picto decoder are clipped independently (see clip_grad_norm_per_module),
- the text, audio and picto losses are weighted by 1 / EMA of the loss (see EmaLossNormalizer), the EMA coefficient is
  config["training"]["loss_ema_beta"] (0.9 by default).
The norms before clipping and the weights of the losses are logged with the training losses.
"""
import argparse
import logging
from pathlib import Path

import mlflow
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.training_fully_sharded_pre_tokenize import folder_to_save, save_model_fsdp, shard_model
from panta_gen.training.utils import build_dataloader_pre_tokenize, build_datasets_pre_tokenize, build_sub_batch, EmaLossNormalizer, clip_grad_norm_per_module, display_learning_rate, eval_steps, set_seed
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, setup_ddp


def trainer_dpp(config: dict) -> None:
    ### Initilize the distributed environment ###
    local_device, rank, world_size, local_rank, is_main_process = setup_ddp(type_ddp=config["training"]["type_ddp"])
    set_seed(config["training"]["seed"])
    display_string_log_multi_gpu(f"Nb gpu: {world_size}", rank=rank)


    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        picto_input_mode=config["model"].get("picto_input_mode", "latent")
    )
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    dataset_training, dataset_val, dataset_eval_train = build_datasets_pre_tokenize(config_datasets=config["datasets"], current_path=current_path)
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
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
    display_string_log_multi_gpu(f"Modality info {dataset_training.modality_ratio()}", rank=rank)
    display_string_log_multi_gpu(f"Build config Model", rank=rank)
    display_string_log_multi_gpu("Build Model", rank=rank)
    path_to_load = str(current_path.parent / "pre_trained_weights" / config["training"]["training_load_init"])
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True, torch_dtype=torch.float32)
    display_string_log_multi_gpu(f"Model loaded from {path_to_load}, dtype of the model {model.dtype}", rank=rank)
    display_string_log_multi_gpu(" Logging model info", rank=rank)
    if config["training"]["init_model"]["name"] is not None:
        display_string_log_multi_gpu(f"Load model with pre-trained weigths from {config['training']['init_model']['name']}", rank=rank)
        model.load_model_safetensors(name_to_load=str(folder_to_save / config["training"]["init_model"]["name"]))
    else:
        display_string_log_multi_gpu("Not use our previous checkpoints", rank=rank)
    # Record how input pictograms are given to the LLM, so saved checkpoints know which processor to use
    model.config.picto_input_mode = processor.picto_input_mode
    display_string_log_multi_gpu(f"Picto input mode: {processor.picto_input_mode}", rank=rank)
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (FSDP MixedPrecisionPolicy + autocast)
    model.to(device=local_device, dtype=torch.float32)
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)
    # Remove useless grad
    model.manage_grad(training_type=config["training"]["training_type"], tasks_list=dataset_training.tasks())
    # model.text_model.language_model.gradient_checkpointing_enable()
    model.decoder_audio.model.gradient_checkpointing_enable()
    model.decoder_picto.model.gradient_checkpointing_enable()
    if is_main_process:
        model.log_nb_param_model()
        model.log_nb_trainable_param_model()
    ### Shard the model (FSDP2), the optimizers must be built after ###
    display_string_log_multi_gpu(" Shard model (FSDP2)", rank=rank)
    model = shard_model(model)
    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    epochs = 0
    steps = 0
    epochs_training_steps = None
    # Init sampler
    sampler_training.set_epoch(epochs, starting_steps=epochs_training_steps)
    ### Training ###
    display_string_log_multi_gpu(" The training will be in bf16 (fp32 master weights)" if bfloat16_training else " The training will be in fp32", rank=rank)
    display_string_log_multi_gpu(f"==== Training ====", rank=rank)
    # Gradient accumulation: To avoid error, accumulate gradients will be done inside the batch, i.e the batch will be decomposed into sub batchs
    # implicite constraintes: batch size should be multiple of gradient_accumulation_steps
    assert config["training"]["batch_size"] % config["training"]["gradient_accumulation_steps"] == 0
    sub_batch_size = config["training"]["batch_size"] // config["training"]["gradient_accumulation_steps"]
    if is_main_process:
        mlflow.set_experiment(config["training"]["experiment_name"])
        mlflow.start_run(run_name=config["training"]["run_name"])
        mlflow.log_dict(config, "config.json")
    model.train()


    # Dynamic normalization of the losses of the instruct tasks
    loss_normalizer = EmaLossNormalizer(beta=float(config["training"].get("loss_ema_beta", 0.9)))
    # Avant la boucle principale
    dist.barrier() # Wait for all processes to reach this point

    if epochs_training_steps is None:
        epochs_training_steps = 0
    while steps < config["training"]["nb_steps"]:
        for batch in dataloader_train:
            # The sampler gives the same task to every rank at each step: all ranks go through the same FSDP units
            # (e.g. the llm is under no_grad on every rank for TEXT2PICTO/TEXT2SPEECH), otherwise the collectives hang.
            task = batch.pop("task") # get the task
            for optimizer in optimizers[task]:
                optimizer.zero_grad(set_to_none=True) # set the gradient optimizer to None
            batch = {k: v.to(device=local_device) for k, v in batch.items()}
            sub_batches = build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=sub_batch_size, batch=batch, task=task, config=model.config, nb_tokens_per_picto=processor.nb_tokens_per_picto)
            sum_losses = {}
            # Weights of the losses fixed for all the sub batches of the step (None = plain mean)
            loss_weights = loss_normalizer.weights(task)
            for i, sub_batch in enumerate(sub_batches):
                is_last = (i == len(sub_batches) - 1)
                # Reduce-scatter the gradients only on the last sub batch (equivalent of DDP no_sync)
                model.set_requires_gradient_sync(is_last)
                if bfloat16_training:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_loss(task=task, training_type=config["training"]["training_type"], weights=loss_weights)
                else:
                    output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                    loss = output.compute_loss(task=task, training_type=config["training"]["training_type"], weights=loss_weights)
                # Correct gradient scaling for accumulation
                (loss / config["training"]["gradient_accumulation_steps"]).backward()
                for k, v in output.to_dict().items():
                    if k != "nb_tasks":
                        sum_losses[k] = sum_losses.get(k, 0.0) + v.detach().float()
                del output
                del loss
            # Instruct tasks: text model, audio decoder and picto decoder clipped independently
            grad_norms = clip_grad_norm_per_module(model=model, task=task, max_norm=float(config["training"]["gradient_clip"]))
            for optimizer in optimizers[task]:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers[task]:
                scheduler.step()
            # Average of the losses over the sub batches and over all ranks (collective: every rank must call it),
            # needed by the EMA of the losses even without log_training_steps: the weights are the same on every rank
            mean_losses = {}
            for k, v in sum_losses.items():
                v = v / len(sub_batches)
                dist.all_reduce(v, op=dist.ReduceOp.AVG)
                mean_losses[k] = v.item()
            loss_normalizer.update(task=task, losses=mean_losses)
            if config["training"]["log_training_steps"]:
                dict_log = {"training_" + task.value.name + "_" + k: v for k, v in mean_losses.items()}
                if loss_weights is not None:
                    for k, v in loss_weights.items():
                        dict_log["training_" + task.value.name + "_weight_" + k] = v
                # Norms before clipping (a DTensor norm is reduced over the ranks by full_tensor: collective)
                for k, v in grad_norms.items():
                    v = v.full_tensor() if isinstance(v, DTensor) else v
                    dict_log["training_" + task.value.name + "_grad_norm_" + k] = v.item()
                if is_main_process:
                    mlflow.log_metrics(dict_log, step=steps)
                    print(dict_log)
            # Stop Training
            if steps >= config["training"]["nb_steps"]:# To remove
                break
            # Evaluate model: every rank runs the evaluation (FSDP needs all ranks for the all-gather), only rank 0 logs
            if steps % config["training"]["steps_evaluate_model"] == 0:
                dict_metric_eval = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
                dict_metric_train = eval_steps(model=model, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
                if is_main_process:
                    learning_rate = display_learning_rate(dict_optimizers=optimizers)
                    dict_metric = {**dict_metric_eval, **dict_metric_train, **learning_rate}
                    mlflow.log_metrics(dict_metric, step=steps)
            if steps % config["training"]["steps_save_model"] == 0 and steps != 0:
                save_model_fsdp(model=model, name_to_save=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps)), is_main_process=is_main_process)
            dist.barrier()
            steps += 1
            epochs_training_steps += 1
        epochs += 1
        epochs_training_steps = 0
        sampler_training.set_epoch(epochs, starting_steps=None)

    display_string_log_multi_gpu("End of training", rank=rank)
    save_model_fsdp(model=model, name_to_save=folder_to_save / config["training"]["run_name"], is_main_process=is_main_process)
    dict_metric = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config)
    if is_main_process:
        mlflow.log_metrics(dict_metric, step=steps + 1)
        mlflow.end_run()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    ###### Setup the Data ######
    parser = argparse.ArgumentParser(description="Name of config")
    parser.add_argument(
        "config_name",
        type=str,
    )
    args = parser.parse_args()
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path.parent / "config" / args.config_name)
    trainer_dpp(config=config)
