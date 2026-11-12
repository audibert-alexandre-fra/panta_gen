""" GRPO fine-tuning of the model in DDP, on pre-tokenized datasets """
import argparse
import contextlib
import copy
import logging
from pathlib import Path

import mlflow
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import CosineSchedulerWithInternalState, build_dataloader_pre_tokenize, build_datasets_pre_tokenize, set_seed
from panta_gen.training.utils_grpo import completion_logprobs, encode_text_for_picto, evaluate_grpo, generate_picto_groups, save_decoder_picto, reference_texts_from_batch, load_schematic_table, normalize_group_scores, score_picto2text_likelihood, score_picto_length, score_style_unified, sequence_logprobs
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, setup_ddp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

current_path = Path(__file__).resolve().parent
folder_to_save = current_path / "checkpoints"

# Statistics summed during a GRPO step on each rank, then all-reduced (log_grpo_step)
STEP_STAT_NAMES = [
    "sum_picto2text", "sum_length", "sum_style",              # raw scores of the sampled sequences
    "sum_std_picto2text", "sum_std_length", "sum_std_style",  # in-group std of the raw scores (summed over the groups)
    "nb_use_picto2text", "nb_use_length", "nb_use_style",     # groups where the score has variability
    "nb_sequences", "nb_groups", "nb_active_groups",
    "nb_empty", "nb_truncated",                               # sequences without any picto / without EOS
    "sum_loss", "sum_kl", "nb_kl_tokens",                     # loss (normalized by B x G x max_new_tokens) and KL per token
    "sum_abs_advantage", "nb_advantages",
]


def log_grpo_step(step_stats: dict, grad_norm, lr: float, step: int, is_main_process: bool, rank: int) -> None:
    """ All-reduce the statistics of a GRPO step (sums over the ranks) and log the means on mlflow (rank 0).
    Collective: every rank must call it.

    Logged (prefix training_grpo_): mean of each raw score of the sampled sequences, mean in-group std of each raw score,
    fraction of the groups where each score is used, fraction of active groups, fraction of empty / truncated sequences,
    mean length (pictos), loss (mean over the ranks), KL per token (active groups), mean |advantage|, grad norm, lr.
    """
    values = torch.stack([step_stats[name].float() for name in STEP_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    stats = dict(zip(STEP_STAT_NAMES, values.tolist()))
    nb_sequences = max(stats["nb_sequences"], 1.0)
    nb_groups = max(stats["nb_groups"], 1.0)
    metrics = {
        f"training_grpo_{name}": value for name, value in (
            ("score_picto2text", stats["sum_picto2text"] / nb_sequences),
            ("score_length", stats["sum_length"] / nb_sequences),
            ("score_style", stats["sum_style"] / nb_sequences),
            ("std_picto2text", stats["sum_std_picto2text"] / nb_groups),
            ("std_length", stats["sum_std_length"] / nb_groups),
            ("std_style", stats["sum_std_style"] / nb_groups),
            ("frac_use_picto2text", stats["nb_use_picto2text"] / nb_groups),
            ("frac_use_length", stats["nb_use_length"] / nb_groups),
            ("frac_use_style", stats["nb_use_style"] / nb_groups),
            ("frac_active_groups", stats["nb_active_groups"] / nb_groups),
            ("frac_empty", stats["nb_empty"] / nb_sequences),
            ("frac_truncated", stats["nb_truncated"] / nb_sequences),
            ("mean_length", -stats["sum_length"] / nb_sequences),
            # Each rank adds sum(token losses) / (B x G x max_new_tokens): the sum over the ranks / world_size is the mean loss
            ("loss", stats["sum_loss"] / dist.get_world_size()),
            ("kl", stats["sum_kl"] / max(stats["nb_kl_tokens"], 1.0)),
            ("mean_abs_advantage", stats["sum_abs_advantage"] / max(stats["nb_advantages"], 1.0)),
            ("lr", lr),
        )
    }
    if grad_norm is not None:
        metrics["training_grpo_grad_norm"] = float(grad_norm)
    if is_main_process:
        mlflow.log_metrics(metrics, step=step)
    display_string_log_multi_gpu(
        f"Step {step}: " + ", ".join(f"{name.removeprefix('training_grpo_')}={value:.4g}" for name, value in metrics.items()),
        rank=rank
    )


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
    bfloat16 = torch.cuda.is_bf16_supported()
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)

    ### Freeze everything except the picto decoder (only the picto output is optimized by GRPO) ###
    model.requires_grad_(False)
    model.decoder_picto.requires_grad_(True)
    if is_main_process:
        model.log_nb_param_model()
        model.log_nb_trainable_param_model()

    ### Reference model (KL term): frozen copy of the initial picto decoder ###
    # Same device / dtype (fp32) as the policy, never updated: no grad, eval mode (no dropout), to be called under torch.no_grad()
    reference_decoder_picto = copy.deepcopy(model.decoder_picto)
    reference_decoder_picto.requires_grad_(False)
    reference_decoder_picto.eval()
    nb_param_reference = sum(param.numel() for param in reference_decoder_picto.parameters()) / 1e6
    display_string_log_multi_gpu(f"Reference picto decoder: frozen copy, {nb_param_reference:.2f}M parameters", rank=rank)

    ### DDP: only the trained module (decoder_picto) is wrapped ###
    # The rest of the model is frozen and identical on every rank (same checkpoint), it does not need DDP.
    # Every forward of the policy that is backwarded must go through decoder_picto_ddp (gradient all-reduce),
    # the generation (no grad) and the saving use the raw module model.decoder_picto (same parameters).
    decoder_picto_ddp = DDP(
        model.decoder_picto,
        device_ids=[local_rank],
        output_device=local_rank,
    )
    display_string_log_multi_gpu("decoder_picto wrapped in DDP", rank=rank)

    ### Optimizer (AdamW) and cosine scheduler of the picto decoder ###
    # lr: learning_rate_decoder_picto, falls back on learning_rate_decoder if missing / null
    lr_decoder_picto = config["training"].get("learning_rate_decoder_picto") or config["training"]["learning_rate_decoder"]
    params_decoder_picto = [param for param in model.decoder_picto.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        # No weight decay on the normalizations and biases (1D parameters)
        model._param_groups_weight_decay(params_decoder_picto, config["training"]["weight_decay"]),
        lr=lr_decoder_picto,
        betas=(config["training"]["beta1"], config["training"]["beta2"]),
    )
    # Cosine with linear warmup, from lr to min_learning_rate over nb_steps (one scheduler.step() per optimizer.step())
    scheduler = CosineSchedulerWithInternalState(
        optimizer,
        t_initial=config["training"]["nb_steps"],
        lr_min=config["training"]["min_learning_rate"],
        warmup_t=config["training"]["nb_warmup_steps"],
    )
    display_string_log_multi_gpu(
        f"AdamW lr={lr_decoder_picto}, weight_decay={config['training']['weight_decay']}, "
        f"cosine over {config['training']['nb_steps']} steps (warmup {config['training']['nb_warmup_steps']}, lr_min={config['training']['min_learning_rate']})",
        rank=rank
    )

    ### Weights of the three scores in the advantage (config["training"]["grpo"]["score_weights"]) ###
    score_weights = config["training"]["grpo"]["score_weights"]
    assert set(score_weights) == {"picto2text", "length", "style"}, f"score_weights must give picto2text, length and style, got {list(score_weights)}"
    display_string_log_multi_gpu(f"Score weights: {score_weights}", rank=rank)
    # Clipping of the ratio: [1 - epsilon_low, 1 + epsilon_high]
    epsilon_low = config["training"]["grpo"]["epsilon_low"]
    epsilon_high = config["training"]["grpo"]["epsilon_high"]
    display_string_log_multi_gpu(f"Ratio clipping: [{1 - epsilon_low}, {1 + epsilon_high}]", rank=rank)
    # Weight of the KL(policy || reference decoder) in the loss
    beta = config["training"]["grpo"]["beta"]
    display_string_log_multi_gpu(f"KL weight beta: {beta}", rank=rank)

    ### Style score: schematic flag of each picto of the vocabulary (ARASAAC metadata, arasaac_en.json at the repo root) ###
    path_arasaac_metadata = config["training"]["grpo"].get("path_arasaac_metadata") or str(current_path.parent.parent.parent / "arasaac_en.json")
    schematic_table = load_schematic_table(processor, path_arasaac_metadata, device=local_device)
    display_string_log_multi_gpu(f"Schematic table loaded from {path_arasaac_metadata}: {int(schematic_table.sum())} schematic pictos / {len(schematic_table)}", rank=rank)

    ### Evaluation: beam search (4) on the val and eval_train sets, mean of the three raw scores (collective, every rank) ###
    # save_model: decoder_picto saved at every evaluation (<run_name>_step_<step>), no "best" checkpoint: the three
    # averaged scores do not have the same range, there is no single criterion to compare the checkpoints
    def evaluate(step: int, save_model: bool) -> None:
        metrics = {}
        for dataloader, add_suffix in ((dataloader_val, "eval"), (dataloader_eval_train, "train")):
            metrics.update(evaluate_grpo(
                model=model,
                processor=processor,
                dataloader=dataloader,
                device=local_device,
                training_type=config["training"]["training_type"],
                schematic_table=schematic_table,
                max_new_tokens=config["training"]["grpo"]["max_new_tokens"],
                bfloat16=bfloat16,
                rank=rank,
                world_size=world_size,
                add_suffix=add_suffix,
                num_beams=4,
            ))
        display_string_log_multi_gpu(f"Evaluation step {step}: {metrics}", rank=rank)
        if is_main_process:
            mlflow.log_metrics(metrics, step=step)
        if save_model:
            name_to_save = folder_to_save / (config["training"]["run_name"] + "_step_" + str(step))
            if is_main_process:
                save_decoder_picto(model, str(name_to_save))
            display_string_log_multi_gpu(f"decoder_picto saved: {name_to_save}.safetensors", rank=rank)
            dist.barrier() # the other ranks wait for the end of the saving

    ### Training loop (one batch = one GRPO step) ###
    display_string_log_multi_gpu("==== Training ====", rank=rank)
    epochs = 0
    steps = 0
    # mlflow only on rank 0 (one run, not one per GPU), the other ranks use an empty context
    if is_main_process:
        mlflow.set_experiment(config["training"]["experiment_name"])
    dist.barrier() # Wait for all processes to reach this point
    with mlflow.start_run(run_name=config["training"]["run_name"]) if is_main_process else contextlib.nullcontext():
        if is_main_process:
            mlflow.log_dict(config, "config.json")
        # Evaluation before the optimization (step 0: initial decoder = reference), no saving
        evaluate(step=steps, save_model=False)
        while steps < config["training"]["nb_steps"]:
            epochs += 1
            sampler_training.set_epoch(epochs)
            for batch in dataloader_train:
                task = batch.pop("task") # same task on every rank (GlobalTaskDistributedSampler)
                batch = {k: v.to(device=local_device) for k, v in batch.items()}

                ### 1. Generation of G picto sequences per prompt ###
                # Conditioning: frozen LLM on the prompt + reference answer (labels != -100), as in SFT
                hidden, nb_text_tokens = encode_text_for_picto(model, batch, training_type=config["training"]["training_type"], bfloat16=bfloat16)
                # Pure temperature sampling with the raw policy module (not the DDP wrapper)
                groups = generate_picto_groups(
                    decoder=model.decoder_picto,
                    processor=processor,
                    hidden=hidden,
                    nb_text_tokens=nb_text_tokens,
                    text_token_id=model.config.text_token_id_picto,
                    group_size=config["training"]["grpo"]["group_size"],
                    temperature=config["training"]["grpo"]["temperature"],
                    max_new_tokens=config["training"]["grpo"]["max_new_tokens"],
                    bfloat16=bfloat16,
                )

                ### 2. Gradient accumulation over the groups: one score / forward / backward per group (the G sequences of a prompt) ###
                # GRPO: the advantage of a sequence only depends on the scores of its group, so everything is done group by group
                temperature = config["training"]["grpo"]["temperature"]
                reference_texts = reference_texts_from_batch(processor, batch)
                # Normalization of the loss by a constant (Dr. GRPO): B x G x max_new_tokens, independent of the generated
                # lengths and of the number of active groups (a variable number of tokens would make the gradient scale grow
                # when the sequences get shorter, and weight the ranks differently in the DDP mean). Each group adds
                # sum(its token losses) / loss_normalizer (a group without signal adds 0)
                loss_normalizer = groups.completion.shape[0] * config["training"]["grpo"]["max_new_tokens"]
                nb_active_groups = 0 # groups with a signal (at least one score with variability) on this rank
                # Statistics of the step on this rank (sums, all-reduced and logged after the update)
                step_stats = {name: torch.zeros((), device=local_device) for name in STEP_STAT_NAMES}
                optimizer.zero_grad(set_to_none=True)
                for index_group in range(groups.nb_groups):
                    rows = groups.group_rows(index_group)
                    is_last_group = index_group == groups.nb_groups - 1

                    # Scores of the G sequences of the group (frozen model, no grad), before the forward of the policy:
                    # its graph is not in memory during the forward of the LLM
                    # Score 1: mean log-likelihood of the reference text rebuilt from the generated pictos (picto2text)
                    scores_picto2text = score_picto2text_likelihood(
                        model=model,
                        processor=processor,
                        groups=groups,
                        reference_texts=reference_texts,
                        device=local_device,
                        training_type=config["training"]["training_type"],
                        bfloat16=bfloat16,
                        rows=rows,
                    )
                    # Score 2: minus the number of generated pictos (shorter is better)
                    scores_length = score_picto_length(groups, rows=rows)
                    # Score 3: unified style (all schematic or all non schematic, the model chooses)
                    scores_style = score_style_unified(groups, schematic_table, special_token_ids=processor.image_processor.id_special_token, rows=rows)

                    # Normalization of each score inside the group: (score - mean) / std, use_* = False if the score has
                    # no variability in the group (std ~ 0, zeros)
                    advantage_picto2text, use_picto2text = normalize_group_scores(scores_picto2text)
                    advantage_length, use_length = normalize_group_scores(scores_length)
                    advantage_style, use_style = normalize_group_scores(scores_style)

                    # Raw statistics of the group (before normalization): mean and in-group std of each score, empty /
                    # truncated sequences, groups where each score is used
                    for name_score, scores, use_score in (
                        ("picto2text", scores_picto2text, use_picto2text),
                        ("length", scores_length, use_length),
                        ("style", scores_style, use_style),
                    ):
                        step_stats[f"sum_{name_score}"] += scores.sum()
                        step_stats[f"sum_std_{name_score}"] += scores.std()
                        step_stats[f"nb_use_{name_score}"] += float(use_score)
                    step_stats["nb_sequences"] += scores_length.numel()
                    step_stats["nb_groups"] += 1
                    step_stats["nb_empty"] += (scores_length == 0).sum()
                    step_stats["nb_truncated"] += (~groups.finished[rows]).sum()

                    # Advantage: weighted mean of the used scores only, A = sum_k w_k use_k A_k / sum_k w_k use_k (weights of
                    # the config), so its scale does not depend on how many scores are used in the group
                    weight_picto2text = score_weights["picto2text"] * use_picto2text
                    weight_length = score_weights["length"] * use_length
                    weight_style = score_weights["style"] * use_style
                    sum_weights = weight_picto2text + weight_length + weight_style
                    is_active = sum_weights > 0 # False: every score is identical in the group, no signal, no loss
                    if is_active:
                        nb_active_groups += 1
                        advantages = (weight_picto2text * advantage_picto2text + weight_length * advantage_length + weight_style * advantage_style) / sum_weights
                    elif not is_last_group:
                        continue # no loss for this group, no forward of the policy
                    # (inactive last group: a zero loss is backwarded below, the last backward does the DDP all-reduce and
                    # every rank must do it)

                    # DDP: no gradient all-reduce for the intermediate groups, a single all-reduce at the last backward
                    with contextlib.nullcontext() if is_last_group else decoder_picto_ddp.no_sync():
                        # Log-probabilities of the generated pictos of the group: reference (old) and policy (new) decoder
                        with torch.no_grad():
                            reference_logprobs = completion_logprobs(reference_decoder_picto, groups, temperature=temperature, bfloat16=bfloat16, rows=rows)
                        # Through the DDP wrapper: this forward keeps the graph, it is backwarded inside this context
                        policy_logprobs = completion_logprobs(decoder_picto_ddp, groups, temperature=temperature, bfloat16=bfloat16, rows=rows)
                        completion_mask = groups.completion_mask[rows]
                        if not is_active:
                            # Last group without signal: zero loss (zero gradient), only to do the DDP all-reduce
                            (policy_logprobs.sum() * 0.0).backward()
                            continue
                    
                        # is only used for the KL term, not for the ratio.
                        old_logprobs = policy_logprobs.detach()
                        ratio = torch.exp(policy_logprobs - old_logprobs) # (G, L), 1 after the EOS (0 - 0)

                        # Surrogate objectives (PPO / GRPO), the advantage of a sequence is shared by all its tokens
                        advantages_tokens = advantages.unsqueeze(1) # (G, 1) -> broadcast on (G, L)
                        # k1: unclipped objective ratio x A
                        k1 = ratio * advantages_tokens
                        # k2: clipped objective clip(ratio, 1 - eps_low, 1 + eps_high) x A
                        k2 = torch.clamp(ratio, 1 - epsilon_low, 1 + epsilon_high) * advantages_tokens

                        # KL(policy || reference) per token, k3 estimator (unbiased, always >= 0):
                        # exp(log pi_ref - log pi) - (log pi_ref - log pi) - 1 (0 after the EOS: both log-probabilities are 0)
                        delta_reference = reference_logprobs - policy_logprobs
                        kl = torch.exp(delta_reference) - delta_reference - 1

                        # Loss per token: -min(k1, k2) + beta x KL
                        per_token_loss = -torch.min(k1, k2) + beta * kl
                        # Masked (tokens up to the first EOS included) and normalized by the constant B x G x max_new_tokens
                        mask = completion_mask.float()
                        loss = (per_token_loss * mask).sum() / loss_normalizer
                        # Gradient accumulated over the groups (all-reduce between the GPUs at the backward of the last group)
                        loss.backward()
                        step_stats["nb_active_groups"] += 1
                        step_stats["sum_loss"] += loss.detach()
                        step_stats["sum_kl"] += (kl.detach() * mask).sum()
                        step_stats["nb_kl_tokens"] += mask.sum()
                        step_stats["sum_abs_advantage"] += advantages.detach().abs().sum()
                        step_stats["nb_advantages"] += advantages.numel()

                ### 3. Update of the picto decoder (after the gradient accumulation over all the groups) ###
                # Number of groups with a signal on all the ranks (same decision on every rank)
                nb_active_groups_all = torch.tensor(nb_active_groups, device=local_device)
                dist.all_reduce(nb_active_groups_all, op=dist.ReduceOp.SUM)
                if nb_active_groups_all.item() > 0:
                    # The gradients are already averaged over the GPUs (all-reduce at the backward of the last group), so
                    # the norm and the clipping are identical on every rank
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.decoder_picto.parameters(), max_norm=float(config["training"]["gradient_clip"]))
                    optimizer.step()
                else:
                    # No group with a signal on any rank: zero gradients, no optimizer step (an AdamW step would still
                    # move the weights through its momentum and the weight decay)
                    grad_norm = None
                    display_string_log_multi_gpu(f"Step {steps}: every score is identical in every group, no update", rank=rank)
                optimizer.zero_grad(set_to_none=True)

                ### 4. Training logs of the step (statistics summed over all the ranks) ###
                if config["training"].get("log_training_steps", True):
                    log_grpo_step(
                        step_stats=step_stats,
                        grad_norm=grad_norm,
                        lr=optimizer.param_groups[0]["lr"],
                        step=steps,
                        is_main_process=is_main_process,
                        rank=rank,
                    )
                # The scheduler follows the steps, update or not
                scheduler.step()

                steps += 1
                # Evaluation every steps_evaluate_model steps
                if steps % config["training"]["steps_evaluate_model"] == 0:
                    evaluate(step=steps, save_model=True)
                # Stop Training (same number of steps on every rank)
                if steps >= config["training"]["nb_steps"]:
                    break
        display_string_log_multi_gpu("End of training", rank=rank)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    # Name of the YAML config in src/panta_gen/config/ (e.g. config_instruct_grpo_picto.yaml)
    parser = argparse.ArgumentParser(description="Name of config")
    parser.add_argument(
        "config_name",
        type=str,
    )
    args = parser.parse_args()
    config = read_config(current_path.parent / "config" / args.config_name)
    trainer_grpo(config=config)
