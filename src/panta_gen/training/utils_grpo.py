""" Utils of the picto GRPO (training_grpo_ddp_picto.py): generation of G picto sequences per prompt from a pre-tokenized batch.

Pre-tokenized batch of a task with a picto output (text2picto, text2textpictospeech, ...):
    input_ids / attention_mask: prompt + reference text answer (left padding)
    labels: -100 up to the last [/INST], then the answer tokens -> positions whose hidden states condition decoder_picto
    input_ids_picto: [PAD]... [TEXT] x n [BOS] picto... [EOS] (reference, not used for the generation)
    labels_picto: reference pictos + [EOS]
"""
import json
from dataclasses import dataclass

import torch
from safetensors.torch import save_file
from torch import Tensor

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import PictoToTextInstructCollate
from panta_gen.model.ar_decoder import ArDecoder
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor

# Inputs of the LLM forward (the other keys of the batch: speech / picto outputs, labels_*, are not used)
LLM_INPUT_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_sizes", "input_features", "attention_mask_audio_encoder")


@torch.no_grad()
def encode_text_for_picto(model: PantaMultiModal, batch: dict, training_type: str, bfloat16: bool) -> tuple[Tensor, Tensor]:
    """ Frozen LLM forward on the prompt + reference answer (teacher forcing), same extraction as PantaMultiModal.forward:
    hidden states of the layer nb_start_layer_picto_decoder at the answer positions (labels != -100)

    Args:
        model (PantaMultiModal): Model (the LLM is frozen)
        batch (dict): Pre-tokenized batch on the device, without the "task" key
        training_type (str): config["training"]["training_type"], only used for the frozen input encoders
        bfloat16 (bool): Compute in bf16 (autocast)

    Returns:
        tuple[Tensor, Tensor]: hidden states of the answer tokens of the batch flattened in row order (N, D) and the
        number of answer tokens of each sample (B,)
    """
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        text_output = model.text_model(
            training_type=training_type,
            **{key: batch[key] for key in LLM_INPUT_KEYS if key in batch}
        )
    position_text = batch["labels"] != -100
    hidden = text_output.hidden_states[model.config.nb_start_layer_picto_decoder - 1][position_text]
    return hidden.detach(), position_text.sum(dim=1)


def build_picto_prompt(nb_text_tokens: Tensor, text_token_id: int, pad_token_id: int, bos_token_id: int) -> tuple[Tensor, Tensor]:
    """ Input of decoder_picto for the generation, same as PantaMultiModal.generate: [PAD]... [TEXT] x n [BOS] (left padding)

    Returns:
        tuple[Tensor, Tensor]: input_ids (B, P) and attention_mask (B, P)
    """
    device = nb_text_tokens.device
    nb_max = int(nb_text_tokens.max())
    attention_mask_text = (torch.arange(nb_max, device=device).unsqueeze(0) >= (nb_max - nb_text_tokens).unsqueeze(1)).long()
    input_ids = torch.where(attention_mask_text.bool(), text_token_id, pad_token_id)
    bos = torch.full((nb_text_tokens.shape[0], 1), bos_token_id, device=device, dtype=input_ids.dtype)
    return torch.cat((input_ids, bos), dim=1), torch.cat((attention_mask_text, torch.ones_like(bos)), dim=1)


def completion_mask_from_eos(completion: Tensor, eos_token_id: int) -> tuple[Tensor, Tensor]:
    """ Mask of the completion tokens up to the first EOS included (generate pads after the EOS)

    Returns:
        tuple[Tensor, Tensor]: mask (B, L) and finished (B,) = an EOS was generated (False = truncated at max_new_tokens)
    """
    is_eos = completion == eos_token_id
    finished = is_eos.any(dim=1)
    length = completion.shape[1]
    first_eos = torch.where(finished, is_eos.int().argmax(dim=1), torch.full_like(finished, length - 1, dtype=torch.long))
    mask = torch.arange(length, device=completion.device).unsqueeze(0) <= first_eos.unsqueeze(1)
    return mask.long(), finished


@dataclass
class PictoGroups:
    """ G sampled picto sequences per prompt, rows ordered prompt by prompt: row i = prompt i // group_size """
    group_size: int
    prompt_length: int        # P, the completion starts at sequences[:, P]
    sequences: Tensor         # (B x G, P + L) prompt + completion
    attention_mask: Tensor    # (B x G, P + L) prompt mask + completion mask (0 after the EOS)
    completion: Tensor        # (B x G, L)
    completion_mask: Tensor   # (B x G, L) 1 up to the first EOS included
    finished: Tensor          # (B x G,) an EOS was generated
    hidden_rows: list[Tensor] # hidden states of the answer of each row (n_i, D), to feed the decoder forward of a sub set of rows
    suppressed_tokens: list[int] # tokens forbidden at the generation ([TEXT], [BOS], [PAD]), also masked in the log-probabilities

    @property
    def nb_groups(self) -> int:
        """ Number of groups = number of prompts of the batch """
        return self.sequences.shape[0] // self.group_size

    def group_rows(self, index_group: int) -> slice:
        """ Rows of the G sequences of the prompt index_group """
        return slice(index_group * self.group_size, (index_group + 1) * self.group_size)

    def hidden_of_rows(self, rows: slice) -> Tensor:
        """ Flattened hidden states of the rows (masked_scatter of the decoder fills the [TEXT] tokens in row order) """
        return torch.cat(self.hidden_rows[rows], dim=0)


@torch.no_grad()
def generate_picto_groups(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        text_token_id: int,
        group_size: int,
        temperature: float,
        max_new_tokens: int,
        bfloat16: bool
    ) -> PictoGroups:
    """ Sample group_size picto sequences per prompt with the policy decoder (pure temperature sampling)

    Only the temperature changes the distribution: top_k=0 and top_p=1.0 disable the default filters of generate
    (top_k=50 by default), no beam / no repetition penalty, so the sampling distribution is softmax(logits / temperature),
    the one that will be used for the log-probabilities.

    [TEXT], [BOS] and [PAD] are forbidden (logit = -inf, the distribution is renormalized over the other tokens, the same
    mask is applied in completion_logprobs): a sampled [TEXT] would be taken as a placeholder of a text hidden state at
    the re-forward (and they are never targets in SFT, labels_picto = -100 on them).

    Args:
        decoder (ArDecoder): Raw module model.decoder_picto (not the DDP wrapper)
        processor (PantaProcessor): Processor (picto special tokens)
        hidden (Tensor): Output of encode_text_for_picto (N, D)
        nb_text_tokens (Tensor): Output of encode_text_for_picto (B,)
        text_token_id (int): model.config.text_token_id_picto
        group_size (int): G, sampled sequences per prompt
        temperature (float): Sampling temperature
        max_new_tokens (int): Maximum number of generated picto tokens
        bfloat16 (bool): Compute in bf16 (autocast)
    """
    return _generate_picto(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        text_token_id=text_token_id,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        do_sample=True,
        num_beams=1,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
    )


@torch.no_grad()
def generate_picto_beam_search(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        text_token_id: int,
        max_new_tokens: int,
        bfloat16: bool,
        num_beams: int = 4,
    ) -> PictoGroups:
    """ Deterministic generation for the evaluation: one picto sequence per prompt (group_size = 1) by beam search,
    same beam parameters as PantaMultiModal.generate (inference): early_stopping, length_penalty=1, no_repeat_ngram_size=2.
    [TEXT], [BOS], [PAD] are forbidden as in the training generation.
    """
    return _generate_picto(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        text_token_id=text_token_id,
        num_return_sequences=1,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        do_sample=False,
        num_beams=num_beams,
        early_stopping=True,
        length_penalty=1.0,
        no_repeat_ngram_size=2,
    )


def _generate_picto(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        text_token_id: int,
        num_return_sequences: int,
        max_new_tokens: int,
        bfloat16: bool,
        **generation_kwargs
    ) -> PictoGroups:
    """ Generation of num_return_sequences picto sequences per prompt with decoder (generation_kwargs: sampling or beam
    parameters of generate), returned as PictoGroups (group_size = num_return_sequences) """
    prompt_ids, prompt_mask = build_picto_prompt(
        nb_text_tokens,
        text_token_id=text_token_id,
        pad_token_id=processor.pad_token_id_picto,
        bos_token_id=processor.image_processor.bos_token_id
    )
    prompt_length = prompt_ids.shape[1]
    suppressed_tokens = [text_token_id, processor.image_processor.bos_token_id, processor.pad_token_id_picto]
    was_training = decoder.training
    decoder.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        # num_return_sequences / num_beams: ArDecoder._expand_inputs_for_generation repeats the hidden states of each prompt
        sequences = decoder.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            hidden_states_text=hidden,
            use_cache=True,
            num_return_sequences=num_return_sequences,
            suppress_tokens=suppressed_tokens,
            max_new_tokens=max_new_tokens,
            eos_token_id=processor.eos_token_id_picto,
            pad_token_id=processor.pad_token_id_picto,
            **generation_kwargs
        )
    decoder.train(was_training)
    completion = sequences[:, prompt_length:]
    completion_mask, finished = completion_mask_from_eos(completion, processor.eos_token_id_picto)
    attention_mask = torch.cat((prompt_mask.repeat_interleave(num_return_sequences, dim=0), completion_mask), dim=1)
    hidden_chunks = torch.split(hidden, nb_text_tokens.tolist(), dim=0)
    return PictoGroups(
        group_size=num_return_sequences,
        prompt_length=prompt_length,
        sequences=sequences,
        attention_mask=attention_mask,
        completion=completion,
        completion_mask=completion_mask,
        finished=finished,
        hidden_rows=[chunk for chunk in hidden_chunks for _ in range(num_return_sequences)],
        suppressed_tokens=suppressed_tokens,
    )


def completion_logprobs(
        decoder: ArDecoder | torch.nn.Module,
        groups: PictoGroups,
        temperature: float,
        bfloat16: bool,
        rows: slice = slice(None)
    ) -> Tensor:
    """ Log-probabilities of the sampled picto tokens under decoder: log softmax(logits / temperature) at each completion
    position (same distribution as the sampling of generate_picto_groups). One teacher forced forward on prompt + completion.

    The gradient is kept: call it under torch.no_grad() for the reference decoder (and for the old policy), and with the
    DDP wrapper of the policy for the forward that is backwarded.

    Args:
        decoder (ArDecoder | torch.nn.Module): Policy (DDP wrapper or raw module) or reference decoder
        groups (PictoGroups): Output of generate_picto_groups
        temperature (float): Sampling temperature (same as the generation)
        bfloat16 (bool): Compute in bf16 (autocast), the log softmax is done in fp32
        rows (slice, optional): Sub set of rows (micro batch). Defaults to all the rows.

    Returns:
        Tensor: (nb_rows, L) log-probabilities of groups.completion[rows], 0 after the EOS (groups.completion_mask[rows] = 0)
    """
    sequences = groups.sequences[rows]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        logits = decoder(
            input_ids=sequences,
            attention_mask=groups.attention_mask[rows],
            hidden_states_text=groups.hidden_of_rows(rows),
        ).logits
    # The logit at position t predicts the token t + 1: positions P - 1 ... P + L - 2 predict the completion
    logits = logits[:, groups.prompt_length - 1:-1, :].float() / temperature
    # Same forbidden tokens as the generation (the padding after the EOS is masked by completion_mask anyway)
    logits[:, :, groups.suppressed_tokens] = float("-inf")
    completion = sequences[:, groups.prompt_length:]
    logprobs = torch.gather(torch.log_softmax(logits, dim=-1), dim=-1, index=completion.unsqueeze(-1)).squeeze(-1)
    # After the EOS the completion is [PAD] (forbidden -> -inf): set to 0, otherwise -inf x mask 0 = nan in the loss
    return torch.where(groups.completion_mask[rows].bool(), logprobs, torch.zeros_like(logprobs))


def reference_texts_from_batch(processor: PantaProcessor, batch: dict) -> list[str]:
    """ Text that conditions the pictos of each prompt (answer tokens, labels != -100): the copied text for text2picto,
    the reference answer text_output for the combo tasks """
    return [
        processor.tokenizer.decode(labels[labels != -100].tolist(), skip_special_tokens=True).strip()
        for labels in batch["labels"]
    ]


@torch.no_grad()
def score_picto2text_likelihood(
        model: PantaMultiModal,
        processor: PantaProcessor,
        groups: PictoGroups,
        reference_texts: list[str],
        device: torch.device,
        training_type: str,
        bfloat16: bool,
        rows: slice = slice(None),
        micro_batch_size: int | None = None,
    ) -> Tensor:
    """ Score 1: can the frozen model rebuild the text from the generated pictos?

    Each generated picto sequence is put in a picto2text batch (PictoToTextInstructCollate, same prompt as the picto2text
    SFT) with the reference text of its prompt as assistant answer, and the score is the mean log-likelihood of the
    answer tokens (labels != -100) under the frozen LLM: score = 1/T sum_t log p(text_t | pictos, text_<t). Higher is better.

    A sequence without any picto (EOS sampled first) cannot be put in a picto2text batch: it gets the minimum score of
    the non empty sequences of the call (0 if they are all empty). Called per group (rows = groups.group_rows(i)), it
    is the worst score of the group, so the empty sequences get the lowest advantage of their group.

    Args:
        model (PantaMultiModal): Model (the LLM and the picto encoder are frozen)
        processor (PantaProcessor): Processor
        groups (PictoGroups): Output of generate_picto_groups
        reference_texts (list[str]): Text of each prompt (reference_texts_from_batch), row i uses reference_texts[i // G]
        device (torch.device): Device of the model
        training_type (str): config["training"]["training_type"], only used for the frozen input encoders
        bfloat16 (bool): Compute in bf16 (autocast), the log softmax is done in fp32
        rows (slice, optional): Rows to score, e.g. one group groups.group_rows(i). Defaults to all the rows.
        micro_batch_size (int | None, optional): Rows per LLM forward (memory of the logits). Defaults to G.

    Returns:
        Tensor: (nb rows,) score of each generated sequence of rows, on device
    """
    assert len(reference_texts) == groups.nb_groups, f"{len(reference_texts)} reference texts for {groups.nb_groups} groups"
    micro_batch_size = micro_batch_size or groups.group_size
    # Generated pictos (special tokens removed, the EOS included) -> picto names "1234.png"
    # Absolute indices of the rows to score (row // G = index of the prompt)
    absolute_rows = list(range(groups.sequences.shape[0]))[rows]
    generated_pictos = processor.decode_picto(
        [groups.completion[row][groups.completion_mask[row].bool()].tolist() for row in absolute_rows],
        remove_special_token=True
    )
    nb_rows = len(generated_pictos)
    scores = torch.full((nb_rows,), float("nan"), device=device)
    # Local indices (in 0 .. nb_rows - 1) of the sequences with at least one picto
    rows_non_empty = [index for index in range(nb_rows) if len(generated_pictos[index]) > 0]
    collate = PictoToTextInstructCollate()
    for start in range(0, len(rows_non_empty), micro_batch_size):
        micro_rows = rows_non_empty[start:start + micro_batch_size]
        batch = collate(
            [
                {
                    "pictos_path_input": generated_pictos[index],
                    "text_output": reference_texts[absolute_rows[index] // groups.group_size],
                    "task": AvailableTasks.PICTO2TEXT,
                }
                for index in micro_rows
            ],
            processor
        )
        batch.pop("task")
        labels = batch.pop("labels").to(device)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
            logits = model.text_model(training_type=training_type, **batch).logits
        # The logit at position t predicts the token t + 1, only the answer positions are kept (memory: vocab of the LLM)
        targets = labels[:, 1:]
        mask = targets != -100
        logprobs_tokens = torch.log_softmax(logits[:, :-1][mask].float(), dim=-1).gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
        # Mean over the answer tokens of each row
        index_row = torch.arange(len(micro_rows), device=device).unsqueeze(1).expand_as(mask)[mask]
        sum_logprobs = torch.zeros(len(micro_rows), device=device).index_add_(0, index_row, logprobs_tokens)
        scores[torch.tensor(micro_rows, device=device)] = sum_logprobs / mask.sum(dim=1).clamp(min=1)
        del logits, logprobs_tokens
    # Empty sequences: worst score of the call
    if len(rows_non_empty) < nb_rows:
        worst = scores[~torch.isnan(scores)].min() if rows_non_empty else torch.zeros((), device=device)
        scores = torch.where(torch.isnan(scores), worst, scores)
    return scores


def score_picto_length(groups: PictoGroups, rows: slice = slice(None)) -> Tensor:
    """ Score 2: minus the length of the generated picto sequence (number of pictos, the EOS is not counted).
    Shorter is better. A sequence truncated at max_new_tokens (no EOS) counts all its tokens, so it gets the lowest score.

    Args:
        groups (PictoGroups): Output of generate_picto_groups
        rows (slice, optional): Rows to score, e.g. one group groups.group_rows(i). Defaults to all the rows.

    Returns:
        Tensor: (nb rows,) score of each generated sequence of rows (float, same device as groups)
    """
    nb_pictos = groups.completion_mask[rows].sum(dim=1) - groups.finished[rows].long()
    return -nb_pictos.float()


def load_schematic_table(processor: PantaProcessor, path_arasaac_metadata: str, device: torch.device) -> Tensor:
    """ Table picto vocabulary id -> schematic flag of ARASAAC (arasaac_en.json, "schematic": simplified / iconic drawing,
    frontal view, no decor), loaded once at the start of the training. The special tokens are False (never counted).

    Returns:
        Tensor: (vocab size,) bool
    """
    with open(path_arasaac_metadata) as file:
        schematic_by_arasaac_id = {entry["_id"]: entry["schematic"] for entry in json.load(file)}
    id2picto = processor.image_processor.id2picto
    table = torch.zeros(len(id2picto), dtype=torch.bool)
    missing = []
    for index, picto in id2picto.items():
        if index in processor.image_processor.id_special_token:
            continue
        arasaac_id = int(picto.removesuffix(".png"))
        if arasaac_id not in schematic_by_arasaac_id:
            missing.append(arasaac_id)
            continue
        table[index] = schematic_by_arasaac_id[arasaac_id]
    assert not missing, f"{len(missing)} pictos of the vocabulary are not in {path_arasaac_metadata}, e.g. {missing[:5]}"
    return table.to(device)


def score_style_unified(groups: PictoGroups, schematic_table: Tensor, special_token_ids: list[int], rows: slice = slice(None)) -> Tensor:
    """ Score 3: unified style of the generated sequence, without imposing which one (the model chooses):
    score = max(p, 1 - p) with p the proportion of schematic pictos of the sequence.
    1 = a single style (all schematic or all non schematic), 0.5 = half / half (worst).
    A sequence without any picto gets 0.5 (worst score, it is already penalized by the picto2text score).

    Args:
        groups (PictoGroups): Output of generate_picto_groups
        schematic_table (Tensor): Output of load_schematic_table (vocab size,) bool
        special_token_ids (list[int]): Ids of the picto special tokens (processor.image_processor.id_special_token), not counted
        rows (slice, optional): Rows to score, e.g. one group groups.group_rows(i). Defaults to all the rows.

    Returns:
        Tensor: (nb rows,) score of each generated sequence of rows, in [0.5, 1]
    """
    completion = groups.completion[rows]
    is_picto = groups.completion_mask[rows].bool() & ~torch.isin(completion, torch.tensor(special_token_ids, device=completion.device))
    nb_pictos = is_picto.sum(dim=1)
    nb_schematic = (schematic_table.to(completion.device)[completion] & is_picto).sum(dim=1)
    proportion = nb_schematic.float() / nb_pictos.clamp(min=1)
    score = torch.maximum(proportion, 1 - proportion)
    return torch.where(nb_pictos > 0, score, torch.full_like(score, 0.5))


def normalize_group_scores(scores: Tensor, min_std: float = 1e-6) -> tuple[Tensor, bool]:
    """ Normalize the scores of one group (the G sequences of a prompt): (scores - mean) / std, the "advantage" of this score.

    If the score has no variability in the group (std <= min_std, e.g. every sequence has the same length, or the same
    style), it does not tell which sequence is better: it is not taken into account (zeros), instead of dividing by ~0.

    Args:
        scores (Tensor): (G,) scores of the group
        min_std (float, optional): Below this std the score is considered constant. Defaults to 1e-6.

    Returns:
        tuple[Tensor, bool]: normalized scores (G,) (zeros if constant) and whether the score is used (has variability)
    """
    assert scores.numel() >= 2, "At least 2 sequences per group are needed to normalize (group_size >= 2)"
    std = scores.std()
    if std <= min_std:
        return torch.zeros_like(scores), False
    return (scores - scores.mean()) / std, True


def sequence_logprobs(token_logprobs: Tensor, completion_mask: Tensor) -> Tensor:
    """ Log-probability of each generated picto sequence: log p(sequence) = sum_t log p(picto_t | pictos_<t, text),
    over the completion tokens up to the first EOS included (completion_mask).

    Args:
        token_logprobs (Tensor): (nb rows, L) output of completion_logprobs
        completion_mask (Tensor): (nb rows, L) groups.completion_mask[rows]

    Returns:
        Tensor: (nb rows,) log-probability of each sequence (keeps the gradient of token_logprobs)
    """
    return (token_logprobs * completion_mask).sum(dim=1)


@torch.no_grad()
def evaluate_grpo(
        model: PantaMultiModal,
        processor: PantaProcessor,
        dataloader,
        device: torch.device,
        training_type: str,
        schematic_table: Tensor,
        max_new_tokens: int,
        bfloat16: bool,
        rank: int,
        world_size: int,
        add_suffix: str = "eval",
        num_beams: int = 4,
    ) -> dict[str, float]:
    """ Evaluation of the picto decoder: one picto sequence per prompt by beam search (num_beams), and the mean of the three
    raw scores (no normalization) over the dataset: picto2text log-likelihood, length (minus the number of pictos), unified style.

    The dataloader (val / eval_train, built with world_size=1) gives the same batches on every rank: the batches are
    split between the ranks (batch i on rank i % world_size), the sums are then all-reduced. Collective: every rank must call it.

    Returns:
        dict[str, float]: {add_suffix}_score_picto2text, {add_suffix}_score_length, {add_suffix}_score_style, {add_suffix}_nb_samples
    """
    sums = torch.zeros(4, device=device) # picto2text, length, style, nb samples
    for index_batch, batch in enumerate(dataloader):
        if index_batch % world_size != rank:
            continue
        batch.pop("task")
        batch = {key: value.to(device) for key, value in batch.items()}
        hidden, nb_text_tokens = encode_text_for_picto(model, batch, training_type=training_type, bfloat16=bfloat16)
        groups = generate_picto_beam_search(
            decoder=model.decoder_picto,
            processor=processor,
            hidden=hidden,
            nb_text_tokens=nb_text_tokens,
            text_token_id=model.config.text_token_id_picto,
            max_new_tokens=max_new_tokens,
            bfloat16=bfloat16,
            num_beams=num_beams,
        )
        scores_picto2text = score_picto2text_likelihood(
            model=model,
            processor=processor,
            groups=groups,
            reference_texts=reference_texts_from_batch(processor, batch),
            device=device,
            training_type=training_type,
            bfloat16=bfloat16,
            micro_batch_size=len(nb_text_tokens),
        )
        sums[0] += scores_picto2text.sum()
        sums[1] += score_picto_length(groups).sum()
        sums[2] += score_style_unified(groups, schematic_table, special_token_ids=processor.image_processor.id_special_token).sum()
        sums[3] += len(nb_text_tokens)
        del hidden, groups
    torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
    nb_samples = sums[3].clamp(min=1)
    return {
        f"{add_suffix}_score_picto2text": (sums[0] / nb_samples).item(),
        f"{add_suffix}_score_length": (sums[1] / nb_samples).item(),
        f"{add_suffix}_score_style": (sums[2] / nb_samples).item(),
        f"{add_suffix}_nb_samples": sums[3].item(),
    }


def save_decoder_picto(model: PantaMultiModal, name_to_save: str) -> None:
    """ Save only the decoder_picto weights (the only trained module), in fp32, with the keys of the full model
    ("decoder_picto.*"): reloadable on top of the full model with model.load_model_safetensors (not strict).
    The tied lm_head is not saved (safetensors refuses shared tensors), it is re-tied at loading as in save_model_safetensors.
    """
    state_dict = {
        f"decoder_picto.{key}": value.detach().to("cpu", torch.float32 if value.is_floating_point() else value.dtype).contiguous()
        for key, value in model.decoder_picto.state_dict().items()
        if f"decoder_picto.{key}" not in model._tied_weights_keys
    }
    save_file(state_dict, f"{name_to_save}.safetensors")
