""" Utils of the picto GRPO v6 (training_grpo_ddp_picto_text.py). The previous GRPO (utils_grpo.py,
training_grpo_ddp_picto.py) is kept unchanged, only its generic pieces are reused here.

Changes compared to training_grpo_ddp_picto.py:
    - no question picto rule (question_picto) anymore,
    - the picto2text score (frozen LLM fed with the picto images) is replaced by a text2text score: each generated picto
      is described with text only, and the frozen LLM (text_model of the checkpoint, without system prompt) scores the
      reference text in teacher forcing:
          [INST]Écris la phrase en français représentée par la suite de pictogrammes suivante (...) : d1 ; d2 ; ...[/INST]<phrase></s>
          score = 1/T sum_t log p(phrase_t | descriptions, phrase_<t)   (tokens of <phrase></s>)
      Description of a picto: "lemma (description)" if its lemma is a noun or a verb (ARASAAC keyword of type 1, 2 or 3
      equal to the lemma in arasaac_en.json), with the description of descriptions_cleaned.json (indexed by ARASAAC id),
      the lemma alone otherwise (or if the picto is not in vocab_picto.json),
    - the style score is removed and the picto2text score of v5 (frozen LLM fed with the picto images, utils_grpo.py) is
      kept next to the text2text score: text2text is blind to the pictos sharing a lemma without description (adjectives,
      adverbs, pronouns, ...), picto2text sees the images. In the logs, the controls get both scores,
    - the EOS is forbidden right after a picto whose lemma is "and" / "or" (generation, log-probabilities and evaluation):
      a sequence can not end on a conjunction (truncated sentence). A sequence truncated at max_new_tokens can still end on it.
"""
import json
from pathlib import Path

import random

import torch
from torch import Tensor
from transformers import LogitsProcessor, LogitsProcessorList

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import PictoToTextInstructCollate
from panta_gen.model.ar_decoder import ArDecoder
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils_grpo import (
    PictoGroups,
    _generate_picto,
    encode_text_for_picto,
    picto_counts,
    reference_texts_from_batch,
    sample_text_answers,
    score_picto2text_likelihood,
    use_sampled_text_answer,
)

PROMPT_TEXT2TEXT_SCORE = "Écris la phrase en français représentée par la suite de pictogrammes suivante (lemme et description de chaque pictogramme, dans l'ordre) : "
SEPARATOR_DESCRIPTIONS = " ; "
# ARASAAC keyword types: 1 proper noun, 2 common noun, 3 verb, 4 adjective / adverb, 5 social content, 6 miscellaneous
DESCRIBED_TYPES = (1, 2, 3) # nouns, verbs
# Pictos with an ARASAAC category containing this word (personal, possessive, demonstrative, indefinite, interrogative
# pronouns) keep the lemma alone, even when their keyword type is described (the personal pronouns have type 1)
PRONOUN_CATEGORY = "pronoun"
# v7: a picto is a pronoun if it has an ARASAAC pronoun category AND its lemma (vocab_picto.json, case insensitive) is in
# this explicit list. The categories alone also contain non-pronouns ("be", "where", "how", "when", "why", "with you",
# "no"), the lemmas alone hit homographs (letter "I", "mine" the pit, "WHO", "that" conjunction, "some" article)
PRONOUN_LEMMAS = frozenset({
    "i", "you", "he", "she", "it", "we", "us", "they",                     # personal
    "my", "your", "his", "our", "ours", "theirs",                          # possessive
    "this", "that", "that one", "these", "those",                          # demonstrative
    "all", "any", "some", "somebody", "everybody", "none", "nothing",      # indefinite
    "who", "what", "which?",                                               # interrogative
})
PRONOUN_SOURCES = ("arasaac_category", "lemma_list")
# Lemmas after which the EOS is forbidden (a sequence can not end on a conjunction)
DEFAULT_NO_EOS_AFTER_LEMMAS = ("and", "or")


def default_path_vocab() -> str:
    return str(Path(__file__).resolve().parent.parent / "processor" / "vocab_picto.json")


def pronoun_arasaac_ids(metadata: list[dict], pronoun_source: str = "arasaac_category", path_vocab: str | None = None) -> set[int]:
    """ ARASAAC ids of the pronouns.
    pronoun_source "arasaac_category" (v6): one category of arasaac_en.json contains PRONOUN_CATEGORY,
    "lemma_list" (v7): the same ids restricted to the pictos whose lemma in vocab_picto.json is in PRONOUN_LEMMAS """
    assert pronoun_source in PRONOUN_SOURCES, f"pronoun_source {pronoun_source} not in {PRONOUN_SOURCES}"
    category_ids = {entry["_id"] for entry in metadata if any(PRONOUN_CATEGORY in category.lower() for category in entry.get("categories", []))}
    if pronoun_source == "arasaac_category":
        return category_ids
    with open(path_vocab or default_path_vocab()) as file:
        return {entry["id_arasaac"] for entry in json.load(file) if entry["lemma"].strip().lower() in PRONOUN_LEMMAS} & category_ids


def load_pronoun_table(processor: PantaProcessor, path_arasaac_metadata: str, device: torch.device, pronoun_source: str = "arasaac_category") -> Tensor:
    """ Table picto vocabulary id -> is a pronoun (pronoun_arasaac_ids), special tokens False. Used for the mean_pronouns
    statistic and, with length_exclude_pronouns, to not count the pronouns in the length score (score_picto_length_v6)

    Returns:
        Tensor: (vocab size,) bool
    """
    with open(path_arasaac_metadata) as file:
        pronoun_ids = pronoun_arasaac_ids(json.load(file), pronoun_source)
    id2picto = processor.image_processor.id2picto
    table = torch.zeros(len(id2picto), dtype=torch.bool)
    for index, picto in id2picto.items():
        if index not in processor.image_processor.id_special_token and int(picto.removesuffix(".png")) in pronoun_ids:
            table[index] = True
    return table.to(device)


def pronoun_counts(groups: PictoGroups, pronoun_table: Tensor, rows: slice = slice(None)) -> Tensor:
    """ (nb rows,) float: number of generated pronoun pictos of each row (completion up to the first EOS) """
    completion = groups.completion[rows]
    return (pronoun_table.to(completion.device)[completion] & groups.completion_mask[rows].bool()).sum(dim=1).float()


def score_picto_length_v6(groups: PictoGroups, rows: slice = slice(None), floors: Tensor | None = None, pronoun_table: Tensor | None = None) -> Tensor:
    """ utils_grpo.score_picto_length (minus the number of pictos, floored at floors) where the pronouns are not counted
    (pronoun_table, None: every picto counted): removing a pronoun is not rewarded """
    nb_pictos = picto_counts(groups, rows)
    if pronoun_table is not None:
        nb_pictos = nb_pictos - pronoun_counts(groups, pronoun_table, rows)
    if floors is not None:
        absolute_rows = torch.arange(groups.sequences.shape[0], device=nb_pictos.device)[rows]
        nb_pictos = torch.maximum(nb_pictos, floors.to(nb_pictos.device)[absolute_rows // groups.group_size])
    return -nb_pictos


def load_picto_descriptions(processor: PantaProcessor, path_arasaac_metadata: str, path_descriptions: str, path_vocab: str | None = None, pronoun_source: str = "arasaac_category") -> list[str | None]:
    """ Text description of each picto of the vocabulary (index = picto token id), loaded once at the start of the training.

    vocab_picto.json gives the lemma of each ARASAAC id. "lemma (description)" if one ARASAAC keyword equal to the lemma
    (case insensitive) has a type in DESCRIBED_TYPES (description of descriptions_cleaned.json), the lemma alone otherwise
    (no such keyword, a pronoun of pronoun_arasaac_ids(pronoun_source), or no description). Special tokens: None (never described).

    Returns:
        list[str | None]: (vocab size,) description of each picto token id
    """
    path_vocab = path_vocab or default_path_vocab()
    with open(path_vocab) as file:
        lemma_by_arasaac_id = {entry["id_arasaac"]: entry["lemma"] for entry in json.load(file)}
    with open(path_arasaac_metadata) as file:
        metadata = json.load(file)
    keywords_by_arasaac_id = {entry["_id"]: entry.get("keywords", []) for entry in metadata}
    pronoun_ids = pronoun_arasaac_ids(metadata, pronoun_source, path_vocab)
    with open(path_descriptions) as file:
        description_by_arasaac_id = {int(key): value for key, value in json.load(file).items()}
    id2picto = processor.image_processor.id2picto
    descriptions: list[str | None] = [None] * len(id2picto)
    for index, picto in id2picto.items():
        if index in processor.image_processor.id_special_token:
            continue
        arasaac_id = int(picto.removesuffix(".png"))
        lemma = lemma_by_arasaac_id.get(arasaac_id)
        if lemma is None: # not in the vocab file: fall back on the ARASAAC id (should not happen)
            descriptions[index] = str(arasaac_id)
            continue
        is_described = arasaac_id not in pronoun_ids and any(
            keyword.get("keyword", "").strip().lower() == lemma.strip().lower() and keyword.get("type") in DESCRIBED_TYPES
            for keyword in keywords_by_arasaac_id.get(arasaac_id, [])
        )
        description = description_by_arasaac_id.get(arasaac_id)
        descriptions[index] = f"{lemma} ({description.strip()})" if is_described and description else lemma
    return descriptions


def lemma_token_ids(processor: PantaProcessor, lemmas: tuple[str, ...], path_vocab: str | None = None) -> list[int]:
    """ Picto token ids whose lemma (vocab_picto.json) is in lemmas (e.g. every drawing of "and" / "or") """
    path_vocab = path_vocab or str(Path(__file__).resolve().parent.parent / "processor" / "vocab_picto.json")
    with open(path_vocab) as file:
        arasaac_ids = [entry["id_arasaac"] for entry in json.load(file) if entry["lemma"].strip().lower() in lemmas]
    token_ids = [processor.image_processor.picto2id[f"{arasaac_id}.png"] for arasaac_id in arasaac_ids]
    assert token_ids, f"No picto with a lemma in {lemmas}"
    return token_ids


class NoEosAfterTokensLogitsProcessor(LogitsProcessor):
    """ EOS forbidden when the last token of the sequence is one of token_ids (generation, sampling or beam search) """
    def __init__(self, token_ids: list[int], eos_token_id: int):
        self.token_ids = token_ids
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        after = torch.isin(input_ids[:, -1], torch.tensor(self.token_ids, device=input_ids.device))
        if after.any():
            scores = scores.clone()
            scores[after, self.eos_token_id] = float("-inf")
        return scores


def _logits_processor(no_eos_after_tokens: tuple[int, ...], eos_token_id: int) -> dict:
    if not no_eos_after_tokens:
        return {}
    return {"logits_processor": LogitsProcessorList([NoEosAfterTokensLogitsProcessor(list(no_eos_after_tokens), eos_token_id)])}


@torch.no_grad()
def generate_picto_groups_v6(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        text_token_id: int,
        group_size: int,
        temperature: float,
        max_new_tokens: int,
        bfloat16: bool,
        min_new_tokens: int = 0,
        no_eos_after_tokens: tuple[int, ...] = (),
    ) -> PictoGroups:
    """ utils_grpo.generate_picto_groups (pure temperature sampling) without the question picto rule, with the EOS
    forbidden after no_eos_after_tokens. completion_logprobs_v6 must be called with the same no_eos_after_tokens """
    return _generate_picto(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        text_token_id=text_token_id,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        min_new_tokens=min_new_tokens,
        do_sample=True,
        num_beams=1,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        **_logits_processor(no_eos_after_tokens, processor.eos_token_id_picto),
    )


@torch.no_grad()
def generate_picto_beam_search_v6(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        text_token_id: int,
        max_new_tokens: int,
        bfloat16: bool,
        num_beams: int = 4,
        min_new_tokens: int = 0,
        no_eos_after_tokens: tuple[int, ...] = (),
    ) -> PictoGroups:
    """ utils_grpo.generate_picto_beam_search (evaluation) with the EOS forbidden after no_eos_after_tokens """
    return _generate_picto(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        text_token_id=text_token_id,
        num_return_sequences=1,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        min_new_tokens=min_new_tokens,
        do_sample=False,
        num_beams=num_beams,
        early_stopping=True,
        length_penalty=1.0,
        no_repeat_ngram_size=2,
        **_logits_processor(no_eos_after_tokens, processor.eos_token_id_picto),
    )


def completion_logprobs_v6(
        decoder: ArDecoder | torch.nn.Module,
        groups: PictoGroups,
        temperature: float,
        bfloat16: bool,
        rows: slice = slice(None),
        no_eos_after_tokens: tuple[int, ...] = (),
    ) -> Tensor:
    """ utils_grpo.completion_logprobs with the same distribution as generate_picto_groups_v6: [TEXT] / [BOS] / [PAD]
    forbidden, EOS forbidden on the first min_new_tokens positions and right after a token of no_eos_after_tokens.
    Keeps the gradient (call it under torch.no_grad() for the reference decoder).

    Returns:
        Tensor: (nb_rows, L) log-probabilities of groups.completion[rows], 0 after the EOS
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
    logits[:, :, groups.suppressed_tokens] = float("-inf")
    if groups.min_new_tokens > 0:
        logits[:, :groups.min_new_tokens, groups.eos_token_id] = float("-inf")
    if no_eos_after_tokens:
        # Previous token of each completion position: sequences[:, P - 1 + t] (BOS for t = 0)
        previous = sequences[:, groups.prompt_length - 1:-1]
        after = torch.isin(previous, torch.tensor(no_eos_after_tokens, device=previous.device))
        logits[..., groups.eos_token_id] = logits[..., groups.eos_token_id].masked_fill(after, float("-inf"))
    completion = sequences[:, groups.prompt_length:]
    logprobs = torch.gather(torch.log_softmax(logits, dim=-1), dim=-1, index=completion.unsqueeze(-1)).squeeze(-1)
    # After the EOS the completion is [PAD] (forbidden -> -inf): set to 0, otherwise -inf x mask 0 = nan in the loss
    return torch.where(groups.completion_mask[rows].bool(), logprobs, torch.zeros_like(logprobs))


def descriptions_of_rows(groups: PictoGroups, descriptions: list[str | None], rows: slice = slice(None)) -> list[list[str]]:
    """ Descriptions of the generated pictos of each row (special tokens, EOS included, removed), in order """
    completion = groups.completion[rows]
    mask = groups.completion_mask[rows].bool()
    return [
        [descriptions[token] for token in completion[index][mask[index]].tolist() if descriptions[token] is not None]
        for index in range(completion.shape[0])
    ]


def build_text2text_prompt(picto_descriptions: list[str]) -> str:
    """ User prompt of the text2text score (without [INST]) """
    return PROMPT_TEXT2TEXT_SCORE + SEPARATOR_DESCRIPTIONS.join(picto_descriptions)


@torch.no_grad()
def score_text2text_likelihood(
        model: PantaMultiModal,
        processor: PantaProcessor,
        groups: PictoGroups,
        descriptions: list[str | None],
        reference_texts: list[str],
        device: torch.device,
        training_type: str,
        bfloat16: bool,
        rows: slice = slice(None),
        micro_batch_size: int | None = None,
    ) -> Tensor:
    """ Score 1 (v6): can the frozen LLM rebuild the text from the text descriptions of the generated pictos?

    Each row becomes [INST]Écris la phrase en français ... : d1 ; d2 ; ...[/INST]<reference text></s> (no system prompt,
    apply_chat_template), and the score is the mean log-likelihood of the answer tokens (<reference text></s>, after the
    last [/INST]) under the frozen text_model, in teacher forcing. Higher is better. A sequence without any picto is
    scored with an empty list of lemmas (no special case).

    Args:
        model (PantaMultiModal): Model (text_model frozen)
        processor (PantaProcessor): Processor
        groups (PictoGroups): Generated picto sequences
        descriptions (list[str | None]): Output of load_picto_descriptions
        reference_texts (list[str]): Text of each prompt, row i uses reference_texts[i // G]
        device (torch.device): Device of the model
        training_type (str): config["training"]["training_type"]
        bfloat16 (bool): Compute in bf16 (autocast), the log softmax is done in fp32
        rows (slice, optional): Rows to score. Defaults to all the rows.
        micro_batch_size (int | None, optional): Rows per LLM forward. Defaults to G.

    Returns:
        Tensor: (nb rows,) score of each sequence of rows, on device
    """
    assert len(reference_texts) == groups.nb_groups, f"{len(reference_texts)} reference texts for {groups.nb_groups} groups"
    absolute_rows = list(range(groups.sequences.shape[0]))[rows]
    return score_text2text_descriptions(
        model=model,
        processor=processor,
        rows_descriptions=descriptions_of_rows(groups, descriptions, rows),
        rows_texts=[reference_texts[row // groups.group_size] for row in absolute_rows],
        device=device,
        training_type=training_type,
        bfloat16=bfloat16,
        micro_batch_size=micro_batch_size or groups.group_size,
    )


@torch.no_grad()
def score_text2text_descriptions(
        model: PantaMultiModal,
        processor: PantaProcessor,
        rows_descriptions: list[list[str]],
        rows_texts: list[str],
        device: torch.device,
        training_type: str,
        bfloat16: bool,
        micro_batch_size: int,
    ) -> Tensor:
    """ Text2text score of lists of picto descriptions (score_text2text_likelihood without PictoGroups): mean
    log-likelihood of rows_texts[i] given the prompt built from rows_descriptions[i]

    Returns:
        Tensor: (len(rows_descriptions),) score of each row, on device
    """
    texts = [
        processor.apply_chat_template(
            inputs=[
                {"role": "user", "content": [{"type": "text", "text": build_text2text_prompt(row_descriptions)}]},
                {"role": "assistant", "content": [{"type": "text", "text": row_text}]},
            ],
            system_prompt=None,
        )[0]
        for row_descriptions, row_text in zip(rows_descriptions, rows_texts, strict=True)
    ]
    inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
    scores = torch.empty(len(texts), device=device)
    for start in range(0, len(texts), micro_batch_size):
        encoding = processor(
            text=texts[start:start + micro_batch_size],
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True,
        )
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        # Answer tokens: after the last [/INST], not padding
        labels = input_ids.clone()
        for index, ids in enumerate(labels):
            inst_end = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[index, :inst_end + 1] = -100
        labels[attention_mask == 0] = -100
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
            logits = model.text_model(training_type=training_type, input_ids=input_ids, attention_mask=attention_mask).logits
        targets = labels[:, 1:]
        mask = targets != -100
        logprobs_tokens = torch.log_softmax(logits[:, :-1][mask].float(), dim=-1).gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
        index_row = torch.arange(input_ids.shape[0], device=device).unsqueeze(1).expand_as(mask)[mask]
        sum_logprobs = torch.zeros(input_ids.shape[0], device=device).index_add_(0, index_row, logprobs_tokens)
        scores[start:start + input_ids.shape[0]] = sum_logprobs / mask.sum(dim=1).clamp(min=1)
        del logits, logprobs_tokens
    return scores


def picto_tokens_of_rows(groups: PictoGroups, rows: slice = slice(None)) -> list[list[int]]:
    """ Generated picto token ids of each row (completion up to the first EOS included), in order """
    completion = groups.completion[rows]
    mask = groups.completion_mask[rows].bool()
    return [completion[index][mask[index]].tolist() for index in range(completion.shape[0])]


def reference_picto_tokens(batch: dict) -> list[list[int]]:
    """ Reference picto token ids of each prompt of the batch (labels_picto != -100, EOS included) """
    return [labels[labels != -100].tolist() for labels in batch["labels_picto"]]


def describe_tokens(tokens: list[int], descriptions: list[str | None], id2picto: dict) -> dict:
    """ Readable view of a picto sequence for the sample logs: ARASAAC ids, lemmas and descriptions (special tokens removed) """
    kept = [token for token in tokens if descriptions[token] is not None]
    return {
        "arasaac_ids": [int(str(id2picto[token]).removesuffix(".png")) for token in kept],
        "lemmas": [descriptions[token].split(" (", 1)[0] for token in kept],
        "descriptions": [descriptions[token] for token in kept],
    }


@torch.no_grad()
def control_scores(
        model: PantaMultiModal,
        processor: PantaProcessor,
        reference_tokens: list[int],
        text: str,
        descriptions: list[str | None],
        device: torch.device,
        training_type: str,
        bfloat16: bool,
        seed: int = 0,
    ) -> dict[str, float]:
    """ Text2text and picto2text scores of three controls of a prompt (sample logs, viability of the reward): the reference
    pictos, the same pictos shuffled (sensitivity to the order) and an empty list (prior of the LLM on the text alone,
    text2text only: picto2text can not score an empty sequence). A useful reward should give reference > shuffled > empty,
    and the generated sequences should be compared to these values """
    tokens = [token for token in reference_tokens if descriptions[token] is not None]
    shuffled_tokens = list(tokens)
    random.Random(seed).shuffle(shuffled_tokens)
    scores = score_text2text_descriptions(
        model=model,
        processor=processor,
        rows_descriptions=[[descriptions[token] for token in tokens], [descriptions[token] for token in shuffled_tokens], []],
        rows_texts=[text] * 3,
        device=device,
        training_type=training_type,
        bfloat16=bfloat16,
        micro_batch_size=3,
    ).tolist()
    scores_picto2text = score_picto2text_tokens(model, processor, [tokens, shuffled_tokens], [text] * 2, device, training_type, bfloat16)
    return {
        "text2text_reference": scores[0], "text2text_reference_shuffled": scores[1], "text2text_empty": scores[2],
        "picto2text_reference": scores_picto2text[0], "picto2text_reference_shuffled": scores_picto2text[1],
    }


@torch.no_grad()
def score_picto2text_tokens(
        model: PantaMultiModal,
        processor: PantaProcessor,
        rows_tokens: list[list[int]],
        rows_texts: list[str],
        device: torch.device,
        training_type: str,
        bfloat16: bool,
    ) -> list[float | None]:
    """ Picto2text score (utils_grpo.score_picto2text_likelihood) of lists of picto token ids instead of PictoGroups (controls
    of the sample logs): mean log-likelihood of rows_texts[i] given the images of the pictos rows_tokens[i], same collate
    and prompt as the picto2text SFT. None for a row without any picto (it can not be put in a picto2text batch) """
    rows_pictos = processor.decode_picto(rows_tokens, remove_special_token=True)
    rows_non_empty = [index for index, pictos in enumerate(rows_pictos) if len(pictos) > 0]
    scores: list[float | None] = [None] * len(rows_pictos)
    if not rows_non_empty:
        return scores
    batch = PictoToTextInstructCollate()(
        [
            {"pictos_path_input": rows_pictos[index], "text_output": rows_texts[index], "task": AvailableTasks.PICTO2TEXT}
            for index in rows_non_empty
        ],
        processor
    )
    batch.pop("task")
    labels = batch.pop("labels").to(device)
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        logits = model.text_model(training_type=training_type, **batch).logits
    targets = labels[:, 1:]
    mask = targets != -100
    logprobs_tokens = torch.log_softmax(logits[:, :-1][mask].float(), dim=-1).gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
    index_row = torch.arange(len(rows_non_empty), device=device).unsqueeze(1).expand_as(mask)[mask]
    sum_logprobs = torch.zeros(len(rows_non_empty), device=device).index_add_(0, index_row, logprobs_tokens)
    for index, score in zip(rows_non_empty, (sum_logprobs / mask.sum(dim=1).clamp(min=1)).tolist(), strict=True):
        scores[index] = score
    return scores


def ends_with_tokens(groups: PictoGroups, token_ids: tuple[int, ...], rows: slice = slice(None)) -> Tensor:
    """ (nb rows,) bool: the last picto of the sequence (before the EOS, or the last token if truncated) is in token_ids """
    completion = groups.completion[rows]
    mask = groups.completion_mask[rows]
    finished = groups.finished[rows]
    nb_pictos = mask.sum(dim=1) - finished.long()
    last = completion.gather(1, (nb_pictos - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
    return (nb_pictos > 0) & torch.isin(last, torch.tensor(token_ids, device=completion.device))


@torch.no_grad()
def evaluate_grpo_v6(
        model: PantaMultiModal,
        processor: PantaProcessor,
        dataloader,
        device: torch.device,
        training_type: str,
        descriptions: list[str | None],
        max_new_tokens: int,
        bfloat16: bool,
        rank: int,
        world_size: int,
        add_suffix: str = "eval",
        num_beams: int = 4,
        sample_text_answer: dict | None = None,
        min_new_tokens: int = 0,
        no_eos_after_tokens: tuple[int, ...] = (),
        pronoun_table: Tensor | None = None,
        length_exclude_pronouns: bool = False,
        sample_records: list | None = None,
        nb_samples_per_task: int = 0,
    ) -> dict[str, float]:
    """ utils_grpo.evaluate_grpo with the text2text and picto2text scores (no style), no question picto rule, and the EOS
    forbidden after no_eos_after_tokens. Collective: every rank must call it.
    sample_records (rank 0 only, pass None on the others): filled with up to nb_samples_per_task readable samples per task
    (text, generated pictos, scores, control scores of the reference pictos, see control_scores).

    Returns:
        dict[str, float]: {add_suffix}_score_text2text, _score_picto2text, _score_length, _frac_empty, _frac_end_conjunction,
        _frac_truncated, _mean_length (raw number of pictos), _mean_pronouns, _nb_samples, and the same per task
    """
    names = ("score_text2text", "score_picto2text", "score_length", "frac_empty", "frac_end_conjunction", "frac_truncated", "mean_length", "mean_pronouns", "nb_samples")
    task_names = sorted({task.value.name for task in AvailableTasks})
    sums = torch.zeros((1 + len(task_names), len(names)), device=device)
    nb_logged_by_task: dict[str, int] = {}
    for index_batch, batch in enumerate(dataloader):
        if index_batch % world_size != rank:
            continue
        task = batch.pop("task")
        batch = {key: value.to(device) for key, value in batch.items()}
        # Reference pictos before the answer is replaced: they match the reference text, not a generated answer
        reference_tokens = reference_picto_tokens(batch) if sample_records is not None and "labels_picto" in batch else None
        sampled_answer = use_sampled_text_answer(sample_text_answer, task)
        if sampled_answer:
            batch, _ = sample_text_answers(
                model=model,
                processor=processor,
                batch=batch,
                max_new_tokens=sample_text_answer["max_new_tokens"],
                bfloat16=bfloat16,
                do_sample=False,
                num_beams=sample_text_answer["eval_num_beams"],
            )
        reference_texts = reference_texts_from_batch(processor, batch)
        hidden, nb_text_tokens = encode_text_for_picto(model, batch, training_type=training_type, bfloat16=bfloat16)
        groups = generate_picto_beam_search_v6(
            decoder=model.decoder_picto,
            processor=processor,
            hidden=hidden,
            nb_text_tokens=nb_text_tokens,
            text_token_id=model.config.text_token_id_picto,
            max_new_tokens=max_new_tokens,
            bfloat16=bfloat16,
            num_beams=num_beams,
            min_new_tokens=min_new_tokens,
            no_eos_after_tokens=no_eos_after_tokens,
        )
        scores_text2text = score_text2text_likelihood(
            model=model,
            processor=processor,
            groups=groups,
            descriptions=descriptions,
            reference_texts=reference_texts,
            device=device,
            training_type=training_type,
            bfloat16=bfloat16,
            micro_batch_size=len(nb_text_tokens),
        )
        # Empty sequences (only possible with min_new_tokens 0): worst picto2text of the batch, -10 if all are empty
        scores_picto2text = score_picto2text_likelihood(
            model=model,
            processor=processor,
            groups=groups,
            reference_texts=reference_texts,
            device=device,
            training_type=training_type,
            bfloat16=bfloat16,
            micro_batch_size=len(nb_text_tokens),
        )
        scores_length = score_picto_length_v6(groups, pronoun_table=pronoun_table if length_exclude_pronouns else None)
        nb_pictos = picto_counts(groups)
        nb_pronouns = pronoun_counts(groups, pronoun_table) if pronoun_table is not None else torch.zeros_like(nb_pictos)
        end_conjunction = ends_with_tokens(groups, no_eos_after_tokens) if no_eos_after_tokens else torch.zeros_like(scores_length, dtype=torch.bool)
        values = torch.stack([
            scores_text2text.sum(),
            scores_picto2text.sum(),
            scores_length.sum(),
            (nb_pictos == 0).float().sum(),
            end_conjunction.float().sum(),
            (~groups.finished).float().sum(),
            nb_pictos.sum(),
            nb_pronouns.sum(),
            torch.tensor(float(len(nb_text_tokens)), device=device),
        ])
        sums[0] += values
        sums[1 + task_names.index(task.value.name)] += values
        if sample_records is not None and nb_samples_per_task > 0:
            rows_tokens = picto_tokens_of_rows(groups)
            for row in range(len(reference_texts)):
                if nb_logged_by_task.get(task.value.name, 0) >= nb_samples_per_task:
                    break
                nb_logged_by_task[task.value.name] = nb_logged_by_task.get(task.value.name, 0) + 1
                record = {
                    "split": add_suffix,
                    "task": task.value.name,
                    "text": reference_texts[row],
                    "text_is_sampled_answer": sampled_answer,
                    "generated": {
                        **describe_tokens(rows_tokens[row], descriptions, processor.image_processor.id2picto),
                        "finished": bool(groups.finished[row]),
                        "text2text": scores_text2text[row].item(),
                        "picto2text": scores_picto2text[row].item(),
                        "length": scores_length[row].item(),
                    },
                }
                if reference_tokens is not None:
                    # With a generated answer (combos), the reference pictos describe the reference answer, not this text
                    record["reference"] = describe_tokens(reference_tokens[row], descriptions, processor.image_processor.id2picto)
                    record["controls"] = control_scores(model, processor, reference_tokens[row], reference_texts[row], descriptions, device, training_type, bfloat16, seed=index_batch * 1000 + row)
                sample_records.append(record)
        del hidden, groups
    torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
    metrics = {}
    for index, prefix in enumerate([add_suffix] + [f"{add_suffix}_{name}" for name in task_names]):
        nb_samples = sums[index, -1]
        if index > 0 and nb_samples == 0:
            continue
        metrics.update({f"{prefix}_{name}": (sums[index, position] / nb_samples.clamp(min=1)).item() for position, name in enumerate(names[:-1])})
        metrics[f"{prefix}_nb_samples"] = nb_samples.item()
    return metrics
