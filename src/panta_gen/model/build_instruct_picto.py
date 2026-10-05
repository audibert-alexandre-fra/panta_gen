""" Build pre_trained_weights/instruct_picto: the instruct checkpoint + the two picto input encoders.

- perceiver pooling (latent mode): gentle init, fixed by the seed (it stays frozen in full_model)
- picto id embedding (id mode): each picto starts from the mean of the LLM embeddings of its french lemma
  (processor/lemma_picto_fr.json), the special picto tokens (bos, pad, text, eos) keep the default init

Usage: python build_instruct_picto.py
"""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils import set_seed

CURRENT_PATH = Path(__file__).resolve().parent
WEIGHTS = CURRENT_PATH.parent / "pre_trained_weights"
SOURCE, TARGET = "instruct", "instruct_picto"
TEXT_MODEL_NAME = "mistralai/Ministral-3-8B-Instruct-2512"
SEED = 50


@torch.no_grad()
def init_picto_id_embedding_from_lemmas(model: PantaMultiModal, processor: PantaProcessor) -> int:
    """ picto_id_embedding[id] = mean of the LLM input embeddings of the tokens of the french lemma of the picto """
    lemmas = json.load(open(CURRENT_PATH.parent / "processor" / "lemma_picto_fr.json"))
    embed_tokens = model.text_model.language_model.embed_tokens.weight
    picto_id_embedding = model.text_model.picto_id_embedding.weight
    nb_init = 0
    for name, picto_id in processor.image_processor.picto2id.items():
        if name not in lemmas:  # special picto tokens
            continue
        # Leading space: the lemma is tokenized as a word inside a sentence; [1:] removes <s>
        token_ids = processor.tokenizer([" " + lemmas[name]])["input_ids"][0][1:]
        picto_id_embedding[picto_id] = embed_tokens[torch.tensor(token_ids)].mean(dim=0).to(picto_id_embedding.dtype)
        nb_init += 1
    return nb_init


def main() -> None:
    set_seed(SEED)
    processor = PantaProcessor(text_model_name=TEXT_MODEL_NAME)
    model = PantaMultiModal.from_pretrained(str(WEIGHTS / SOURCE), local_files_only=True, torch_dtype=torch.float32)
    nb_init = init_picto_id_embedding_from_lemmas(model, processor)
    print(f"picto id embedding: {nb_init}/{processor.vocab_size_picto} ids initialized from their lemma")
    model.to(torch.bfloat16)
    model.save_pretrained(str(WEIGHTS / TARGET))

    # Check: same weights as the source outside the picto input encoders, and the new modules are reloaded identically
    reloaded = PantaMultiModal.from_pretrained(str(WEIGHTS / TARGET), local_files_only=True, torch_dtype=torch.bfloat16)
    state_dict = reloaded.state_dict()
    with safe_open(str(WEIGHTS / SOURCE / "model.safetensors"), "pt") as f:
        keys = [k for k in f.keys() if not k.startswith("text_model.pooling_image.")]
        different = [k for k in keys if not torch.equal(f.get_tensor(k).to(torch.bfloat16), state_dict[k])]
    assert not different, f"Weights changed: {different[:5]}"
    for module in ("pooling_image", "picto_id_embedding"):
        for name, param in getattr(model.text_model, module).state_dict().items():
            assert torch.equal(param, getattr(reloaded.text_model, module).state_dict()[name]), f"{module}.{name}"
    print(f"Saved {WEIGHTS / TARGET}: {len(keys)} weights identical to {SOURCE}, perceiver and picto id embedding reloaded identically")


if __name__ == "__main__":
    main()
