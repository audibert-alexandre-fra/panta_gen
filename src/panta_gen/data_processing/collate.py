from panta_gen.data_processing.base_collate import PantaCollate
from typing_extensions import override

from panta_gen.processor.base_processor import PantaProcessor


class TextToPictoCollate(PantaCollate):

    @override
    def __call__(self, batch, processor: PantaProcessor):
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[single_input["text"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        picto_output_encoding = processor.encode_picto(
            images=[single_input["pictos_path"] for single_input in batch],
            add_special_text_token=batch_enc['attention_mask'].sum(dim=1).tolist())
        batch_enc.update(picto_output_encoding)
        return batch_enc


class PictoToTextCollate(PantaCollate):
    @override
    def __call__(self, batch, processor: PantaProcessor):
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[ "[IMG]"* len(single_input["pictos_path"]) + single_input["text"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        return batch_enc
        
        