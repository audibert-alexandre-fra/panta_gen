from transformers import Mistral3ForConditionalGeneration, FineGrainedFP8Config
from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend
import torch
from panta_gen.model.model import PantaMultiModal
from pathlib import Path

from panta_gen.read_config import read_config


def test_instruct_model(model_instruct):
    model_id = "mistralai/Ministral-3-8B-Instruct-2512"
    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=FineGrainedFP8Config(dequantize=True)
    )
    # model_panta.init_from_pretrained(
    #     name_text_model=config["model"]["text_model"]["name"],
    #     name_audio_model=config["model"]["audio_model"]["name"]
    # )

    # print(torch.allclose(
    #     model_panta.text_model.lm_head.weight.data.float(),
    #     model.lm_head.weight.data.float()
    # ))

    # print(model)

    # print(model_panta.text_model.language_model.embed_tokens.weight.data.float()[:3, :3])
    # print(model.model.language_model.embed_tokens.weight.data.float()[:3, :3])


    # print(model_panta.text_model.lm_head.weight.data.float()[:3, :3])
    # print(model.lm_head.weight.data.float()[:3, :3])

    # print(model.lm_head.bias)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Copie la phrase: Bonjour Alexandre",
                },
            ],
        },
    ]
    tokenizer = MistralCommonBackend.from_pretrained(model_id)
    expected_answer = "Bonjour Alexandre"

    # 1. Prompt avec chat template (IMPORTANT)
    prompt_inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True
    )

    prompt_ids = prompt_inputs["input_ids"]

    # 2. Tokenize réponse SANS tokens spéciaux
    answer_ids = tokenizer(
        expected_answer,
        return_tensors="pt",
        add_special_tokens=False
    )["input_ids"]

    # 3. Concaténation
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)

    # 4. Labels
    labels = input_ids.clone()

    # Masquer le prompt
    labels[:, :prompt_ids.shape[1]] = -100

    # 5. Forward
    outputs = model(
        input_ids=input_ids,
        labels=labels
    )

    print("Loss:", outputs.loss.item())
    loss_1 = outputs.loss.item()

    outputs = model_instruct(
        input_ids=input_ids,
        labels=labels
    )
    print("Loss:", outputs)
    loss_2 = outputs.text_loss
    assert abs(loss_1 - loss_2) < 1e-3

if __name__ == "__main__":
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/pre_trained_weights/instruct"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    test_instruct_model(model)