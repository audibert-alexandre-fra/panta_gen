import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import SpeechToAllInfer, SpeechToAllInferTranscribe
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.evaluation.utils import build_model, build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import logging
from tqdm import tqdm

def read_kaldi_file(path):
    result = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if parts:
                result[parts[0]] = parts[1] if len(parts) == 2 else ""
    return result


def parse_utt_id(utt_id):
    """Retourne (show, start, end) depuis show#speaker#start#end."""
    parts = utt_id.split("#")
    if len(parts) == 4:
        try:
            return parts[0], float(parts[2]), float(parts[3])
        except ValueError:
            pass
    return utt_id, 0.0, -1.0


def eval_speech_to_text(
        model: nn.Module,
        processor: PantaProcessor,
        dataloader,
        device="cpu"
    ) -> dict[str, float]:
    """ Eval speech_to_text

    Args:
        model (nn.Module): Model; should be PantaModel
        processor (PantaProcessor): PantaProcessor
        dataloader (_type_): Dataloader
        device (str, optional): device to use. Defaults to "cpu".

    Returns:
        dict[str, float]: Dict output, metric with score
    """
    model.eval()
    read_kaldi_file(data_dir / "text")
    refs, hyps, utt_ids_kept = [], [], []
    text_map = read_kaldi_file(data_dir / "text")
    utt_ids = list(text_map.keys())
    print("start")

    for i, utt_id in tqdm(enumerate(utt_ids, 1)):
        ref = normalize(text_map[utt_id])
        if not ref:
            continue

        show, start, end = parse_utt_id(utt_id)
        audio_path = wav_dir / f"{show}.wav"

        if not audio_path.exists():
            print(f"[{i}] Fichier introuvable : {audio_path}, ignoré.")
            continue

        print(f"[{i}/{len(utt_ids)}] {utt_id}")

        try:
            audio = load_segment(str(audio_path), start, end)
            hyp_no_norme = asr(audio)
            hyp = normalize(hyp_no_norme)
        except Exception as e:
            print(f"  Erreur : {e}")
            hyp = ""
        print(f" Ref {ref}")
        print(f" Hypothèse {hyp}, {hyp_no_norme}")
        refs.append(ref)
        hyps.append(hyp)
        utt_ids_kept.append(utt_id)
        if i > 30:
            break

    corpus_wer = wer(refs, hyps) * 100
    corpus_cer = cer(refs, hyps) * 100

    print(f"\nWER : {corpus_wer:.2f}%")
    print(f"CER : {corpus_cer:.2f}%")
    print(f"Utterances évaluées : {len(refs)}")

    output = [
        {"utt_id": uid, "ref": r, "hyp": h,
         "wer": round(wer([r], [h]) * 100, 2)}
        for uid, r, h in zip(utt_ids_kept, refs, hyps)
    ]
    with open(f"{args.name}_results.json", "w", encoding="utf-8") as f:
        json.dump({"wer": round(corpus_wer, 2), "cer": round(corpus_cer, 2),
                   "utterances": output}, f, ensure_ascii=False, indent=2)
    print("Résultats → results.json")


if __name__ == '__main__':
    checkpoint_name = "speech_to_text_instuct_step_5000"
    name_config = "config_instruct_multi_gpu_text_to_speech.yaml"
    dataset_name = "test_processed.json"
    max_nb_exemples = 4
    instruct = True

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

    if instruct:
        model = build_model_instruct(
            checkpoints_path=checkpoint_path,
        )
    else:
        model = build_model(
            checkpoints_path=checkpoint_path,
            processor=processor,
            config=config
        )

    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "datasets"
        / dataset_name
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.SPEECH2TEXT,
    )
    #sub_dataset = dataset.split_dataset(nb_samples_val=max_nb_exemples, shuffle=False)
    print("nb elements", len(dataset))
    if instruct:
        collate = SpeechToAllInferTranscribe(processor)
    else:
        collate = SpeechToAllInfer(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_speech_to_text(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device
    )
    print(results)
