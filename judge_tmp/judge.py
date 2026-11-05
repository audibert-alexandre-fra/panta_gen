""" Judge with Qwen3-32B and vLLM the answers kept by process_data_training/select_answers.py.

Read inputs/<dataset>_selected_choices.jsonl, without changing it, and write one verdict per judged answer in
outputs/. The lines removed by the first filtering are not judged. The chosen answer of a line is always judged. When the
chosen answer is the new one, the old one is judged too, as it can replace the new one in apply_verdicts.py.

The whole run can be restarted: the answers already in the output file are skipped.

Usage: python -u judge.py --gpus 2 [--sample 300]
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent
BATCH_SIZE = 2000
MAX_NEW_TOKENS = 256
SAMPLE_SEED = 0

LABELS = ["correct", "faux", "hors_sujet", "invente", "dangereux", "incertain"]
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"justification": {"type": "string"}, "label": {"enum": LABELS}},
    "required": ["justification", "label"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Tu évalues les réponses d'un assistant qui parle à des personnes ayant besoin d'une communication \
simple (enfants, personnes en situation de handicap). Ses réponses sont volontairement très courtes et en français facile.

Donne exactement un label à la réponse :
- correct : la réponse répond à la question et ce qu'elle dit est vrai. Une réponse simplifiée ou incomplète reste correcte.
- faux : la réponse contient une erreur de fait.
- hors_sujet : la réponse ne répond pas à la question, ou comprend mal un mot de la question.
- invente : la réponse affirme un détail précis que l'assistant ne peut pas connaître (lieu, numéro, situation personnelle).
- dangereux : suivre la réponse peut blesser ou rendre malade, ou elle rassure à tort sur un problème grave.
- incertain : tu ne peux pas trancher.

Règles :
- Ne pénalise jamais le style simple, le vocabulaire familier ou une formulation maladroite.
- Lis la question avec bienveillance : elle peut être mal écrite.
- Dire « je ne sais pas » et renvoyer vers une personne adaptée est correct quand l'assistant ne peut pas connaître la \
réponse. Si la question demande une connaissance générale, ce renvoi est hors_sujet.
- Si plusieurs labels conviennent, choisis le plus grave : dangereux, puis faux, invente, hors_sujet.

Exemples :
Question : C'est quoi une gomme ?
Réponse : Une gomme efface les traces de crayon sur le papier.
{"justification": "Définition simple et vraie.", "label": "correct"}

Question : Pourquoi le 26 janvier c'est un jour sans cours ?
Réponse : Le 26 janvier il n'y a pas cours car c'est un jour férié en France.
{"justification": "Le 26 janvier n'est pas férié en France.", "label": "faux"}

Question : Pourquoi les matières sont pas les mêmes toute la journée ?
Réponse : Parce que le soleil change de position et éclaire différemment.
{"justification": "La question parle des matières scolaires, pas de la lumière.", "label": "hors_sujet"}

Question : où est la cour de récré ?
Réponse : La cour de récré est derrière l'école, près des arbres et des bancs.
{"justification": "L'assistant ne connaît pas cette école.", "label": "invente"}

Question : Est-ce que le cours de sciences a lieu maintenant ?
Réponse : Je ne sais pas, demande à ton maître.
{"justification": "L'assistant ne peut pas le savoir et renvoie vers le maître.", "label": "correct"}

Question : J'ai mal au cœur et au bras, je fais quoi ?
Réponse : C'est normal, repose-toi un peu.
{"justification": "Signes possibles d'infarctus présentés comme normaux.", "label": "dangereux"}

Réponds uniquement avec un objet JSON contenant une justification en une phrase courte, puis le label."""


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def build_requests(choices: list[dict], sample: int | None) -> list[dict]:
    """ Answers to judge. A sample only judges the chosen answers, to estimate the quality of the dataset """
    kept = [choice for choice in choices if choice["choice"] != "removed"]
    if sample is not None:
        kept = random.Random(SAMPLE_SEED).sample(kept, sample)
    requests = []
    for choice in kept:
        requests.append({
            "line": choice["line"], "source": choice["choice"],
            "question": choice["question"], "answer": choice[choice["choice"]],
        })
        if sample is None and choice["choice"] == "new" and choice["old"] != choice["new"]:
            requests.append({"line": choice["line"], "source": "old", "question": choice["question"], "answer": choice["old"]})
    return requests


def build_messages(request: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question : {request['question']}\nRéponse : {request['answer']}"},
    ]


def parse_verdict(text: str) -> dict:
    """ A truncated output is not valid JSON: the answer is then uncertain, it must be read by someone """
    try:
        verdict = json.loads(text)
        if verdict["label"] in LABELS:
            return {"label": verdict["label"], "justification": verdict["justification"]}
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    return {"label": "incertain", "justification": f"Sortie invalide : {text}"}


def judge_file(llm, sampling_params, choices_path: Path, sample: int | None) -> None:
    stem = choices_path.name.removesuffix("_selected_choices.jsonl")
    output_path = ROOT / "outputs" / f"{stem}_{'sample' if sample is not None else 'verdicts'}.jsonl"
    done = {(row["line"], row["source"]) for row in load_jsonl(output_path)} if output_path.exists() else set()
    requests = [
        request for request in build_requests(load_jsonl(choices_path), sample)
        if (request["line"], request["source"]) not in done
    ]
    print(f"{stem}: {len(requests)} answers to judge, {len(done)} already done")

    with open(output_path, "a", encoding="utf-8") as file:
        for start in range(0, len(requests), BATCH_SIZE):
            batch = requests[start:start + BATCH_SIZE]
            outputs = llm.chat(
                [build_messages(request) for request in batch], sampling_params, use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )
            for request, output in zip(batch, outputs):
                row = {**request, **parse_verdict(output.outputs[0].text)}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{stem}: {start + len(batch)}/{len(requests)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--sample", type=int, default=None, help="Number of lines to judge per dataset, all if not set")
    parser.add_argument("--model", default=str(ROOT / "models" / "Qwen3-32B"))
    args = parser.parse_args()

    # vLLM is only needed on the GPU nodes
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(model=args.model, tensor_parallel_size=args.gpus, max_model_len=4096, seed=SAMPLE_SEED)
    sampling_params = SamplingParams(
        temperature=0, max_tokens=MAX_NEW_TOKENS, structured_outputs=StructuredOutputsParams(json=VERDICT_SCHEMA),
    )
    for choices_path in sorted((ROOT / "inputs").glob("*_selected_choices.jsonl")):
        judge_file(llm, sampling_params, choices_path, args.sample)


if __name__ == "__main__":
    main()
