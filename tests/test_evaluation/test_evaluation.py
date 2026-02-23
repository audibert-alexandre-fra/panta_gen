

from pathlib import Path
from panta_gen.evaluation.metrics import evaluate_audio_generation, evaluate_picto_generation, evaluate_text_generation


def test_evaluation_text_different():
    hypotheses = [
        "Le chat est sur le tapis",
        "Il y a un chat qui joue dans le jardin"
    ]

    # Références humaines
    references = [
        "Le chat est assis sur le tapis",
        "Un chat joue dans le jardin"
    ]
    outputs = evaluate_text_generation(references, hypotheses)
    for metrics, value in outputs.items():
        print(metrics, value)
        assert value > 0 and value < 1



def test_evaluation_text_same():
    hypotheses = [
        "Le chat est sur le tapis",
        "Il y a un chat qui joue dans le jardin"
    ]

    # Références humaines
    references = [
        "Le chat est sur le tapis",
        "Il y a un chat qui joue dans le jardin"
    ]
    outputs = evaluate_text_generation(references, hypotheses)
    for metrics, value in outputs.items():
        if metrics != "WER":
            assert value > 1 - 1e-2
        else:
            assert value == 0


def test_evaluation_picto_different():
    hypotheses = [
        ["1", "2", "3", "4", "5"],
        ["4", "5", "6", "1", "2"]
    ]

    # Références humaines
    references = [
        ["0", "2", "3", "4", "5"],
        ["4", "1", "6", "1", "2"]
    ]
    outputs = evaluate_picto_generation(references, hypotheses)
    for metrics, value in outputs.items():
        assert value > 0 and value < 1


def test_evaluation_picto_same():
    hypotheses = [
        ["1", "2", "3", "4", "5"],
        ["4", "5", "6", "1", "2"]
    ]

    # Références humaines
    references = [
        ["1", "2", "3", "4", "5"],
        ["4", "5", "6", "1", "2"]
    ]
    outputs = evaluate_picto_generation(references, hypotheses)
    for metrics, value in outputs.items():
        if metrics != "WER":
            assert value > 1 - 1e-2
        else:
            assert value == 0

def audio_evaluation():
    path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "audios"
    path = str(path)
    score = evaluate_audio_generation(path, path)
    print(score)


if __name__ == "__main__":
    test_evaluation_text_different()
