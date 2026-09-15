import os
import tempfile

import pyarrow.parquet as pq

from panta_gen.evaluation.build_display_picto import create_pdf_vertical_images
from panta_gen.evaluation.eval_text_to_picto import preprocess
from panta_gen.evaluation.metrics import evaluate_picto_generation
from panta_gen.processor.image_processor import save_concatenated_image


def compare_picto_sequences_from_parquet(
    parquet_path: str,
    output_pdf: str = "comparaison_picto.pdf",
    path_to_picto: str | None = None,
    max_examples: int | None = None,
    examples_per_page: int = 3,
):
    if path_to_picto is None:
        path_to_picto = os.getenv("PATH_TO_PICTO")
    if path_to_picto is None:
        raise ValueError("PATH_TO_PICTO must be set")

    table = pq.read_table(parquet_path)
    data = table.to_pydict()
    text_col: list[str] = data.get("text", [])
    picto_col: list = data.get("picto", [])
    pictos_col: list = data.get("pictos", [])
    n = len(text_col)
    if max_examples is not None:
        n = min(n, max_examples)

    rows = []
    for i in range(n):
        text = text_col[i] if i < len(text_col) else ""
        gt_raw = picto_col[i] if i < len(picto_col) else []
        pred_raw = pictos_col[i] if i < len(pictos_col) else []

        gt_norm = preprocess([gt_raw])[0] if isinstance(gt_raw, list) else []
        pred_norm = preprocess([pred_raw])[0] if isinstance(pred_raw, list) else []
        rows.append((text, gt_norm, pred_norm))

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_data = []
        for idx, (text, gt_norm, pred_norm) in enumerate(rows):
            gt_path = os.path.join(tmpdir, f"{idx}_gt.png")
            pred_path = os.path.join(tmpdir, f"{idx}_pred.png")

            if gt_norm:
                try:
                    save_concatenated_image(
                        path_list=gt_norm, path_to_save=gt_path, path_to_picto=path_to_picto
                    )
                except Exception as e:
                    gt_path = ""
            else:
                gt_path = ""

            if pred_norm:
                try:
                    save_concatenated_image(
                        path_list=pred_norm, path_to_save=pred_path, path_to_picto=path_to_picto
                    )
                except Exception:
                    pred_path = ""
            else:
                pred_path = ""

            score = evaluate_picto_generation(
                ground_true=[gt_norm], generated=[pred_norm]
            ) if gt_norm and pred_norm else {}

            pdf_data.append({
                "text": text,
                "pred": pred_path,
                "ground_true": gt_path,
                "score": score,
            })
        print(pdf_data)

        create_pdf_vertical_images(
            pdf_data, output_pdf=output_pdf, examples_per_page=examples_per_page
        )

    print(f"PDF généré : {output_pdf}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("parquet_path", type=str)
    parser.add_argument("--output_pdf", type=str, default="comparaison_picto.pdf")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--examples_per_page", type=int, default=3)
    args = parser.parse_args()

    compare_picto_sequences_from_parquet(
        parquet_path=args.parquet_path,
        output_pdf=args.output_pdf,
        max_examples=args.max_examples,
        examples_per_page=args.examples_per_page,
    )
