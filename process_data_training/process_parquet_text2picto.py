"""Convert every *final.parquet (columns ``text`` / ``pictos``) into a text2picto json
(``text_input`` / ``pictos_path_output``) and filter it with ``process_json``.

One process per parquet file. Outputs go to ``text2picto_processed/<parquet stem>_processed.json``.
"""
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "text2picto_processed"
RAW_DIR = Path(os.environ.get("RAW_JSON_DIR", HERE / "text2picto_raw"))
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 11))

_processor = None


def get_processor():
    """Build the processor once per worker (only the tokenizer/picto vocab are needed)."""
    global _processor
    if _processor is None:
        from panta_gen.processor.base_processor import PantaProcessor
        from panta_gen.read_config import read_config

        config = read_config(HERE.parent / "src" / "panta_gen" / "config" / "config.yaml")
        _processor = PantaProcessor(text_model_name=config["model"]["text_model"]["name"])
    return _processor


def to_png(picto) -> str:
    picto = str(picto)
    return picto if picto.endswith(".png") else picto + ".png"


def process_parquet(parquet_path: str) -> tuple[str, int, int, float]:
    import pyarrow.parquet as pq
    from panta_gen.data_processing.process_json import process_json
    from panta_gen.data_processing.utils import save_json

    start = time.time()
    path = Path(parquet_path)
    table = pq.read_table(path, columns=["text", "pictos"]).to_pydict()

    data = []
    for text, pictos in zip(table["text"], table["pictos"]):
        pictos = [to_png(p) for p in (pictos or []) if p not in ("", None)]
        if not isinstance(text, str) or len(pictos) == 0:
            continue
        data.append({"text_input": text, "pictos_path_output": pictos})

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_json = RAW_DIR / f"{path.stem}.json"
    save_json(str(raw_json), data)

    kept = process_json(
        json_path=str(raw_json),
        processor=get_processor(),
        name_json=str(OUTPUT_DIR / f"{path.stem}_processed.json"),
    )
    return path.name, len(data), len(kept), time.time() - start


def main() -> None:
    parquets = sorted(str(p) for p in HERE.glob("*final.parquet"))
    print(f"{len(parquets)} parquet files, {min(MAX_WORKERS, len(parquets))} workers", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(process_parquet, p): p for p in parquets}
        for future in as_completed(futures):
            name = Path(futures[future]).name
            try:
                _, n_in, n_kept, seconds = future.result()
                print(f"[OK] {name}: {n_kept}/{n_in} kept ({seconds:.0f}s)", flush=True)
            except Exception:
                failures.append(name)
                print(f"[FAIL] {name}\n{traceback.format_exc()}", flush=True)
    if failures:
        print(f"Failed: {failures}")
        sys.exit(1)


if __name__ == "__main__":
    main()
