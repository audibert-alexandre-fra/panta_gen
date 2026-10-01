""" Step 1: deduplicate EN-symbols/, build the english lemma of each symbol, render the PNGs, split dev/test.

Duplicates:
    - numbered variants of the same symbol: baker_1a, baker_1b, baker_2a... ; bend_,_to / bend_2_,_to
      -> grouped under the same normalized name, the first one (sorted, un-numbered first) is kept
    - files with identical content (md5): trachea/windpipe and breafkfast_fried/fried_breakfast -> one is kept ;
      flag_Indonesia/flag_Monaco -> both removed (same image, two different answers)
English lemma from the file name: '_' -> ' ', 'X_,_to' -> 'to X', 'A_,_B' -> 'B A' (glass_,_drinking -> drinking glass)
Category: 'flag' (flag_*), 'country' (country_*), 'verb' (to ...), 'other'

Usage (from the repo root, resvg-py needed): python src/panta_gen/evaluation/picto_to_lemma_en_symbols/full_mulberry/build_dataset.py
Outputs: dataset.json (all), dev.json (150, prompt search), test.json (the rest), pngs/ (224x224 RGB, white background)
"""
import hashlib
import io
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

CURRENT_PATH = Path(__file__).resolve().parent
SYMBOLS_FOLDER = CURRENT_PATH.parents[4] / "EN-symbols"
PNG_FOLDER = CURRENT_PATH / "pngs"
NB_DEV = 150
SEED = 0


def group_key(name: str) -> str:
    return re.sub(r"_\d+[a-z]?(?=_|$)", "", name).lower()


def english_lemma(name: str) -> str:
    name = re.sub(r"_\d+[a-z]?(?=_|$)", "", name)
    is_verb = name.endswith("_,_to")
    name = name.removesuffix("_,_to").replace("_", " ")
    if " , " in name:
        head, tail = name.split(" , ", 1)
        name = f"{tail} {head}"
    name = re.sub(r"\s+", " ", name).strip()
    return f"to {name}" if is_verb else name


def category(name: str, lemma: str) -> str:
    if name.startswith("flag_"):
        return "flag"
    if name.lower().startswith("country_"):
        return "country"
    return "verb" if lemma.startswith("to ") else "other"


def render(name: str) -> None:
    """ SVG -> 224x224 PNG, transparency flattened on white (same as convert_png_image) """
    path_png = PNG_FOLDER / f"{name}.png"
    if path_png.exists():
        return
    import resvg_py
    image = Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_path=str(SYMBOLS_FOLDER / f"{name}.svg"),
                                                              width=224, height=224)))).convert("RGBA")
    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.split()[3])
    background.save(path_png)


def main() -> None:
    names = sorted(p.stem for p in SYMBOLS_FOLDER.glob("*.svg"))
    # identical files
    by_hash = defaultdict(list)
    for name in names:
        by_hash[hashlib.md5((SYMBOLS_FOLDER / f"{name}.svg").read_bytes()).hexdigest()].append(name)
    removed = set()
    for group in by_hash.values():
        if len(group) > 1:
            removed |= set(group) if all(n.startswith("flag_") for n in group) else set(sorted(group)[1:])
    # numbered variants
    groups = defaultdict(list)
    for name in names:
        if name not in removed:
            groups[group_key(name)].append(name)
    dataset = []
    for key in sorted(groups):
        variants = sorted(groups[key], key=lambda n: (bool(re.search(r"_\d", n)), n))
        name = variants[0]
        lemma = english_lemma(name)
        dataset.append({"svg_name": name, "en_lemma": lemma, "category": category(name, lemma), "variants": variants})
    PNG_FOLDER.mkdir(exist_ok=True)
    for sample in dataset:
        render(sample["svg_name"])
    shuffled = dataset[:]
    random.Random(SEED).shuffle(shuffled)
    splits = {"dataset": dataset, "dev": shuffled[:NB_DEV], "test": shuffled[NB_DEV:]}
    for split, samples in splits.items():
        with open(CURRENT_PATH / f"{split}.json", "w") as f:
            json.dump(samples, f, ensure_ascii=False, indent=1)
    print(f"{len(names)} svg, {len(removed)} removed (identical files: {sorted(removed)}), {len(dataset)} unique symbols")
    print({split: len(samples) for split, samples in splits.items()})
    print({c: sum(s["category"] == c for s in dataset) for c in ["flag", "country", "verb", "other"]})


if __name__ == "__main__":
    main()
