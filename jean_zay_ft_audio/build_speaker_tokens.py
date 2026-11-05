"""Build the canonical speaker tokens of a dataset: per-position majority vote over random long-enough audios.

Tokens are saved WITHOUT speaker_offset, which is the format expected by `global_tokens_conditioning`
(`BiCodecPantaTokenizer.process_input` adds the offset itself).
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm

from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer


def build_speaker_tokens(json_path: Path, output: Path, nb_samples: int, min_duration: float, seed: int) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    paths = [sample["speech_path_output"] for sample in data]
    random.Random(seed).shuffle(paths)

    tokenizer = BiCodecPantaTokenizer(device="cuda" if torch.cuda.is_available() else "cpu")

    all_tokens = []
    nb_errors = 0
    progress = tqdm(total=nb_samples)
    for path in paths:
        if len(all_tokens) == nb_samples:
            break
        try:
            info = sf.info(path)
            if info.frames / info.samplerate <= min_duration:
                continue
            global_tokens, _, _ = tokenizer.encode([path])
        except Exception as e:
            print(f"Error on {path}: {e}")
            nb_errors += 1
            continue
        all_tokens.append(global_tokens[0].flatten().cpu())
        progress.update(1)
    progress.close()

    if len(all_tokens) == 0:
        raise RuntimeError("No speaker token collected")
    if len(all_tokens) < nb_samples:
        print(f"WARNING: only {len(all_tokens)} audios > {min_duration}s, {nb_samples} were requested")

    stacked = torch.stack(all_tokens)  # (nb_samples, nb_positions)
    positions = []
    for column in stacked.T.tolist():
        top = Counter(column).most_common(3)
        positions.append([{"token": token, "ratio": count / len(column)} for token, count in top])

    tokens = [position[0]["token"] for position in positions]
    for index, position in enumerate(positions):
        print(f"Position {index:2d}: " + " | ".join(f"{p['token']} ({p['ratio']:.1%})" for p in position))
    print(f"Audios used: {len(all_tokens)}, errors: {nb_errors}")
    print(f"Mean majority ratio: {sum(p[0]['ratio'] for p in positions) / len(positions):.1%}")
    print(f"Speaker tokens (no offset): {tokens}")

    output.write_text(
        json.dumps(
            {
                "tokens": tokens,
                "offset_applied": False,
                "nb_audios": len(all_tokens),
                "min_duration": min_duration,
                "seed": seed,
                "top_per_position": positions,
            },
            indent=4,
        ),
        encoding="utf-8",
    )
    print(f"Saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("speaker_tokens.json"))
    parser.add_argument("--nb_samples", type=int, default=1000)
    parser.add_argument("--min_duration", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_speaker_tokens(args.json_path, args.output, args.nb_samples, args.min_duration, args.seed)
