# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Panta is a multi-modal generative model built on top of a Mistral (Ministral-3) LLM backbone. A single
`PantaMultiModal` model handles four tasks by combining/removing input and output modalities:

- `text2speech`
- `speech2text`
- `text2picto` (text → pictogram/AAC symbol sequence)
- `picto2text`

## Setup

```bash
pip install uv
uv sync
uv pip install -e .
uv pip install panta-common/
```

`panta-common` is a local workspace member (a fork of `mistral_common`, see `pyproject.toml`
`[tool.uv.sources]`) providing the tokenizer backend (`MistralCommonBackend`). It must be installed
separately — it is not picked up automatically by `uv sync`/`-e .`.

Python is pinned to 3.11 (`.python-version`, `requires-python = "==3.11.*"`).

## Commands

```bash
# Run the full test suite (this is what CI runs)
uv run pytest tests -v

# Run a single test file / test
uv run pytest tests/test_model/test_model.py -v
uv run pytest tests/test_model/test_model.py::test_build_config -v

# Training entry points (see train.sh for the canonical example)
source .venv/bin/activate
cd src/panta_gen/training/
python training_single_gpu.py                  # single GPU, JSON datasets
python training_single_gpu_pre_tokenize.py      # single GPU, pre-tokenized datasets
python training_multi_gpu.py                    # multi GPU (torch.distributed / DDP)
python training_multi_gpu_pre_tokenize.py

# Evaluation entry points (see val.sh / build_tts_eval.sh for examples)
cd src/panta_gen/evaluation/
python3 eval_speech_to_text.py <dataset.json> <run_name>
python3 eval_text_to_speech_question.py -g false
```

Most training/eval scripts read hyperparameters and dataset paths from a YAML config passed via
`read_config()` (`src/panta_gen/read_config.py`) rather than CLI flags — check the top of each script
for how the config path is chosen, and check `src/panta_gen/config/*.yaml` /
`src/panta_gen/config_instruct/*.yaml` for existing examples before writing a new one.

## Tests require local pretrained weights

`tests/conftest.py` loads `PantaMultiModal.from_pretrained(..., local_files_only=True)` from
`src/panta_gen/pre_trained_weights/test_panta_multimodal` and `.../instruct`. That directory (along with
`src/panta_gen/pre_trained_weights/mistralai`, `openai`, `bicodec`, `pantagruel_v1`) is gitignored and
must already exist locally (downloaded from Hugging Face / built by the team) for most of the test suite
to run. `test_build_config` in `tests/test_model/test_model.py` is a rare example that works without
local weights already being present.

## Architecture

### Model (`src/panta_gen/model/`)

`PantaMultiModal` (`model.py`) is a `PreTrainedModel` composed of:

- `text_model` (`panta_encoder.py`, `PantaTextGenerator`) — the Mistral3 LLM backbone plus a vision
  tower/multi-modal projector for pictogram *input* and an audio encoder (Whisper) + adapter for speech
  *input*. This is the shared trunk all tasks pass through.
- `decoder_audio` and `decoder_picto` (`ar_decoder.py`, `ArDecoder`) — small autoregressive decoder heads
  that consume a slice of the text model's hidden states (taken from layer
  `config.nb_start_layer_{audio,picto}_decoder`) to produce speech tokens / pictogram tokens as *output*.

So a forward pass always runs the text model, and conditionally attaches the audio/picto decoder heads
depending on which `input_ids_speech` / `input_ids_picto` are present in the batch — that's how one model
serves all four tasks. `PantaMultiModalConfig` bundles the text config plus per-submodule configs
(`audio_config`, `config_audio_decoder`, `config_picto_decoder`, `vision_config`).

Training freezes/unfreezes submodules per task via `manage_grad()`, and has two mutually-exclusive
training regimes controlled by `config["training"]["training_type"]`:

- `adapter_decoder` — only train the small adapters (audio/vision projector) plus the decoder heads.
- `encoder_decoder` — additionally unfreeze the encoder towers (audio encoder's last layers, full vision
  tower).

Each has its own per-modality optimizer/scheduler set (`_get_optimizers_schedulers`), weighted by how
often each modality appears in the training mix (`ModalityInfo` from `dataset_training.modality_ratio()`).

### Tasks & modalities (`src/panta_gen/data_processing/base_dataset.py`)

`AvailableTasks` is the central enum tying everything together: each task (`TEXT2SPEECH`, `SPEECH2TEXT`,
`TEXT2PICTO`, `PICTO2TEXT`) declares its input/output `Modalities` and which collate class handles it —
both a plain and an `_instruct` variant (chat/instruction-formatted prompts, see
`data_processing/prompt_instruct.py` for the French prompt templates). When adding a new task or modality,
this is the file to extend first.

### Data pipeline (`src/panta_gen/data_processing/`)

- `dataset.py` — `UnifiedPantaDataset`, mixes multiple JSON-described datasets/tasks with per-task
  `importance` weights (see the `datasets:` block in the YAML configs) and reports `modality_ratio()`
  used by the optimizer setup above.
- `base_collate.py` / `collate.py` — per-task collate functions that batch raw JSON fields (`text`,
  `speech_path`, `pictos_path`) into model-ready tensors via the processor.
- `sampler.py`, `utils.py`, `process_json.py` — sampling/batching helpers and raw JSON dataset shaping.
- `src/panta_gen/pre_tokenize/` — offline pre-tokenization path (produces the datasets consumed by the
  `*_pre_tokenize` training scripts, avoiding re-tokenizing audio/text/picto on every epoch).

### Processor (`src/panta_gen/processor/`)

`PantaProcessor` (`base_processor.py`) is a single HF `ProcessorMixin` bundling the four modality-specific
components: `tokenizer` (Mistral tokenizer via `panta-common`), `image_processor`
(`image_processor.py`, pictogram encode/decode against `vocab_picto.json`), `feature_extractor` (Whisper
feature extractor for speech input), and `audio_tokenizer` (`audio_tokenizer.py`, `BiCodecPantaTokenizer`,
for speech *output* tokenization/detokenization).

### Configs (`src/panta_gen/config/`, `src/panta_gen/config_instruct/`)

Two parallel config trees: `config/` uses the base (non-chat) text model
(`mistralai/Ministral-3-3B-Base-2512`), `config_instruct/` uses the instruct-tuned model
(`mistralai/Ministral-3-8B-Instruct-2512`) and pairs with the `_instruct` collate variants. Within each
tree there's one config per training run/task/GPU-count combination (e.g.
`config_instruct_multi_gpu_ft_picto_to_text_2.yaml`) rather than CLI overrides — copy the closest existing
one when starting a new run.

### Repo layout outside `src/`

- `panta-common/` — vendored fork of `mistral_common`, a separate installable package (own
  `pyproject.toml`, tests, docs). Treat it as a distinct project when touching tokenizer internals.
- `jeanzay/`, `jean_zay_tts/`, `jean_zay_ttp/`, `jean_zay_ptt/` — SLURM job scripts and per-job configs
  for running training/dataset-processing on the Jean Zay HPC cluster. Not part of the Python package.
- `dev/`, `process_data_training/`, `ft_speaker/`, `datasets/`, `data_exemples/`, `data_evaluation/` —
  one-off / exploratory dataset construction and cleaning scripts plus their (mostly gitignored) data
  artifacts. Not imported by `src/panta_gen`.
- `train.sh`, `val.sh`, `build_tts_eval.sh`, `prepare.sh` — thin wrapper scripts showing the actual
  invocation (venv activation + working directory + script args) for training, evaluation, and dataset
  prep; check these before guessing script arguments.
