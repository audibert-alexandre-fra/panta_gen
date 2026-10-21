# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Panta is a multi-modal generative model built on top of a Mistral (Ministral-3) LLM backbone, using a
thinker/talker architecture (shared LLM trunk + small autoregressive decoder heads for audio and picto
output).

**Target objective (branch `feat/training_instruct`, in progress):** an instruct model that takes text,
pictograms or speech as input and produces text, speech and pictograms simultaneously, still through the
thinker/talker architecture. Training revolves around three main "combo" tasks:

- `picto2textpictospeech` — pictograms in, {text, pictograms, speech} out
- `text2textpictospeech` — text in, {text, pictograms, speech} out
- `speech2textpictospeech` — speech in, {text, pictograms, speech} out

The four original single-output tasks remain as auxiliary training tasks:

- `text2speech`
- `speech2text`
- `text2picto` (text → pictogram/AAC symbol sequence)
- `picto2text`

For the combo tasks, the whole model (LLM + both decoder heads) is trained except the pictogram
*encoder* and the speech *encoder* (Whisper, only its `audio_adapter` is trained), which stay frozen. For `text2picto` and `text2speech`, the LLM is frozen and only the relevant
decoder head is trained. Speech is both an *input* modality (Whisper encoder + `audio_adapter`, used by
`speech2text` / `speech2textpictospeech`) and an *output* modality produced by `decoder_audio`. The speech input encoder was removed
for a while (commit `9b089cb5`) and then restored on top of the current pipeline (see roadmap).

This is a significant architectural change, not an incremental feature: it touches the data pipeline
(datasets/collates/sampler/pre-tokenization), the model, and the
training loop (combined multi-output loss, per-task dynamic freezing of the LLM, and dropping DDP since
per-step freezing is incompatible with it as currently used). See `analyse.txt` at the repo root for a
fuller write-up of the complexity/ambition/estimated effort, and `test_study.txt` for the latest
regression report against the test suite.

### Roadmap

Progress is tracked as one checklist item roughly per work session. **Whenever you complete or make
meaningful progress on an item below, update this checklist in the same change** (check it off, or add a
note) so this file stays the single source of truth for where the migration stands.

- [x] Mise à jour des dataloaders et des collates (`base_dataset.py`, `collate.py`: new `NameInput`
      fields `text_input`/`text_output`/`pictos_path_input`/`pictos_path_output`, new
      `PICTO2TEXTPICTOSPEECH`/`TEXT2TEXTPICTOSPEECH` tasks and their instruct collates)
- [x] Mise à jour du Sampler
- [x] Pré-tokenisation des jeux de données avec les nouvelles tâches (`collate_tokenize_instruct.py`:
      `PictoToTextPictoSpeechInstructCollatePreTokenize` + `TEXT2TEXTPICTOSPEECH`/`PICTO2TEXTPICTOSPEECH`
      wired into `CollatePreTokenizeInstruct`; verified byte-identical output between the pre-tokenized
      (parquet) path and the standard on-the-fly collate path — see
      `tests/test_pre_tokenized_instruct/test_dataset_pre_tokenize.py::test_build_compare_pre_tokenize_combo_tasks`).
      Only the instruct pre-tokenize path exists, matching the fact only `collate_instruct` is defined
      for these two tasks. The non-instruct path (`collate_tokenize.py`) intentionally does not support
      them, same as the base (non-instruct) collates in `base_dataset.py`.
- [ ] Rebuild du bon modèle si possible pour le decoder audio (les poids locaux
      `pre_trained_weights/test_panta_multimodal` et `.../instruct` sont encore des
      checkpoints antérieurs à cette suppression — leur `config.json` contient toujours
      `audio_config` — et le `state_dict` sauvegardé semble rompre le tying
      `decoder_audio.lm_head.weight`/`decoder_audio.model.embed_tokens.weight` au
      chargement ; à confirmer une fois le modèle réentraîné/resauvegardé). Constat 2026-10-21 :
      `test_panta_multimodal` est absent en local et `instruct/config.json` n'a plus
      d'`audio_config` (resauvegardé sans encoder speech) ; le tying des décodeurs est bien
      conservé au chargement de `instruct`.)
- [x] ~~Mise à jour du modèle : suppression de la partie encoder speech~~ (commit `9b089cb5`)
      → **annulée** : l'encoder speech (Whisper + `WhisperTimeDownsamplerGLU`), `SPEECH2TEXT`,
      le `feature_extractor`, la branche `{"type": "audio", ...}` de `apply_chat_template`, les
      collates `SpeechToText(Instruct)(CollatePreTokenize)`/`SpeechToAllInfer(Instruct)`,
      `PROMPT_INSTRUCT_SPEECH2TEXT`, les blocs `audio_model` des YAML et les tests associés ont été
      restaurés (revert de `9b089cb5`) puis adaptés au pipeline actuel : noms de prompts actuels,
      `Modalities.SPEECH` sert à la fois d'entrée (speech2text) et de sortie, régime `full_model`
      (encoder Whisper gelé, `audio_adapter` entraîné si `speech2text` est dans le mix, avec son
      optimizer/scheduler au lr `learning_rate_adapter`), sharding FSDP de l'encoder Whisper
      (`training_fully_sharded_pre_tokenize.py`). Rétro-compatibilité : un checkpoint sans
      `audio_config`/poids Whisper (ex. `pre_trained_weights/instruct` actuel) est chargé avec la
      config `openai/whisper-large-v3` et `PantaMultiModal.from_pretrained` y charge les poids
      Whisper pré-entraînés (l'adapter reste aléatoire). Les collates d'inférence speech gardent les
      anciennes clés (`text`, `pictos_path`) comme leurs voisins (cf. item « Collate d'inférence »).
- [x] Ajout de la tâche `speech2textpictospeech` (question orale → texte + pictos + parole) :
      `Modalities.SPEECH` séparé en `SPEECH_INPUT` (`speech_path_input`) / `SPEECH_OUTPUT`
      (`speech_path_output`) dans tout le pipeline (collates, pré-tokenisation, inférence,
      `process_json`, `model.py`) ; collates `SpeechToTextPictoSpeechInstructCollate(PreTokenize)`,
      prompt `PROMPT_ANSWER_SPEECH_QUESTION` ; données d'exemple
      `data_exemples/speech_to_text_picto_speech.json` (les JSON d'exemple gardent aussi l'ancienne
      clé `speech_path`). **Les JSON de données réels doivent être migrés** vers
      `speech_path_input`/`speech_path_output` (et re-pré-tokenisés). Fixture de test `model_instruct`
      → `pre_trained_weights/instruct_fp32` chargé en fp32 (`model/save_reload_model.py`).
- [ ] Mise à jour de la boucle d'entraînement :
    - Note : `UnifiedPantaDataset.modality_ratio()`, `PantaMultiModal._get_optimizers_schedulers` et
      `build_sub_batch` (`training/utils.py`) utilisaient encore les anciens `Modalities.TEXT`/`PICTO` →
      migrés vers `TEXT_INPUT`/`PICTO_INPUT`/`PICTO_OUTPUT`/`SPEECH` (test :
      `tests/test_datasets/test_modality_ratio.py`). Restent à traiter pour les deux tâches combo :
      `optimizers_tasks`/`schedulers_tasks`, `manage_grad` et `PantaMultiModalOutput.compute_loss`
      (`model.py`) ne connaissent que `TEXT2SPEECH`/`TEXT2PICTO`/`PICTO2TEXT`.
    - [ ] Évaluer s'il faut mettre à jour le sampler ou non
    - [ ] Mettre à jour la fonction de perte combinée (texte + picto + speech)
    - [ ] Scheduler : à quel point le lr du modèle devra être bas
    - [ ] Mettre à jour la boucle d'entraînement — plus de DDP possible, et chaque forward n'utilise pas
          tous les paramètres
    - [ ] Mettre à jour la boucle d'évaluation en fonction des tâches
    - [ ] Geler/dégeler le LLM à la volée en fonction de la tâche tirée
- [ ] Ré-entraînement sur les données audio FT single voice (entraîner uniquement le decoder pour
      récupérer la voix)
- [ ] Collate d'inférence
- [ ] Nettoyage du git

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

`AvailableTasks` is the central enum tying everything together: each task (`TEXT2SPEECH`, `SPEECH2TEXT`, `TEXT2PICTO`,
`PICTO2TEXT`, `PICTO2TEXTPICTOSPEECH`, `TEXT2TEXTPICTOSPEECH`, `SPEECH2TEXTPICTOSPEECH`) declares its input/output
`Modalities` (`SPEECH_INPUT`, `SPEECH_OUTPUT`, `TEXT_INPUT`, `TEXT_OUTPUT`, `PICTO_INPUT`, `PICTO_OUTPUT` — input and
output sides are distinct members, there is no generic `TEXT`/`PICTO`/`SPEECH`; the JSON keys are `speech_path_input` /
`speech_path_output`, `text_input` / `text_output`, `pictos_path_input` / `pictos_path_output`) and which collate class
handles it —
both a plain and an `_instruct` variant (chat/instruction-formatted prompts, see
`data_processing/prompt_instruct.py` for the French prompt templates). When adding a new task or modality,
this is the file to extend first.

### Data pipeline (`src/panta_gen/data_processing/`)

- `dataset.py` — `UnifiedPantaDataset`, mixes multiple JSON-described datasets/tasks with per-task
  `importance` weights (see the `datasets:` block in the YAML configs) and reports `modality_ratio()`
  used by the optimizer setup above.
- `base_collate.py` / `collate.py` — per-task collate functions that batch raw JSON fields (`text_input`/`text_output`,
  `speech_path_input`/`speech_path_output`, `pictos_path_input`/`pictos_path_output`) into model-ready tensors via the
  processor. `PantaProcessor.apply_chat_template` always prepends `SYSTEM_PROMPT` (`prompt_instruct.py`).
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
