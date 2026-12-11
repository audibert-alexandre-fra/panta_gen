""" UTMOSv2 worker of the audio GRPO (UtmosScorer in utils_grpo_audio.py). Runs with the python of the UTMOSv2 venv, NOT the
venv of panta_gen (do not import panta_gen here): see dataset_instruct_judged/grpo/setup_utmos_venv.sh.

Protocol (stdin / stdout, length-prefixed pickles): the worker sends "ready" once the model is loaded, then for each
request (a list of 16 kHz float32 waveforms) answers {"mos": float32 array, "speaker": float32 array or None}, or
{"error": "..."}. A None request stops it. Everything else the worker (or UTMOSv2) prints goes to stderr.

Speaker similarity (optional, --speaker_reference): cosine between the ECAPA-TDNN embedding (speechbrain/spkrec-ecapa-voxceleb,
local snapshot --speaker_snapshot) of each waveform and the reference embedding of the fixed voice
(dataset_instruct_judged/grpo/build_speaker_reference.py). ECAPA is deterministic (no crops).

Determinism: the inference of UTMOSv2 draws random crops (and an inner mixup) with numpy. Each waveform is processed with
the same seeds (seed + repetition), so a waveform always gets the same MOS and the in-group differences of the GRPO come
from the audios, not from the noise of the crops. The MOS is the mean over num_repetitions draws.
"""
import argparse
import os
import pickle
import struct
import sys
import traceback


def main() -> None:
    # Protocol channel: the original stdout; every print (UTMOSv2 "Loaded checkpoint ...", warnings) goes to stderr
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    protocol_in = sys.stdin.buffer

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--remove_silent_section", action="store_true")
    parser.add_argument("--config", default="fusion_stage3")
    parser.add_argument("--predict_dataset", default="sarulab")
    parser.add_argument("--speaker_reference", default=None, help="ecapa_fixed_voice.pt: enables the speaker similarity")
    parser.add_argument("--speaker_snapshot", default=None, help="local snapshot of speechbrain/spkrec-ecapa-voxceleb")
    args = parser.parse_args()

    import numpy as np
    import torch
    import utmosv2
    from utmosv2.dataset._schema import InMemoryData
    from utmosv2.utils import get_dataset

    def send(obj) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        protocol_out.write(struct.pack("<Q", len(payload)))
        protocol_out.write(payload)
        protocol_out.flush()

    def receive():
        header = protocol_in.read(8)
        if len(header) < 8:
            return None
        (size,) = struct.unpack("<Q", header)
        return pickle.loads(protocol_in.read(size))

    device = torch.device(args.device)
    model = utmosv2.create_model(pretrained=True, config=args.config, device=device)
    model._model.eval().to(device)
    cfg = model._cfg
    cfg.dataset.remove_silent_section = args.remove_silent_section

    @torch.no_grad()
    def predict(waveforms: list) -> np.ndarray:
        # One item per (waveform, repetition), each with its own fixed seed, then batched forwards (the items have a fixed
        # shape whatever the length of the waveform: crops of fixed duration)
        items = []
        for waveform in waveforms:
            dataset = get_dataset(cfg, InMemoryData(data=np.asarray(waveform, dtype=np.float32), dataset_name=args.predict_dataset), cfg.phase)
            for repetition in range(args.num_repetitions):
                np.random.seed(args.seed + repetition)
                items.append(dataset[0])
        predictions = []
        for start in range(0, len(items), args.batch_size):
            batch = torch.utils.data.default_collate(items[start:start + args.batch_size])
            inputs = [tensor.to(device, non_blocking=True) for tensor in batch[:-1]] # the last one is the target MOS
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                predictions.append(model._model(*inputs).squeeze(1).float().cpu().numpy())
        predictions = np.concatenate(predictions).reshape(len(waveforms), args.num_repetitions)
        return predictions.mean(axis=1).astype(np.float32)

    speaker_model, speaker_reference = None, None
    if args.speaker_reference is not None:
        import tempfile
        import torchaudio
        # speechbrain 1.0.3 calls torchaudio.list_audio_backends() at import, removed in torchaudio 2.9+ (the waveforms
        # are given as tensors, the backends of torchaudio are never used)
        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.speaker import EncoderClassifier
        # hyperparams.yaml points pretrained_path to the Hub repo id: force the local snapshot. Own temporary savedir per
        # worker (speechbrain links the files there: no race between the ranks of a node)
        speaker_model = EncoderClassifier.from_hparams(
            source=args.speaker_snapshot, savedir=tempfile.mkdtemp(prefix="ecapa_"), run_opts={"device": str(device)},
            overrides={"pretrained_path": args.speaker_snapshot},
        )
        speaker_model.eval()
        speaker_reference = torch.nn.functional.normalize(
            torch.load(args.speaker_reference, map_location="cpu")["embedding"].float(), dim=0).to(device)

    @torch.no_grad()
    def speaker_similarity(waveforms: list) -> np.ndarray:
        # One waveform at a time (variable lengths, no padding effect on the statistics pooling), fp32
        cosines = []
        for waveform in waveforms:
            audio = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)).to(device).unsqueeze(0)
            embedding = torch.nn.functional.normalize(speaker_model.encode_batch(audio).squeeze().float(), dim=0)
            cosines.append((embedding @ speaker_reference).item())
        return np.asarray(cosines, dtype=np.float32)

    send("ready")
    while True:
        request = receive()
        if request is None:
            break
        try:
            send({"mos": predict(request), "speaker": speaker_similarity(request) if speaker_model is not None else None})
        except Exception:
            send({"error": traceback.format_exc()})


if __name__ == "__main__":
    main()
