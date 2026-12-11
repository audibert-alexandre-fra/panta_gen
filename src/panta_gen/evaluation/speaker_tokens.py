import torch

# Raw BiCodec codes (no speaker_offset): per-position majority vote over 500 audios > 6 s of the jean_zay_ft_audio dataset,
# see jean_zay_ft_audio/build_speaker_tokens.py
SPEAKER_TOKENS = torch.tensor(
    [
        1654, 241, 2616, 983, 870, 2507, 122, 1764, 3464, 2739, 1847,
        3361, 745, 3431, 2451, 2330, 2807, 3366, 1910, 2751, 534, 3464,
        2808, 2500, 325, 1997, 3777, 2441, 875, 3589, 1346, 3506
    ]
)
