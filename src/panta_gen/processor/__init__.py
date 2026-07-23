from transformers import AutoConfig, AutoModel

from panta_gen.processor.audio_tokenizer import BiCodecPantaConfig, BiCodecPantaTokenizer

AutoConfig.register("bicodec_panta", BiCodecPantaConfig)
AutoModel.register(BiCodecPantaConfig, BiCodecPantaTokenizer)
