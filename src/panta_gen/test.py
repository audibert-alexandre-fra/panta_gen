from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor


processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu", init_with_config=False),
    text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
    speech_model_str="openai/whisper-large-v3",
    compress_audio_ration=4
)
print("===========================================")
#processor.save_pretrained("./panta_test")
# raise
print("===========================================")
p = PantaProcessor.from_pretrained("./panta_test", local_files_only=True, low_cpu_mem_usage=False, )
# print("===========================================")

# d = processor.to_dict()

# def find_non_serializable(obj, path="root"):
#     if isinstance(obj, dict):
#         for k, v in obj.items():
#             find_non_serializable(v, f"{path}.{k}")
#     elif isinstance(obj, list):
#         for i, v in enumerate(obj):
#             find_non_serializable(v, f"{path}[{i}]")
#     else:
#         try:
#             import json
#             json.dumps(obj)
#         except TypeError:
#             print(
#                 f"Objet non sérialisable trouvé à {path}: "
#                 f"{type(obj)} -> {obj}"
#             )

# find_non_serializable(d)

