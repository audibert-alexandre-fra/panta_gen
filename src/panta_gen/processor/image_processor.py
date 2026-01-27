import os
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from PIL import Image
from transformers.image_utils import ChannelDimension
from typing_extensions import override
from typing import Any
import pathlib

from transformers.utils.chat_template_utils import Tensor


def convert_png_image(path_to_png: str) -> "PIL.Image.Image":
    image = Image.open(path_to_png)
    # Convert palette ("P") to RGBA first
    if image.mode == "P":
        image = image.convert("RGBA")
    # If the image has transparency, replace it with a white background
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))  # white background
        background.paste(image, mask=image.split()[3])  # alpha channel as mask
        image = background
    else:
        image = image.convert("RGB")  # ensure RGB for other modes
    return image

def save_concatenated_image(path_list: list[str], path_to_save: str):
    """
    Concatène toutes les images d'un item et sauvegarde en PNG dans le répertoire courant.
    """
    images = preprocess_path(path_list)
    # Récupérer les tailles
    widths, heights = zip(*(img.size for img in images))
    total_width = sum(widths)
    max_height = max(heights)
    new_im = Image.new('RGB', (total_width, max_height), (255, 255, 255))
    x_offset = 0
    for im in images:
        new_im.paste(im, (x_offset, 0))
        x_offset += im.size[0]
    filename = f"{path_to_save}"
    new_im.save(filename)
    return filename

def preprocess_path(images: list[list] | list | Any) -> list[list] | list | Any:
    if isinstance(images, list):
        return [
            preprocess_path(images=image) for image in images
        ]
    else:
        if (isinstance(images, str) or isinstance(images, pathlib.PosixPath)) and str(images).endswith(".png"):
            return convert_png_image(images)
        else:
            return images



class ImagePreprocessorPanta(PixtralImageProcessor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.picto2id: dict | None = None
        self.id2picto: dict | None = None
        self.id_special_token: list | None = None
        self.special_tokens: list = ["CLS", "PAD"]
        self.path_to_picto = pathlib.Path(__file__).resolve().parent.parent.parent.parent / "arasaac"
        self.init_vocabulary()

    @property
    def length(self):
        return len(self.picto2id)
    
    def init_vocabulary(self) -> None:
        picto2id = {}
        id = -1
        for token in self.special_tokens:
            id += 1
            picto2id[token] = id
        self.id_special_token = [v for v in picto2id.values()]
        for data in sorted(self.path_to_picto.iterdir()):
            if data.name.endswith(".png"):
                id += 1
                picto2id[data.name] = id
        assert len(picto2id) == len(set([id for id in picto2id.values()]))
        self.picto2id = picto2id
        self.id2picto = {v:k for k,v in picto2id.items()}
    
    def decode(self, tokens: Tensor | list[int], path_to_save: str="picto.png") -> None:
        if isinstance(tokens, list):
            path_list = [ self.path_to_picto / self.id2picto[id] for id in tokens if id not in self.id_special_token]
        elif isinstance(tokens, Tensor):
            path_list = [ self.path_to_picto / self.id2picto[id.item()] for id in tokens if id.item() not in self.id_special_token]
        else:
            type_error = type(tokens)
            raise ValueError(f"The decoding type in decode is not supported: {type_error}")
        save_concatenated_image(path_list=path_list, path_to_save=path_to_save)

    @override
    def preprocess(self,
                   images,
                   *args,
                   **kwargs
            ):
        images = preprocess_path(images=images)
        return super().preprocess(images, *args, **kwargs)


if __name__ == '__main__':
    processor = ImagePreprocessorPanta("mistralai/Ministral-3-8B-Base-2512")