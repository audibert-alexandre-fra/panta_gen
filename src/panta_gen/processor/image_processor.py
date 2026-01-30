from logging import warning
import os
import torch
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from PIL import Image
from transformers.image_utils import ChannelDimension
from typing_extensions import override
from typing import Any
import pathlib
from torch.nn.utils.rnn import pad_sequence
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


def save_concatenated_image(path_list: list[str], path_to_save: str, path_to_picto: str) -> str:
    """
    Concatène toutes les images d'un item et sauvegarde en PNG dans le répertoire courant.
    """
    images = preprocess_path(images=path_list, path_to_picto=path_to_picto)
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

def preprocess_path(images: list[list] | list | Any, path_to_picto: str) -> list[list] | list | Any:
    if isinstance(images, list):
        return [
            preprocess_path(images=image, path_to_picto=path_to_picto) for image in images
        ]
    else:
        if (isinstance(images, str) or isinstance(images, pathlib.PosixPath)) and str(images).endswith(".png"):
            return convert_png_image(path_to_picto / images)
        else:
            return images



class ImagePreprocessorPanta(PixtralImageProcessor):
    def __init__(self, model_max_length: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_max_length = model_max_length
        self.picto2id: dict | None = None
        self.id2picto: dict | None = None
        self.id_special_token: list | None = None
        self.special_tokens: list = [("CLS", "bos"), ("PAD", "pad"), ("TEXT", "text"), ("EOS", "eos")]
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
            picto2id[token[0]] = id
            setattr(self, token[1] + '_token', token[0])
            setattr(self, token[1] + '_token_id', id)
        self.id_special_token = [v for v in picto2id.values()]
        for data in sorted(self.path_to_picto.iterdir()):
            if data.name.endswith(".png"):
                id += 1
                picto2id[data.name] = id
        assert len(picto2id) == len(set([id for id in picto2id.values()]))
        self.picto2id = picto2id
        self.id2picto = {v:k for k,v in picto2id.items()}
    
    def decode(self, tokens: Tensor | list[int], remove_special_token: bool=False, save_image: bool=False, path_to_save: str="picto.png") -> None:
        if isinstance(tokens, Tensor):
            tokens = tokens.tolist()
        if isinstance(tokens, list):
            if not remove_special_token:
                path_list = [self.id2picto[id] for id in tokens]
            else:
                path_list = [self.id2picto[id] for id in tokens if id not in self.id_special_token]
        else:
            type_error = type(tokens)
            raise ValueError(f"The decoding type in decode is not supported: {type_error}")
        if remove_special_token and save_image:
            save_concatenated_image(path_list=path_list, path_to_save=path_to_save, path_to_picto=self.path_to_picto)
        elif save_image:
            warning("The decoding type in decode is not supported: due to remove special token is False and save image is True")
        return path_list
    
    def encode_batch(self,
                     images: list[list[str]],
                     add_special_text_token: list[int] | None = None
        ) -> Tensor:
        picto_id = [
            [self.picto2id[self.bos_token]] + [self.picto2id[picto] for picto in image] + [self.picto2id[self.eos_token]]
            for image in images
        ]
        if add_special_text_token is not None:
            assert len(add_special_text_token) == len(images)
            picto_id = [ [self.text_token_id]*nb_text_token + single_id
                        for nb_text_token, single_id in zip(add_special_text_token, picto_id)
                    ]
        picto_id = [torch.tensor(id) for id in picto_id]
        picto_id = pad_sequence(picto_id,  padding_value=self.pad_token_id, batch_first=True, padding_side="left")
        picto_id_truncatenated = picto_id[:, :self.model_max_length]
        attention_mask = torch.where(picto_id_truncatenated == self.pad_token_id, 0, 1)
        dict_outputs = {
            "input_ids_picto": picto_id_truncatenated,
            "attention_mask_picto": attention_mask
        }
        return dict_outputs
        


    @override
    def preprocess(self,
                   images,
                   *args,
                   **kwargs
            ):
        images = preprocess_path(images=images, path_to_picto=self.path_to_picto)
        return super().preprocess(images, *args, **kwargs)


if __name__ == '__main__':
    processor = ImagePreprocessorPanta("mistralai/Ministral-3-8B-Base-2512")