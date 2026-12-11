""" Image processor for Panta and deal with pictogrammes"""
from dataclasses import dataclass
from enum import IntEnum
import json
from logging import warning
import os
import torch
from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from PIL import Image
from typing_extensions import override
from typing import Any
import pathlib
from torch.nn.utils.rnn import pad_sequence
from transformers.utils.chat_template_utils import Tensor
import pathlib
import zipfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def convert_png_image(path_to_png: str, target_size: int = 224) -> "PIL.Image.Image":
    """Convert path to PNG, remove transparency, and resize to a smaller square size.

    Args:
        path_to_png (str): path to the .png
        target_size (int): target size for width and height (square)

    Returns:
        PIL.Image.Image: RGB image ready for processor
    """
    image = Image.open(path_to_png)

    # Convert palette or RGBA to RGB
    if image.mode == "P":
        image = image.convert("RGBA")

    if image.mode == "RGBA":
        # Replace transparency with white background
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    else:
        image = image.convert("RGB")

    # Resize to target size (square)
    if image.size != (target_size, target_size):
        image = image.resize((target_size, target_size), resample=Image.BILINEAR)

    return image



def save_concatenated_image(path_list: list[str], path_to_save: str, path_to_picto: str|None=None) -> str:
    """ Save image concatenation

    Args:
        path_list (list[str]): List of images name
        path_to_save (str): Path to save concatenated image
        path_to_picto (str|None): Path to access to pictos, should not be None

    Returns:
        str: Path to the saved image
    """
    if path_to_picto is None:
        raise ValueError("You should set the environnement variable PATH_TO_PICTO to the file arasaac.zip")
    images = preprocess_path(images=path_list, path_to_picto=path_to_picto)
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


def preprocess_path(images, path_to_picto, zip_obj=None):
    """Load images from folder or zip, assuming the name exists in the zip."""
        # Cas zip
    path_to_picto = Path(path_to_picto).resolve()
    if path_to_picto.suffix == ".zip":
        if zip_obj is None:
            zip_obj = zipfile.ZipFile(path_to_picto)

    if isinstance(images, list):
        return [preprocess_path(image, path_to_picto, zip_obj) for image in images]

    if isinstance(images, (str, pathlib.Path, int)):
        images = str(images)
        if not images.endswith(".png"):
            images += ".png"

        path_to_picto = pathlib.Path(path_to_picto)

        # Cas dossier normal
        if path_to_picto.is_dir():
            return convert_png_image(path_to_picto / images)
        if path_to_picto.suffix == ".zip":
            # On suppose que le fichier est dans le zip, on ouvre directement
            with zip_obj.open(f"arasaac/{Path(images).name}") as f:
                return convert_png_image(f)
    return images


@dataclass(frozen=True)
class SpecialTokenAudio:
    id: int
    label: str
    description: str

    def to_dict(self):
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description
        }

SPECIAL_TOKENS_AUDIO = [
    {
        "id": 0,
        "label": "bos",
        "description": "start of sentence"
    },
    {
        "id": 1,
        "label": "pad",
        "description": "padding"
    },
    {
        "id": 2,
        "label": "text",
        "description": "Token Text"
    },
    {
        "id": 3,
        "label": "eos",
        "description": "end of sentence"
    },
]


class ImagePreprocessorPanta(PixtralImageProcessor):
    def __init__(self, model_max_length: int, path_to_json_vocab: str | None = None, *args, **kwargs):
        """ Constructor of Panta. Herite from Mistral ToDo change is it is needed

        Args:
            model_max_length (int): Maximum length of the output
        """
        super().__init__(*args, **kwargs)
        self.model_max_length = model_max_length
        self.picto2id: dict | None = None
        self.id2picto: dict | None = None
        self.id_special_token: list | None = None
        self.special_tokens: list = SPECIAL_TOKENS_AUDIO
        current_path = pathlib.Path(__file__).resolve().parent
        path_to_json_vocab = current_path / "vocab_picto.json"
        # if not (os.path.exists(path_to_json_vocab)):
        #     raise FileNotFoundError(f"File {path_to_json_vocab} does not exist")
        self.picto_info = json.load(open(path_to_json_vocab))
        self._init_vocabulary()

    def to_dict(self) -> dict:
        """ Saved as a PixtralImageProcessor: ProcessorMixin.from_pretrained first loads every sub-processor with its Auto
        class (AutoImageProcessor does not know ImagePreprocessorPanta), then PantaProcessor.from_pretrained replaces it by
        the ImagePreprocessorPanta it builds itself """
        output = super().to_dict()
        output["image_processor_type"] = "PixtralImageProcessor"
        return output

    @property
    def vocab_size(self) -> int:
        """Return the length of the vocabulary."""
        return len(self.picto2id)

    def _init_vocabulary(self) -> None:
        """ Initialize the vocabulary"""
        picto2id = {} # Final vocabulary
        for token in self.special_tokens: # Add special tokens
            picto2id[token["label"]] = token["id"]
            setattr(self, token["label"] + '_token', token["label"]) # Add special tokens
            setattr(self, token["label"] + '_token_id', token["id"]) # Add special tokens
        nb_special_tokens = len(self.special_tokens)
        self.id_special_token = [token["id"] for token in self.special_tokens]
        for data in self.picto_info:
            data["id"] += nb_special_tokens
            picto2id[str(data["id_arasaac"]) + ".png"] = data["id"]
        assert len(picto2id) == len(set([id for id in picto2id.values()])) # Check if the vocabulary is unique
        assert list(range(len(picto2id))) == list(sorted(picto2id.values(), reverse=False)) # Sanity check no space in the vocabulary
        self.picto2id = picto2id # Set the final vocabulary
        self.id2picto = {v:k for k,v in picto2id.items()} # Reverse vocabulary
    
    def decode(
            self,
            tokens: Tensor | list[int],
            remove_special_token: bool=False,
            save_image: bool=False,
            path_to_save: str="picto.png"
        ) -> list[str]:
        """ Decode the output of the model

        Args:
            tokens (Tensor | list[int]): Output of the model
            remove_special_token (bool, optional): Remove special token. Defaults to False.
            save_image (bool, optional): If we want to save the image in path to save image Warning to save images remove special token should be True. Defaults to False.
            path_to_save (str, optional): Path to save images. Defaults to "picto.png".

        Raises:
            ValueError: _description_

        Returns:
            list[str]: Path to picto + special tokens
        """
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
            save_concatenated_image(path_list=path_list, path_to_save=path_to_save, path_to_picto=os.getenv("PATH_TO_PICTO", None))
        elif save_image:
            warning("The decoding type in decode is not supported: due to remove special token is False and save image is True")
        return path_list
    
    def encode_batch(self,
                     images: list[list[str]],
                     add_special_text_token: list[int] | None = None
        ) -> dict[str, torch.Tensor]:
        """ Encode picto path to their id

        Args:
            images (list[list[str]]): list of picto paths
            add_special_text_token (list[int] | None, optional): The numbers of special text. Defaults to None.

        Returns:
            dict[str, torch.Tensor]: input_ids_picto, attention_mask_picto
        """
        picto_id = [
            [self.picto2id[self.bos_token]] + [self.picto2id[str(picto) if str(picto).endswith(".png") else str(picto)+".png"] for picto in image] + [self.picto2id[self.eos_token]]
            for image in images
        ]
        if add_special_text_token is not None:
            assert len(add_special_text_token) == len(images), "The length of add_special_text_token and images should be the same"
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
        """ Simple overide to allow the image processor to process path directly"""
        images = preprocess_path(images=images, path_to_picto=os.getenv("PATH_TO_PICTO", None))
        return super().preprocess(images, *args, **kwargs)
    