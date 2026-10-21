""" Folder processing json path"""
import logging
import os
from torch import ne
from tqdm import tqdm

from panta_gen.data_processing.utils import audio_meta_data, nettoyer_texte, read_json, save_json
from panta_gen.processor.base_processor import PantaProcessor


NB_MIN_WORDS = 1
NB_MIN_PICTO = 1
MIN_DURATION_SPEECH = 1


def process_text(text: str) -> bool:
    """Process text and check if it is valid"""
    if len(text) == 0:
        logging.debug(f"Empty text {text}")
        return False
    elif len(text.split()) < NB_MIN_WORDS:
        logging.debug(f"Too short text {text}")
        return False
    return True


def process_picto(picto: list[str], processor: PantaProcessor, text: str | None) -> bool:
    """Process picto and check if it is valid"""
    if text is not None:
        if False:#len(nettoyer_texte(text)) > len(picto) * 2.5: # To removes
            print(len(picto), len(nettoyer_texte(text)))
            print(nettoyer_texte(text))
            print(f"Text is too long compared to picto, text: {text}, picto: {picto}")
            return False
    if isinstance(picto, list):
        if len(picto) == 0:
            logging.debug(f"Empty picto {picto}")
            return False
        elif len(picto) < NB_MIN_PICTO:
            logging.debug(f"Too short picto {picto}")
            return False
        # try to process picto
        try:
            processor.encode_picto(images=[picto], add_special_text_token=None)
        except Exception as e:
            logging.debug(f" Error during picto processing {e}, picto: {picto}")
            return False
    else:
        logging.debug(f"Picto should be a list of pictos")
        return False
    return True


def process_speech(speech_path: str | list) -> bool:
    """Process speech and check if it is valid"""
    try:
        if not isinstance(speech_path, list):
            audio_info = audio_meta_data(speech_path)
        else:
            audio_info = audio_meta_data(audio_path=speech_path[1], tar_path=speech_path[0])
        duration = audio_info["duration"]
        if duration < MIN_DURATION_SPEECH:
            logging.debug(f"Too short speech {speech_path}")
            return False
        return True
    except Exception as e:
        logging.error(e)
        return False



def process_json(json_path: str, processor: PantaProcessor, name_json: str) -> None:
    """ Remove unvalid element in json path """
    data = read_json(json_path)
    to_keep = []
    for index, single_data in enumerate(data):
        if len(single_data.keys()) == 0:
            continue
        valide = True
        for key in single_data.keys():
            if key in ("text", "text_input", "text_output"):
                if not process_text(single_data[key]):
                    valide = False
                    continue
            elif key in ("speech_path", "speech_path_input", "speech_path_output"):
                if not process_speech(single_data[key]):
                    valide = False
                    continue
            elif key in ("pictos_path", "pictos_path_input", "pictos_path_output"):
                text = single_data.get("text", single_data.get("text_output", single_data.get("text_input", None)))
                if not process_picto(single_data[key], processor=processor, text=text):
                    valide = False
                    continue
            else:
                print(f"Unknown key in json path: {key} ")
                raise ValueError
        if valide:
            to_keep.append(single_data)
    if len(to_keep) == 0:
        raise ValueError(" Empty json path ")
    print(f"Number of valid json path {len(to_keep)}")
    save_json(name_json, to_keep)
    return to_keep


