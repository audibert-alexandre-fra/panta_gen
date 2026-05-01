import argparse
import contextlib
from pathlib import Path

import torch

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from torch.nn.parallel import DistributedDataParallel as DDP
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader_pre_tokenize, build_datasets_pre_tokenize, build_sub_batch, display_learning_rate, eval_steps, get_dtype, set_seed
import logging
import torch
import mlflow
import logging
from time import time
import torch.distributed as dist
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, load_optimizers_and_steps, save_optimizers_and_steps, setup_ddp