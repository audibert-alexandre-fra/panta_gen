from torch.nn.utils import Dataloader
from panta_gen.data_processing.dataset import PantaDataset
from typing_extensions import override

class PantaDataloader(Dataloader):
    def __init__(self, datasets: list[PantaDataset],*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datasets = datasets