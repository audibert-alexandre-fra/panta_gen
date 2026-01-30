from abc import ABC, abstractmethod
from panta_gen.processor.base_processor import PantaProcessor


class GroupedPantaCollate:
    def __init__(self, processor: PantaProcessor):
        self.processor = processor
        
    def __call__(self, batch):
        all_task = []
        for b in batch:
            all_task.append(b["task"])
        assert all(x == all_task[0] for x in all_task), "Only one type of task"
        return all_task[0].value.collate(batch, self.processor)


class PantaCollate(ABC):
    @abstractmethod
    def __call__(self, batch, processor: PantaProcessor):
        raise NotImplementedError