import tempfile

from torch import nn
import torch
from torch.optim import Adam

from panta_gen.training.utils import CosineSchedulerWithInternalState


def test_cosine_scheduler_init():
    model = nn.Linear(10, 10)
    optim = Adam(model.parameters())
    scheduler = CosineSchedulerWithInternalState(optim, t_initial=10)


def test_move_lr():
    model = nn.Linear(10, 10)
    optim = Adam(model.parameters(), lr=1e-3)
    scheduler = CosineSchedulerWithInternalState(optim, t_initial=10)
    scheduler.inter_step = 3
    scheduler.step()
    assert optim.param_groups[0]["lr"] != 1e-3

def test_save_reload():
    model = nn.Linear(10, 10)
    optim = Adam(model.parameters(), lr=1e-3)
    scheduler = CosineSchedulerWithInternalState(optim, t_initial=10)
    scheduler.inter_step = 5
    scheduler.step()
    lr = optim.param_groups[0]["lr"]
    with tempfile.TemporaryDirectory() as tmpdir:

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        torch.save(checkpoint, f"{tmpdir}/checkpoint.pth")
        checkpoint = torch.load(f"{tmpdir}/checkpoint.pth")

        model.load_state_dict(checkpoint["model"])
        optim.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        assert lr == optim.param_groups[0]["lr"]
        scheduler.step()
        assert lr >= optim.param_groups[0]["lr"]
        print(scheduler.inter_step)


if __name__ == "__main__":
    test_save_reload()

