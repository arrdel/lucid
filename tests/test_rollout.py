import torch

from cdr.config import Config
from cdr.model import CDRModel
from cdr.rollout import sample_trajectory
from cdr.tasks import sample_batch


def _cfg(**kwargs) -> Config:
    base = dict(
        steps=1,
        pretrain_steps=1,
        batch_size=4,
        group_size=2,
        hidden=32,
        slot_dim=8,
        k_max=2,
        t_max=3,
        n_classes=5,
    )
    base.update(kwargs)
    return Config(**base)


def test_fixed_horizon_executes_every_state_and_inner_step():
    cfg = _cfg(stop="fixed")
    model = CDRModel(cfg)
    batch = sample_batch("spatial", 4, cfg.n_slots, torch.Generator().manual_seed(0))
    rollout = sample_trajectory(model, batch, cfg)
    assert torch.equal(rollout.valid, torch.ones(4, 2, dtype=torch.bool))
    assert torch.equal(rollout.inner_steps, torch.full((4, 2), 3.0))
    assert torch.allclose(rollout.cost, torch.full((4,), 2 * (1 + 3.0)))


def test_biased_stop_heads_shorten_the_two_horizons_separately():
    cfg = _cfg(stop="both")
    model = CDRModel(cfg)
    model.reason_head.bias.data.fill_(8.0)
    model.denoise_head.bias.data.fill_(8.0)
    batch = sample_batch("spatial", 8, cfg.n_slots, torch.Generator().manual_seed(1))
    rollout = sample_trajectory(model, batch, cfg)
    assert torch.equal(rollout.valid[:, 0], torch.ones(8, dtype=torch.bool))
    assert int(rollout.valid[:, 1].sum()) == 0
    assert torch.all(rollout.inner_steps[:, 0] == 1)
