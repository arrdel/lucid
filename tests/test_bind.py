import torch

from cdr.config import Config
from cdr.model import CDRModel
from cdr.tasks import Batch


def test_one_object_read_uses_a_single_slot():
    cfg = Config(
        task="clevr",
        n_slots=1,
        slot_dim=8,
        hidden=32,
        feat_dim=4,
        question_dim=4,
        n_classes=2,
        k_max=2,
        t_max=2,
        one_object=True,
        side_dim=4,
        struct_classes=6,
    )
    model = CDRModel(cfg)
    scene = torch.zeros(2, 3, 4)
    scene[:, 0, 0] = 1
    scene[:, 1, 1] = 1
    question = torch.zeros(2, 4)
    tokens, _ = model.encode(scene, question)
    assert torch.count_nonzero(tokens[0, 2]) == 0
    latent = torch.randn(2, 1, 8)
    t = torch.ones(2, dtype=torch.long)
    h = torch.zeros(2, 32)
    prefix = torch.zeros(2, 8)
    mean, weights = model.transition_mean(latent, t, tokens, h, prefix)
    assert mean.shape == (2, 1, 8)
    assert weights.shape == (2, 1, 1)
    states = mean[:, None, :, :].expand(2, 2, 1, 8).contiguous()
    valid = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
    logits = model.decode(states, valid, h)
    assert logits.shape == (2, 2)
    _ = Batch(scene, question, torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))


def test_pointer_query_disentangles_two_queried_colors():
    cfg = Config(
        task="clevr",
        n_slots=1,
        slot_dim=8,
        hidden=32,
        feat_dim=15,
        question_dim=16,
        n_classes=2,
        k_max=2,
        t_max=2,
        one_object=True,
        side_dim=4,
        struct_classes=6,
    )
    model = CDRModel(cfg)
    scene = torch.zeros(4, 3, 15)
    scene[:, 0, 0] = 1.0  # color 0 at slot 0
    scene[:, 0, 11] = 0.2
    scene[:, 0, -1] = 1.0
    scene[:, 1, 1] = 1.0  # color 1 at slot 1
    scene[:, 1, 11] = 0.8
    scene[:, 1, -1] = 1.0
    question = torch.zeros(4, 16)
    question[:, 0] = 1.0       # query A = color 0
    question[:, 8 + 1] = 1.0   # query B = color 1
    idx0, _ = model.queried_slot(scene, question, 0)
    idx1, _ = model.queried_slot(scene, question, 1)
    assert torch.all(idx0 == 0)
    assert torch.all(idx1 == 1)
    g0 = model.state_ground_target(scene, question, None, 0)
    g1 = model.state_ground_target(scene, question, None, 1)
    assert not torch.allclose(g0, g1)
