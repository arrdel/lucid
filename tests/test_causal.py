import torch

from cdr.causal import _rate


def test_factor_rate_ignores_pairs_outside_the_mask():
    flag = torch.tensor([True, False, True, False])
    mask = torch.tensor([True, True, False, False])
    assert _rate(flag, mask) == 0.5


def test_twin_causal_report_runs_on_binding_batch():
    from cdr.causal import twin_causal_report
    from cdr.config import Config
    from cdr.model import CDRModel
    from cdr.tasks import Batch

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
    scene = torch.zeros(8, 10, 15)
    scene[:, 0, 0] = 1.0
    scene[:, 0, 11] = 0.25
    scene[:, 0, -1] = 1.0
    scene[:, 1, 1] = 1.0
    scene[:, 1, 11] = 0.75
    scene[:, 1, -1] = 1.0
    scene[:, 2, 2] = 1.0
    scene[:, 2, 11] = 0.50
    scene[:, 2, -1] = 1.0
    question = torch.zeros(8, 16)
    question[:, 0] = 1.0
    question[:, 8 + 1] = 1.0
    batch = Batch(
        scene=scene,
        question=question,
        answer=torch.ones(8, dtype=torch.long),
        relation=torch.full((8,), 3, dtype=torch.long),
        unrelated=torch.zeros(8, dtype=torch.long),
        factor_id=torch.zeros(8, dtype=torch.long),
        side=torch.zeros(8, 4),
    )
    rep = twin_causal_report(model, batch, cfg, seed=0)
    assert "iia_state0_flip_A" in rep
    assert "iia_state1_flip_B" in rep
    assert len(rep["clock_state0_flip_A"]) == cfg.t_max + 1
