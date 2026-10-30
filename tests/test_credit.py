import torch

from cdr.credit import (
    broadcast_advantage,
    state_measured_advantage,
    terminal_critic_advantage,
)


def test_broadcast_copies_one_outcome_onto_every_state():
    terminal = torch.tensor([1.0, 3.0, 0.0, 2.0])
    valid = torch.ones(4, 3, dtype=torch.bool)
    adv = broadcast_advantage(terminal, valid, group_size=2)
    assert torch.allclose(adv[:, 0], adv[:, 1])
    assert torch.allclose(adv[:, 1], adv[:, 2])
    grouped = adv[:, 0].view(2, 2)
    assert torch.allclose(grouped.mean(dim=-1), torch.zeros(2), atol=1e-5)


def test_terminal_critic_has_no_intermediate_reward():
    terminal = torch.tensor([1.0, 0.0])
    valid = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    values = torch.zeros(2, 3)
    adv, target = terminal_critic_advantage(terminal, valid, values, gamma=0.5)
    assert torch.allclose(target[0], torch.tensor([0.25, 0.5, 1.0]))
    assert target[1, 2] == 0
    assert torch.allclose(adv, target)


def test_state_measured_uses_the_reward_at_that_state():
    rewards = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    valid = torch.ones(2, 2, dtype=torch.bool)
    valid[1, 1] = False
    values = torch.zeros(2, 2)
    adv, target = state_measured_advantage(rewards, valid, values, gamma=0.5)
    assert torch.allclose(target[0], torch.tensor([0.0, 1.0]))
    assert target[1, 1] == 0
    assert adv[1, 0] == 2
