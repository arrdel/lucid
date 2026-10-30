import torch

from cdr.rewards import compose_reward, grounding_reward


def test_grounding_does_not_read_the_label():
    state = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    embed = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    first = grounding_reward(state, embed)
    second = grounding_reward(state, embed)
    assert torch.equal(first, second)
    assert first[0] > first[1]


def test_compose_is_the_weighted_sum_of_measurements():
    total = compose_reward(
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        torch.tensor([0.0]),
        lambda_ans=1.0,
        lambda_ground=0.2,
        lambda_struct=0.5,
    )
    assert torch.allclose(total, torch.tensor([1.1]))
