"""Experiment configuration.

Credit modes match the proposal's three estimators. Stop modes match the
two halting decisions and the fixed-budget control.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


CREDIT_MODES = ("broadcast", "terminal_critic", "state_measured", "inner_step")
STOP_MODES = ("fixed", "reason", "denoise", "both")


@dataclass
class Config:
    task: str = "spatial"
    seed: int = 0
    steps: int = 200
    pretrain_steps: int = 50
    batch_size: int = 32
    group_size: int = 4
    n_slots: int = 4
    slot_dim: int = 16
    hidden: int = 64
    feat_dim: int = 5
    question_dim: int = 3
    n_classes: int = 5
    k_max: int = 3
    t_max: int = 4
    sigma: float = 0.3
    gamma: float = 0.99
    clip_eps: float = 0.2
    kl_beta: float = 0.01
    lr: float = 3e-4
    lambda_ans: float = 1.0
    lambda_ground: float = 0.2
    lambda_struct: float = 0.5
    lambda_comp: float = 0.01
    probe_answers: bool = False
    decoder_samples: int = 1
    credit: str = "state_measured"
    stop: str = "fixed"
    discrete_bins: int = 4
    eval_batches: int = 10
    log_every: int = 10
    out_dir: str = "runs/spatial_cdr"
    use_images: bool = False
    grid: int = 4
    struct_classes: int = 0
    side_dim: int = 0
    one_object: bool = False

    def __post_init__(self) -> None:
        if self.credit not in CREDIT_MODES:
            raise ValueError(f"credit must be one of {CREDIT_MODES}, got {self.credit}")
        if self.stop not in STOP_MODES:
            raise ValueError(f"stop must be one of {STOP_MODES}, got {self.stop}")
        if self.task not in ("spatial", "temporal", "clevr"):
            raise ValueError(f"unknown task {self.task}")

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")
