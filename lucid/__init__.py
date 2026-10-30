"""LUCID: Latent Understanding through Causal Interventions in Diffusion.

Provides the `lucid` package namespace and shares the package search path with
`cdr` so both `import lucid.<module>` and `import cdr.<module>` resolve to the
same underlying modules and classes.
"""

from __future__ import annotations

from pathlib import Path

import cdr
from cdr import (
    bind_data,
    causal,
    clevr_data,
    clevr_train,
    cli,
    clip_bind,
    clip_cache,
    cogent_gen,
    config,
    credit,
    evaluate,
    gpu_queue,
    interp,
    lucid_3hop,
    model,
    optimize,
    rewards,
    rollout,
    stats,
    tasks,
    train,
)
from cdr.causal import CausalReport, run_causal, state_swap_report, twin_causal_report
from cdr.config import CREDIT_MODES, STOP_MODES, Config
from cdr.model import CDRModel
from cdr.rollout import Rollout, sample_trajectory, transition_log_prob

__version__ = "0.1.0"
__path__ = [str(Path(__file__).resolve().parent), str(Path(cdr.__file__).resolve().parent)]

LUCIDModel = CDRModel
LUCIDConfig = Config

__all__ = [
    "__version__",
    "CDRModel",
    "LUCIDModel",
    "Config",
    "LUCIDConfig",
    "CREDIT_MODES",
    "STOP_MODES",
    "Rollout",
    "CausalReport",
    "sample_trajectory",
    "transition_log_prob",
    "run_causal",
    "state_swap_report",
    "twin_causal_report",
    "bind_data",
    "causal",
    "clevr_data",
    "clevr_train",
    "cli",
    "clip_bind",
    "clip_cache",
    "cogent_gen",
    "config",
    "credit",
    "evaluate",
    "interp",
    "lucid_3hop",
    "model",
    "optimize",
    "rewards",
    "rollout",
    "stats",
    "tasks",
    "train",
]
