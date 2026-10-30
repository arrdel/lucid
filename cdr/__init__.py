"""Causal Latent Diffusion Reasoning (LUCID / CDR) experiment code."""

from cdr.config import CREDIT_MODES, STOP_MODES, Config
from cdr.model import CDRModel

__version__ = "0.1.0"
LUCIDModel = CDRModel
LUCIDConfig = Config
