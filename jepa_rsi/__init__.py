"""jepa_rsi — Reference Latent JEPA & Verifiable Evaluation Framework (Public Apache 2.0)."""

from .matilda_graders import verify_matilda_task
from .rewards_v54 import compute_v54_reward
from .verifier import split_thinking

__all__ = [
    "verify_matilda_task",
    "compute_v54_reward",
    "split_thinking",
]
