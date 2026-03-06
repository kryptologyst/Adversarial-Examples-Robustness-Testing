"""Adversarial Examples & Robustness Testing Package."""

__version__ = "1.0.0"
__author__ = "XAI Research Team"
__description__ = "Modern adversarial example generation and robustness evaluation for Explainable AI"

# Import main components
from src.attacks.base import create_attack, get_available_attacks
from src.models.architectures import create_model, get_available_models
from src.eval.metrics import RobustnessMetrics, compute_comprehensive_metrics
from src.utils.device import get_device, set_seed

__all__ = [
    "create_attack",
    "get_available_attacks", 
    "create_model",
    "get_available_models",
    "RobustnessMetrics",
    "compute_comprehensive_metrics",
    "get_device",
    "set_seed",
]
