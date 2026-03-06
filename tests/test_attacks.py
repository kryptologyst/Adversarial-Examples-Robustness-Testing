"""Tests for adversarial attack implementations."""

import pytest
import torch
import torch.nn as nn
from src.attacks.base import FGSMAttack, PGDAttack, CWL2Attack, create_attack
from src.utils.device import get_device, set_seed


class SimpleModel(nn.Module):
    """Simple model for testing."""
    
    def __init__(self, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(784, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc(x)


@pytest.fixture
def model():
    """Create a simple model for testing."""
    return SimpleModel(num_classes=10)


@pytest.fixture
def device():
    """Get device for testing."""
    return get_device("cpu")


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    set_seed(42)
    images = torch.randn(4, 1, 28, 28)
    labels = torch.randint(0, 10, (4,))
    return images, labels


def test_fgsm_attack(model, device, sample_data):
    """Test FGSM attack implementation."""
    images, labels = sample_data
    
    attack = FGSMAttack(model, device, epsilon=0.1)
    adversarial_images = attack.attack(images, labels)
    
    # Check output shape
    assert adversarial_images.shape == images.shape
    
    # Check perturbation magnitude
    perturbation = adversarial_images - images
    linf_norm = torch.norm(perturbation, p=float('inf'))
    assert linf_norm <= 0.1 + 1e-6  # Allow small numerical errors


def test_pgd_attack(model, device, sample_data):
    """Test PGD attack implementation."""
    images, labels = sample_data
    
    attack = PGDAttack(model, device, epsilon=0.1, alpha=0.01, steps=10)
    adversarial_images = attack.attack(images, labels)
    
    # Check output shape
    assert adversarial_images.shape == images.shape
    
    # Check perturbation magnitude
    perturbation = adversarial_images - images
    linf_norm = torch.norm(perturbation, p=float('inf'))
    assert linf_norm <= 0.1 + 1e-6


def test_cw_attack(model, device, sample_data):
    """Test C&W attack implementation."""
    images, labels = sample_data
    
    attack = CWL2Attack(model, device, c=1.0, steps=10)
    adversarial_images = attack.attack(images, labels)
    
    # Check output shape
    assert adversarial_images.shape == images.shape
    
    # Check that images are in valid range
    assert torch.all(adversarial_images >= 0)
    assert torch.all(adversarial_images <= 1)


def test_create_attack(model, device):
    """Test attack creation function."""
    # Test FGSM
    attack = create_attack("fgsm", model, device, epsilon=0.1)
    assert isinstance(attack, FGSMAttack)
    
    # Test PGD
    attack = create_attack("pgd", model, device, epsilon=0.1)
    assert isinstance(attack, PGDAttack)
    
    # Test C&W
    attack = create_attack("cw", model, device, c=1.0)
    assert isinstance(attack, CWL2Attack)
    
    # Test invalid attack
    with pytest.raises(ValueError):
        create_attack("invalid", model, device)


def test_attack_targeted(model, device, sample_data):
    """Test targeted attacks."""
    images, labels = sample_data
    
    # Create target labels (different from true labels)
    target_labels = (labels + 1) % 10
    
    attack = FGSMAttack(model, device, epsilon=0.1, targeted=True)
    adversarial_images = attack.attack(images, target_labels)
    
    # Check output shape
    assert adversarial_images.shape == images.shape


def test_attack_device_consistency(model, device, sample_data):
    """Test that attacks work consistently across devices."""
    images, labels = sample_data
    
    attack = FGSMAttack(model, device, epsilon=0.1)
    adversarial_images = attack.attack(images, labels)
    
    # Check that outputs are on the same device
    assert adversarial_images.device == device
    assert adversarial_images.device == images.device


def test_attack_reproducibility(model, device, sample_data):
    """Test that attacks are reproducible with same seed."""
    images, labels = sample_data
    
    # Set seed and run attack
    set_seed(42)
    attack1 = FGSMAttack(model, device, epsilon=0.1)
    adv1 = attack1.attack(images, labels)
    
    # Set same seed and run again
    set_seed(42)
    attack2 = FGSMAttack(model, device, epsilon=0.1)
    adv2 = attack2.attack(images, labels)
    
    # Results should be identical
    assert torch.allclose(adv1, adv2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])
