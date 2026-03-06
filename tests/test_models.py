"""Tests for model architectures."""

import pytest
import torch
import torch.nn as nn
from src.models.architectures import (
    SimpleCNN, ResNet18, VGG16, RobustModel, EnsembleModel,
    create_model, get_available_models, load_pretrained_model
)
from src.utils.device import get_device


@pytest.fixture
def device():
    """Get device for testing."""
    return get_device("cpu")


@pytest.fixture
def sample_input():
    """Create sample input for testing."""
    return torch.randn(2, 3, 32, 32)


def test_simple_cnn(device, sample_input):
    """Test SimpleCNN model."""
    model = SimpleCNN(num_classes=10)
    model.to(device)
    model.eval()
    
    input_tensor = sample_input.to(device)
    output = model(input_tensor)
    
    # Check output shape
    assert output.shape == (2, 10)
    
    # Check that model is on correct device
    assert next(model.parameters()).device == device


def test_resnet18(device, sample_input):
    """Test ResNet18 model."""
    model = ResNet18(num_classes=10, pretrained=False)
    model.to(device)
    model.eval()
    
    input_tensor = sample_input.to(device)
    output = model(input_tensor)
    
    # Check output shape
    assert output.shape == (2, 10)


def test_vgg16(device, sample_input):
    """Test VGG16 model."""
    model = VGG16(num_classes=10, pretrained=False)
    model.to(device)
    model.eval()
    
    input_tensor = sample_input.to(device)
    output = model(input_tensor)
    
    # Check output shape
    assert output.shape == (2, 10)


def test_robust_model(device, sample_input):
    """Test RobustModel wrapper."""
    base_model = SimpleCNN(num_classes=10)
    model = RobustModel(base_model, num_classes=10, temperature=2.0)
    model.to(device)
    model.eval()
    
    input_tensor = sample_input.to(device)
    output = model(input_tensor)
    
    # Check output shape
    assert output.shape == (2, 10)
    
    # Check temperature scaling
    base_output = base_model(input_tensor)
    expected_output = base_output / 2.0
    assert torch.allclose(output, expected_output, atol=1e-6)


def test_ensemble_model(device, sample_input):
    """Test EnsembleModel."""
    model1 = SimpleCNN(num_classes=10)
    model2 = SimpleCNN(num_classes=10)
    
    ensemble = EnsembleModel([model1, model2], weights=[0.5, 0.5])
    ensemble.to(device)
    ensemble.eval()
    
    input_tensor = sample_input.to(device)
    output = ensemble(input_tensor)
    
    # Check output shape
    assert output.shape == (2, 10)


def test_create_model(device, sample_input):
    """Test model creation function."""
    # Test SimpleCNN
    model = create_model("simple_cnn", num_classes=10)
    assert isinstance(model, SimpleCNN)
    
    # Test ResNet18
    model = create_model("resnet18", num_classes=10)
    assert isinstance(model, ResNet18)
    
    # Test VGG16
    model = create_model("vgg16", num_classes=10)
    assert isinstance(model, VGG16)
    
    # Test invalid model
    with pytest.raises(ValueError):
        create_model("invalid", num_classes=10)


def test_get_available_models():
    """Test getting available models."""
    models = get_available_models()
    assert isinstance(models, list)
    assert "simple_cnn" in models
    assert "resnet18" in models
    assert "vgg16" in models


def test_model_forward_pass(device, sample_input):
    """Test that all models can perform forward pass."""
    models = [
        SimpleCNN(num_classes=10),
        ResNet18(num_classes=10, pretrained=False),
        VGG16(num_classes=10, pretrained=False),
    ]
    
    input_tensor = sample_input.to(device)
    
    for model in models:
        model.to(device)
        model.eval()
        
        with torch.no_grad():
            output = model(input_tensor)
            assert output.shape == (2, 10)
            assert not torch.isnan(output).any()
            assert not torch.isinf(output).any()


def test_model_gradients(device, sample_input):
    """Test that models can compute gradients."""
    model = SimpleCNN(num_classes=10)
    model.to(device)
    model.train()
    
    input_tensor = sample_input.to(device)
    input_tensor.requires_grad_(True)
    
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()
    
    # Check that gradients are computed
    assert input_tensor.grad is not None
    assert not torch.isnan(input_tensor.grad).any()


def test_model_device_consistency(device, sample_input):
    """Test that models work consistently on different devices."""
    model = SimpleCNN(num_classes=10)
    model.to(device)
    model.eval()
    
    input_tensor = sample_input.to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    # Check that output is on the same device
    assert output.device == device
    assert output.device == input_tensor.device


if __name__ == "__main__":
    pytest.main([__file__])
