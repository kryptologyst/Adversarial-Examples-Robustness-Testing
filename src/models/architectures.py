"""Model implementations for adversarial robustness testing."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SimpleCNN(nn.Module):
    """Simple CNN for CIFAR-10 classification."""
    
    def __init__(
        self,
        num_classes: int = 10,
        dropout_rate: float = 0.5,
    ):
        """
        Initialize SimpleCNN.
        
        Args:
            num_classes: Number of output classes.
            dropout_rate: Dropout rate for regularization.
        """
        super().__init__()
        
        self.features = nn.Sequential(
            # First block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate),
            
            # Second block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate),
            
            # Third block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.features(x)
        x = self.classifier(x)
        return x


class ResNet18(nn.Module):
    """ResNet-18 model wrapper."""
    
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        freeze_backbone: bool = False,
    ):
        """
        Initialize ResNet-18.
        
        Args:
            num_classes: Number of output classes.
            pretrained: Whether to use pretrained weights.
            freeze_backbone: Whether to freeze backbone layers.
        """
        super().__init__()
        
        self.backbone = models.resnet18(pretrained=pretrained)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace final layer
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.backbone(x)


class VGG16(nn.Module):
    """VGG-16 model wrapper."""
    
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        freeze_backbone: bool = False,
    ):
        """
        Initialize VGG-16.
        
        Args:
            num_classes: Number of output classes.
            pretrained: Whether to use pretrained weights.
            freeze_backbone: Whether to freeze backbone layers.
        """
        super().__init__()
        
        self.backbone = models.vgg16(pretrained=pretrained)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace final layer
        self.backbone.classifier[-1] = nn.Linear(
            self.backbone.classifier[-1].in_features, num_classes
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.backbone(x)


class RobustModel(nn.Module):
    """Model with adversarial training capabilities."""
    
    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int = 10,
        temperature: float = 1.0,
    ):
        """
        Initialize robust model.
        
        Args:
            base_model: Base model architecture.
            num_classes: Number of output classes.
            temperature: Temperature for logit scaling.
        """
        super().__init__()
        
        self.base_model = base_model
        self.temperature = temperature
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with temperature scaling."""
        logits = self.base_model(x)
        return logits / self.temperature
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the model."""
        if hasattr(self.base_model, 'features'):
            return self.base_model.features(x)
        elif hasattr(self.base_model, 'backbone'):
            # For pretrained models, extract features before final layer
            if hasattr(self.base_model.backbone, 'features'):
                return self.base_model.backbone.features(x)
            else:
                # For ResNet, extract features before fc layer
                x = self.base_model.backbone.conv1(x)
                x = self.base_model.backbone.bn1(x)
                x = self.base_model.backbone.relu(x)
                x = self.base_model.backbone.maxpool(x)
                
                x = self.base_model.backbone.layer1(x)
                x = self.base_model.backbone.layer2(x)
                x = self.base_model.backbone.layer3(x)
                x = self.base_model.backbone.layer4(x)
                
                return x
        else:
            raise NotImplementedError("Feature extraction not implemented for this model")


class EnsembleModel(nn.Module):
    """Ensemble of models for improved robustness."""
    
    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        aggregation: str = "average",
    ):
        """
        Initialize ensemble model.
        
        Args:
            models: List of models to ensemble.
            weights: Optional weights for each model.
            aggregation: Aggregation method ('average', 'max', 'min').
        """
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.aggregation = aggregation
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            self.weights = weights
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble."""
        outputs = []
        
        for model in self.models:
            outputs.append(model(x))
        
        if self.aggregation == "average":
            # Weighted average
            ensemble_output = torch.zeros_like(outputs[0])
            for output, weight in zip(outputs, self.weights):
                ensemble_output += weight * output
            return ensemble_output
        
        elif self.aggregation == "max":
            # Element-wise maximum
            ensemble_output = outputs[0]
            for output in outputs[1:]:
                ensemble_output = torch.max(ensemble_output, output)
            return ensemble_output
        
        elif self.aggregation == "min":
            # Element-wise minimum
            ensemble_output = outputs[0]
            for output in outputs[1:]:
                ensemble_output = torch.min(ensemble_output, output)
            return ensemble_output
        
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")


def create_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """
    Create model by name.
    
    Args:
        model_name: Name of model architecture.
        num_classes: Number of output classes.
        pretrained: Whether to use pretrained weights.
        **kwargs: Additional model parameters.
        
    Returns:
        Model instance.
    """
    model_name = model_name.lower()
    
    if model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, **kwargs)
    elif model_name == "resnet18":
        return ResNet18(num_classes=num_classes, pretrained=pretrained, **kwargs)
    elif model_name == "vgg16":
        return VGG16(num_classes=num_classes, pretrained=pretrained, **kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_available_models() -> List[str]:
    """Get list of available model architectures."""
    return ["simple_cnn", "resnet18", "vgg16"]


def load_pretrained_model(
    model_name: str,
    checkpoint_path: str,
    num_classes: int = 10,
    device: torch.device = torch.device('cpu'),
) -> nn.Module:
    """
    Load pretrained model from checkpoint.
    
    Args:
        model_name: Name of model architecture.
        checkpoint_path: Path to checkpoint file.
        num_classes: Number of output classes.
        device: Device to load model on.
        
    Returns:
        Loaded model.
    """
    model = create_model(model_name, num_classes=num_classes)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model
