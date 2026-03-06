"""Data loading and preprocessing utilities."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class SyntheticDataset(Dataset):
    """Synthetic dataset for testing adversarial attacks."""
    
    def __init__(
        self,
        num_samples: int = 1000,
        num_classes: int = 10,
        image_size: Tuple[int, int] = (32, 32),
        noise_level: float = 0.1,
        seed: int = 42,
    ):
        """
        Initialize synthetic dataset.
        
        Args:
            num_samples: Number of samples to generate.
            num_classes: Number of classes.
            image_size: Image dimensions (height, width).
            noise_level: Amount of noise to add.
            seed: Random seed for reproducibility.
        """
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.noise_level = noise_level
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Generate synthetic data
        self.data = self._generate_data()
        self.labels = self._generate_labels()
    
    def _generate_data(self) -> torch.Tensor:
        """Generate synthetic image data."""
        # Create patterns for each class
        data = []
        for i in range(self.num_samples):
            # Create a simple pattern based on class
            class_id = i % self.num_classes
            img = self._create_pattern(class_id)
            
            # Add noise
            noise = np.random.normal(0, self.noise_level, img.shape)
            img = np.clip(img + noise, 0, 1)
            
            data.append(img)
        
        return torch.FloatTensor(np.array(data))
    
    def _create_pattern(self, class_id: int) -> np.ndarray:
        """Create a simple pattern for the given class."""
        h, w = self.image_size
        
        if class_id == 0:  # Horizontal lines
            pattern = np.zeros((h, w))
            for i in range(0, h, 4):
                pattern[i:i+2, :] = 1
        elif class_id == 1:  # Vertical lines
            pattern = np.zeros((h, w))
            for i in range(0, w, 4):
                pattern[:, i:i+2] = 1
        elif class_id == 2:  # Diagonal lines
            pattern = np.zeros((h, w))
            for i in range(h):
                for j in range(w):
                    if (i + j) % 8 < 2:
                        pattern[i, j] = 1
        elif class_id == 3:  # Checkerboard
            pattern = np.zeros((h, w))
            for i in range(h):
                for j in range(w):
                    if (i // 4 + j // 4) % 2 == 0:
                        pattern[i, j] = 1
        elif class_id == 4:  # Circles
            pattern = np.zeros((h, w))
            center_h, center_w = h // 2, w // 2
            for i in range(h):
                for j in range(w):
                    dist = np.sqrt((i - center_h)**2 + (j - center_w)**2)
                    if dist < min(h, w) // 4:
                        pattern[i, j] = 1
        else:  # Random patterns for remaining classes
            pattern = np.random.random((h, w))
            pattern = (pattern > 0.5).astype(float)
        
        return pattern
    
    def _generate_labels(self) -> torch.Tensor:
        """Generate labels for the synthetic data."""
        labels = []
        for i in range(self.num_samples):
            labels.append(i % self.num_classes)
        return torch.LongTensor(labels)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.data[idx], self.labels[idx].item()


def load_cifar10(
    root: str = "./data",
    train: bool = True,
    download: bool = True,
    transform: Optional[transforms.Compose] = None,
) -> torchvision.datasets.CIFAR10:
    """
    Load CIFAR-10 dataset.
    
    Args:
        root: Root directory for dataset.
        train: Whether to load training or test set.
        download: Whether to download dataset if not present.
        transform: Optional transforms to apply.
        
    Returns:
        CIFAR-10 dataset.
    """
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    
    dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=transform,
    )
    
    return dataset


def load_imagenet_sample(
    root: str = "./data/imagenet_sample",
    num_samples: int = 100,
    transform: Optional[transforms.Compose] = None,
) -> List[Tuple[torch.Tensor, str]]:
    """
    Load a sample of ImageNet images for testing.
    
    Args:
        root: Root directory containing ImageNet images.
        num_samples: Number of samples to load.
        transform: Optional transforms to apply.
        
    Returns:
        List of (image_tensor, filename) tuples.
    """
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    root_path = Path(root)
    if not root_path.exists():
        print(f"ImageNet sample directory not found at {root}")
        print("Creating synthetic ImageNet-like data...")
        return _create_synthetic_imagenet(num_samples, transform)
    
    image_files = list(root_path.glob("*.jpg")) + list(root_path.glob("*.png"))
    if len(image_files) == 0:
        print(f"No images found in {root}")
        print("Creating synthetic ImageNet-like data...")
        return _create_synthetic_imagenet(num_samples, transform)
    
    # Sample random images
    import random
    random.shuffle(image_files)
    selected_files = image_files[:num_samples]
    
    samples = []
    for img_path in selected_files:
        try:
            from PIL import Image
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            samples.append((img_tensor, img_path.name))
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            continue
    
    return samples


def _create_synthetic_imagenet(
    num_samples: int,
    transform: transforms.Compose,
) -> List[Tuple[torch.Tensor, str]]:
    """Create synthetic ImageNet-like data for testing."""
    samples = []
    
    for i in range(num_samples):
        # Create random RGB image
        img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        
        # Convert to PIL Image
        from PIL import Image
        img = Image.fromarray(img_array)
        
        # Apply transforms
        img_tensor = transform(img)
        
        samples.append((img_tensor, f"synthetic_{i:04d}.jpg"))
    
    return samples


def create_data_loaders(
    dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    device: torch.device = torch.device('cpu'),
) -> DataLoader:
    """
    Create data loader for the dataset.
    
    Args:
        dataset: PyTorch dataset.
        batch_size: Batch size.
        num_workers: Number of worker processes.
        shuffle: Whether to shuffle data.
        device: Device to use.
        
    Returns:
        DataLoader instance.
    """
    # Adjust num_workers for MPS
    if device.type == 'mps':
        num_workers = 0
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == 'cuda',
    )


def get_cifar10_classes() -> List[str]:
    """Get CIFAR-10 class names."""
    return [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]


def get_imagenet_classes() -> Dict[int, str]:
    """Get ImageNet class names (top 1000 classes)."""
    # This is a simplified version - in practice, you'd load from a file
    return {i: f"class_{i}" for i in range(1000)}
