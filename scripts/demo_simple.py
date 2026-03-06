#!/usr/bin/env python3
"""Simple example script demonstrating adversarial example generation."""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from src.attacks.base import FGSMAttack
from src.models.architectures import SimpleCNN
from src.data.loaders import SyntheticDataset
from src.utils.device import get_device, set_seed


def main():
    """Run a simple adversarial example generation demo."""
    print("🛡️ Adversarial Examples Demo")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    print("\n📦 Creating model...")
    model = SimpleCNN(num_classes=10)
    model.to(device)
    model.eval()
    print(f"Model created: {model.__class__.__name__}")
    
    # Create dataset
    print("\n📊 Loading dataset...")
    dataset = SyntheticDataset(num_samples=100, num_classes=10, seed=42)
    print(f"Dataset created: {len(dataset)} samples")
    
    # Get a sample
    image, label = dataset[0]
    image = image.unsqueeze(0).to(device)  # Add batch dimension
    label = torch.tensor([label]).to(device)
    
    print(f"Sample image shape: {image.shape}")
    print(f"Sample label: {label.item()}")
    
    # Get original prediction
    with torch.no_grad():
        original_output = model(image)
        original_prediction = torch.argmax(original_output, dim=1).item()
        original_confidence = torch.softmax(original_output, dim=1).max().item()
    
    print(f"\n🎯 Original prediction: Class {original_prediction}")
    print(f"Original confidence: {original_confidence:.4f}")
    
    # Create FGSM attack
    print("\n⚔️ Creating FGSM attack...")
    attack = FGSMAttack(model, device, epsilon=0.1)
    
    # Generate adversarial example
    print("Generating adversarial example...")
    adversarial_image = attack.attack(image, label)
    
    # Get adversarial prediction
    with torch.no_grad():
        adversarial_output = model(adversarial_image)
        adversarial_prediction = torch.argmax(adversarial_output, dim=1).item()
        adversarial_confidence = torch.softmax(adversarial_output, dim=1).max().item()
    
    print(f"\n🎯 Adversarial prediction: Class {adversarial_prediction}")
    print(f"Adversarial confidence: {adversarial_confidence:.4f}")
    
    # Compute perturbation metrics
    perturbation = adversarial_image - image
    l2_norm = torch.norm(perturbation).item()
    linf_norm = torch.norm(perturbation, p=float('inf')).item()
    
    print(f"\n📏 Perturbation metrics:")
    print(f"L2 norm: {l2_norm:.4f}")
    print(f"L∞ norm: {linf_norm:.4f}")
    
    # Check if attack was successful
    attack_success = original_prediction != adversarial_prediction
    print(f"\n✅ Attack successful: {attack_success}")
    
    # Create visualization
    print("\n🎨 Creating visualization...")
    
    # Convert tensors to numpy for plotting
    original_np = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    adversarial_np = adversarial_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    perturbation_np = perturbation.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Original image
    axes[0].imshow(original_np, cmap='gray')
    axes[0].set_title(f"Original\nPred: {original_prediction} ({original_confidence:.3f})")
    axes[0].axis('off')
    
    # Adversarial image
    axes[1].imshow(adversarial_np, cmap='gray')
    axes[1].set_title(f"Adversarial\nPred: {adversarial_prediction} ({adversarial_confidence:.3f})")
    axes[1].axis('off')
    
    # Perturbation (magnified)
    perturbation_magnified = np.clip(perturbation_np * 5 + 0.5, 0, 1)
    axes[2].imshow(perturbation_magnified, cmap='gray')
    axes[2].set_title(f"Perturbation (×5)\nL∞: {linf_norm:.3f}")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # Save plot
    output_path = Path("assets") / "adversarial_example_demo.png"
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")
    
    # Show plot
    plt.show()
    
    print("\n🎉 Demo completed successfully!")
    print("\nTo run the interactive demo, use:")
    print("streamlit run demo/app.py")


if __name__ == "__main__":
    main()
