"""Visualization utilities for adversarial examples and robustness analysis."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib.figure import Figure


class AdversarialVisualizer:
    """Visualizer for adversarial examples and robustness analysis."""
    
    def __init__(
        self,
        save_dir: str = "./assets",
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 100,
    ):
        """
        Initialize visualizer.
        
        Args:
            save_dir: Directory to save plots.
            figsize: Default figure size.
            dpi: DPI for saved figures.
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = figsize
        self.dpi = dpi
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_adversarial_examples(
        self,
        original_images: torch.Tensor,
        adversarial_images: torch.Tensor,
        original_labels: torch.Tensor,
        adversarial_labels: torch.Tensor,
        class_names: Optional[List[str]] = None,
        num_examples: int = 8,
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot original vs adversarial examples.
        
        Args:
            original_images: Original clean images.
            adversarial_images: Adversarial examples.
            original_labels: Original predictions.
            adversarial_labels: Adversarial predictions.
            class_names: Optional class names.
            num_examples: Number of examples to show.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        # Convert to numpy and denormalize
        orig_np = self._denormalize_images(original_images[:num_examples])
        adv_np = self._denormalize_images(adversarial_images[:num_examples])
        
        # Create figure
        fig, axes = plt.subplots(2, num_examples, figsize=(2 * num_examples, 4))
        if num_examples == 1:
            axes = axes.reshape(2, 1)
        
        for i in range(num_examples):
            # Original image
            axes[0, i].imshow(orig_np[i])
            axes[0, i].set_title(f"Original\nPred: {self._format_label(original_labels[i], class_names)}")
            axes[0, i].axis('off')
            
            # Adversarial image
            axes[1, i].imshow(adv_np[i])
            axes[1, i].set_title(f"Adversarial\nPred: {self._format_label(adversarial_labels[i], class_names)}")
            axes[1, i].axis('off')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_perturbations(
        self,
        original_images: torch.Tensor,
        adversarial_images: torch.Tensor,
        num_examples: int = 8,
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot perturbation patterns.
        
        Args:
            original_images: Original clean images.
            adversarial_images: Adversarial examples.
            num_examples: Number of examples to show.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        # Compute perturbations
        perturbations = adversarial_images - original_images
        
        # Convert to numpy
        orig_np = self._denormalize_images(original_images[:num_examples])
        adv_np = self._denormalize_images(adversarial_images[:num_examples])
        pert_np = self._denormalize_images(perturbations[:num_examples])
        
        # Create figure
        fig, axes = plt.subplots(3, num_examples, figsize=(2 * num_examples, 6))
        if num_examples == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(num_examples):
            # Original image
            axes[0, i].imshow(orig_np[i])
            axes[0, i].set_title("Original")
            axes[0, i].axis('off')
            
            # Adversarial image
            axes[1, i].imshow(adv_np[i])
            axes[1, i].set_title("Adversarial")
            axes[1, i].axis('off')
            
            # Perturbation (magnified)
            pert_magnified = np.clip(pert_np[i] * 5 + 0.5, 0, 1)  # Magnify and center
            axes[2, i].imshow(pert_magnified)
            axes[2, i].set_title("Perturbation (×5)")
            axes[2, i].axis('off')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_robustness_curve(
        self,
        epsilons: List[float],
        accuracies: List[float],
        attack_name: str = "Attack",
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot robustness curve.
        
        Args:
            epsilons: List of epsilon values.
            accuracies: List of corresponding accuracies.
            attack_name: Name of the attack.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(epsilons, accuracies, 'o-', linewidth=2, markersize=6, label=f'{attack_name} Accuracy')
        ax.set_xlabel('Epsilon (Perturbation Budget)')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'Robustness Curve - {attack_name}')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add horizontal line at 50% accuracy
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% Accuracy')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_attack_comparison(
        self,
        results: Dict[str, Dict[str, List[float]]],
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot comparison of different attacks.
        
        Args:
            results: Dictionary with attack names as keys and {'epsilons': [...], 'accuracies': [...]} as values.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for attack_name, data in results.items():
            epsilons = data['epsilons']
            accuracies = data['accuracies']
            ax.plot(epsilons, accuracies, 'o-', linewidth=2, markersize=6, label=attack_name)
        
        ax.set_xlabel('Epsilon (Perturbation Budget)')
        ax.set_ylabel('Accuracy')
        ax.set_title('Attack Comparison - Robustness Curves')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add horizontal line at 50% accuracy
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% Accuracy')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_perturbation_distribution(
        self,
        original_images: torch.Tensor,
        adversarial_images: torch.Tensor,
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot distribution of perturbation magnitudes.
        
        Args:
            original_images: Original clean images.
            adversarial_images: Adversarial examples.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        # Compute perturbations
        perturbations = adversarial_images - original_images
        
        # Compute L2 and L∞ norms
        l2_norms = torch.norm(perturbations.view(perturbations.size(0), -1), p=2, dim=1).cpu().numpy()
        linf_norms = torch.norm(perturbations.view(perturbations.size(0), -1), p=float('inf'), dim=1).cpu().numpy()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # L2 norm distribution
        ax1.hist(l2_norms, bins=30, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('L2 Norm')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Distribution of L2 Perturbation Norms')
        ax1.grid(True, alpha=0.3)
        
        # L∞ norm distribution
        ax2.hist(linf_norms, bins=30, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('L∞ Norm')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of L∞ Perturbation Norms')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_confidence_distribution(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot confidence distribution for correct and incorrect predictions.
        
        Args:
            model: Model to evaluate.
            images: Input images.
            labels: True labels.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        model.eval()
        
        with torch.no_grad():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences = probs.max(dim=1)[0]
            predictions = torch.argmax(outputs, dim=1)
            
            correct = (predictions == labels).cpu().numpy()
            confidences = confidences.cpu().numpy()
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot distributions
        ax.hist(confidences[correct], bins=30, alpha=0.7, label='Correct Predictions', edgecolor='black')
        ax.hist(confidences[~correct], bins=30, alpha=0.7, label='Incorrect Predictions', edgecolor='black')
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Frequency')
        ax.set_title('Confidence Distribution: Correct vs Incorrect Predictions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_gradient_analysis(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Plot gradient analysis for gradient masking detection.
        
        Args:
            model: Model to analyze.
            images: Input images.
            labels: True labels.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        model.eval()
        
        # Enable gradient computation
        images.requires_grad_(True)
        
        # Compute gradients
        outputs = model(images)
        loss = torch.nn.functional.cross_entropy(outputs, labels)
        gradients = torch.autograd.grad(loss, images, create_graph=False)[0]
        
        # Compute gradient magnitudes
        grad_magnitudes = torch.norm(gradients.view(gradients.size(0), -1), p=2, dim=1).cpu().numpy()
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.hist(grad_magnitudes, bins=30, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Gradient Magnitude (L2 Norm)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Gradient Magnitudes')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_grad = np.mean(grad_magnitudes)
        std_grad = np.std(grad_magnitudes)
        ax.axvline(mean_grad, color='r', linestyle='--', label=f'Mean: {mean_grad:.4f}')
        ax.axvline(mean_grad + std_grad, color='orange', linestyle='--', alpha=0.7, label=f'+1σ: {mean_grad + std_grad:.4f}')
        ax.axvline(mean_grad - std_grad, color='orange', linestyle='--', alpha=0.7, label=f'-1σ: {mean_grad - std_grad:.4f}')
        
        ax.legend()
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def _denormalize_images(self, images: torch.Tensor) -> np.ndarray:
        """Denormalize images for visualization."""
        # Assuming ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        
        # Denormalize
        denorm_images = images * std + mean
        
        # Convert to numpy and transpose
        denorm_images = denorm_images.cpu().numpy()
        denorm_images = np.transpose(denorm_images, (0, 2, 3, 1))
        
        # Clip to valid range
        denorm_images = np.clip(denorm_images, 0, 1)
        
        return denorm_images
    
    def _format_label(self, label: Union[int, torch.Tensor], class_names: Optional[List[str]] = None) -> str:
        """Format label for display."""
        if isinstance(label, torch.Tensor):
            label = label.item()
        
        if class_names and 0 <= label < len(class_names):
            return class_names[label]
        else:
            return str(label)
    
    def create_summary_plot(
        self,
        results: Dict[str, any],
        save_name: Optional[str] = None,
    ) -> Figure:
        """
        Create a summary plot with multiple subplots.
        
        Args:
            results: Dictionary containing various results.
            save_name: Optional filename to save plot.
            
        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Robustness curve
        if 'robustness_curve' in results:
            epsilons = results['robustness_curve']['epsilons']
            accuracies = results['robustness_curve']['accuracies']
            axes[0, 0].plot(epsilons, accuracies, 'o-', linewidth=2)
            axes[0, 0].set_xlabel('Epsilon')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].set_title('Robustness Curve')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Attack success rate
        if 'attack_metrics' in results:
            metrics = results['attack_metrics']
            attack_types = ['Clean', 'Adversarial']
            accuracies = [metrics['clean_accuracy'], metrics['adversarial_accuracy']]
            axes[0, 1].bar(attack_types, accuracies)
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].set_title('Accuracy Comparison')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Perturbation distribution
        if 'perturbation_metrics' in results:
            metrics = results['perturbation_metrics']
            norm_types = ['L2', 'L∞']
            norm_values = [metrics['l2_norm_mean'], metrics['linf_norm_mean']]
            axes[1, 0].bar(norm_types, norm_values)
            axes[1, 0].set_ylabel('Perturbation Norm')
            axes[1, 0].set_title('Average Perturbation Magnitude')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Gradient analysis
        if 'gradient_metrics' in results:
            metrics = results['gradient_metrics']
            grad_magnitude = metrics['gradient_magnitude_mean']
            grad_consistency = metrics['gradient_consistency']
            axes[1, 1].scatter([grad_magnitude], [grad_consistency], s=100)
            axes[1, 1].set_xlabel('Gradient Magnitude')
            axes[1, 1].set_ylabel('Gradient Consistency')
            axes[1, 1].set_title('Gradient Analysis')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        
        return fig
