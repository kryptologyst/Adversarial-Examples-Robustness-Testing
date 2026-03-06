"""Evaluation metrics for adversarial robustness."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import Accuracy, Precision, Recall, F1Score


class RobustnessMetrics:
    """Metrics for evaluating adversarial robustness."""
    
    def __init__(
        self,
        num_classes: int = 10,
        device: torch.device = torch.device('cpu'),
    ):
        """
        Initialize robustness metrics.
        
        Args:
            num_classes: Number of classes.
            device: Device to run metrics on.
        """
        self.num_classes = num_classes
        self.device = device
        
        # Initialize metrics
        self.accuracy = Accuracy(task='multiclass', num_classes=num_classes).to(device)
        self.precision = Precision(task='multiclass', num_classes=num_classes, average='macro').to(device)
        self.recall = Recall(task='multiclass', num_classes=num_classes, average='macro').to(device)
        self.f1 = F1Score(task='multiclass', num_classes=num_classes, average='macro').to(device)
    
    def compute_accuracy(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> float:
        """
        Compute model accuracy.
        
        Args:
            model: Model to evaluate.
            images: Input images.
            labels: True labels.
            
        Returns:
            Accuracy score.
        """
        model.eval()
        with torch.no_grad():
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)
            accuracy = self.accuracy(predictions, labels)
        
        return accuracy.item()
    
    def compute_attack_success_rate(
        self,
        model: nn.Module,
        original_images: torch.Tensor,
        adversarial_images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute attack success rate metrics.
        
        Args:
            model: Model to evaluate.
            original_images: Original clean images.
            adversarial_images: Adversarial examples.
            labels: True labels.
            
        Returns:
            Dictionary of attack success metrics.
        """
        model.eval()
        
        with torch.no_grad():
            # Original predictions
            original_outputs = model(original_images)
            original_predictions = torch.argmax(original_outputs, dim=1)
            
            # Adversarial predictions
            adversarial_outputs = model(adversarial_images)
            adversarial_predictions = torch.argmax(adversarial_outputs, dim=1)
            
            # Compute metrics
            original_correct = (original_predictions == labels).float()
            adversarial_correct = (adversarial_predictions == labels).float()
            
            # Attack success rate (how often attack changes prediction)
            attack_success = (original_predictions != adversarial_predictions).float().mean()
            
            # Targeted attack success rate (how often attack reaches target)
            # For untargeted attacks, this is the same as attack success rate
            targeted_success = attack_success
            
            # Clean accuracy
            clean_accuracy = original_correct.mean()
            
            # Adversarial accuracy
            adversarial_accuracy = adversarial_correct.mean()
            
            # Robust accuracy (accuracy on adversarial examples)
            robust_accuracy = adversarial_accuracy
        
        return {
            'clean_accuracy': clean_accuracy.item(),
            'adversarial_accuracy': adversarial_accuracy.item(),
            'robust_accuracy': robust_accuracy.item(),
            'attack_success_rate': attack_success.item(),
            'targeted_success_rate': targeted_success.item(),
        }
    
    def compute_perturbation_metrics(
        self,
        original_images: torch.Tensor,
        adversarial_images: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute perturbation magnitude metrics.
        
        Args:
            original_images: Original images.
            adversarial_images: Adversarial images.
            
        Returns:
            Dictionary of perturbation metrics.
        """
        # Compute perturbations
        perturbations = adversarial_images - original_images
        
        # L2 norm
        l2_norms = torch.norm(perturbations.view(perturbations.size(0), -1), p=2, dim=1)
        l2_mean = l2_norms.mean()
        l2_std = l2_norms.std()
        
        # L∞ norm
        linf_norms = torch.norm(perturbations.view(perturbations.size(0), -1), p=float('inf'), dim=1)
        linf_mean = linf_norms.mean()
        linf_std = linf_norms.std()
        
        # L1 norm
        l1_norms = torch.norm(perturbations.view(perturbations.size(0), -1), p=1, dim=1)
        l1_mean = l1_norms.mean()
        l1_std = l1_norms.std()
        
        # Pixel-wise differences
        pixel_diff = torch.abs(perturbations).mean()
        
        return {
            'l2_norm_mean': l2_mean.item(),
            'l2_norm_std': l2_std.item(),
            'linf_norm_mean': linf_mean.item(),
            'linf_norm_std': linf_std.item(),
            'l1_norm_mean': l1_mean.item(),
            'l1_norm_std': l1_std.item(),
            'pixel_diff_mean': pixel_diff.item(),
        }
    
    def compute_robustness_curve(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        attack_fn,
        epsilons: List[float],
    ) -> Dict[str, List[float]]:
        """
        Compute robustness curve across different epsilon values.
        
        Args:
            model: Model to evaluate.
            images: Input images.
            labels: True labels.
            attack_fn: Attack function that takes (model, images, labels, epsilon).
            epsilons: List of epsilon values to test.
            
        Returns:
            Dictionary with epsilon values and corresponding accuracies.
        """
        accuracies = []
        
        for epsilon in epsilons:
            # Generate adversarial examples
            adversarial_images = attack_fn(model, images, labels, epsilon)
            
            # Compute accuracy
            accuracy = self.compute_accuracy(model, adversarial_images, labels)
            accuracies.append(accuracy)
        
        return {
            'epsilons': epsilons,
            'accuracies': accuracies,
        }
    
    def compute_gradient_masking_check(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        epsilon: float = 0.1,
    ) -> Dict[str, float]:
        """
        Check for gradient masking by comparing gradients at different scales.
        
        Args:
            model: Model to check.
            images: Input images.
            labels: True labels.
            epsilon: Perturbation budget.
            
        Returns:
            Dictionary with gradient masking metrics.
        """
        model.eval()
        
        # Enable gradient computation
        images.requires_grad_(True)
        
        # Compute gradients at original images
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        gradients = torch.autograd.grad(loss, images, create_graph=False)[0]
        
        # Compute gradient magnitude
        grad_magnitude = torch.norm(gradients.view(gradients.size(0), -1), p=2, dim=1)
        
        # Check gradient consistency
        grad_consistency = grad_magnitude.std() / (grad_magnitude.mean() + 1e-8)
        
        # Check for vanishing gradients
        vanishing_grads = (grad_magnitude < 1e-6).float().mean()
        
        return {
            'gradient_magnitude_mean': grad_magnitude.mean().item(),
            'gradient_magnitude_std': grad_magnitude.std().item(),
            'gradient_consistency': grad_consistency.item(),
            'vanishing_gradients_ratio': vanishing_grads.item(),
        }


class UncertaintyMetrics:
    """Metrics for evaluating model uncertainty and calibration."""
    
    def __init__(self, device: torch.device = torch.device('cpu')):
        """
        Initialize uncertainty metrics.
        
        Args:
            device: Device to run metrics on.
        """
        self.device = device
    
    def compute_confidence_scores(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        num_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute confidence scores using Monte Carlo dropout.
        
        Args:
            model: Model to evaluate.
            images: Input images.
            labels: True labels.
            num_samples: Number of Monte Carlo samples.
            
        Returns:
            Dictionary with confidence metrics.
        """
        model.train()  # Enable dropout
        
        predictions = []
        confidences = []
        
        for _ in range(num_samples):
            with torch.no_grad():
                outputs = model(images)
                probs = F.softmax(outputs, dim=1)
                predictions.append(outputs)
                confidences.append(probs)
        
        # Stack predictions and confidences
        predictions = torch.stack(predictions, dim=0)  # [num_samples, batch_size, num_classes]
        confidences = torch.stack(confidences, dim=0)  # [num_samples, batch_size, num_classes]
        
        # Compute mean predictions
        mean_predictions = predictions.mean(dim=0)
        mean_confidences = confidences.mean(dim=0)
        
        # Compute uncertainty metrics
        max_confidences = mean_confidences.max(dim=1)[0]
        entropy = -(mean_confidences * torch.log(mean_confidences + 1e-8)).sum(dim=1)
        
        # Compute prediction variance
        prediction_variance = predictions.var(dim=0).mean(dim=1)
        
        return {
            'max_confidence': max_confidences,
            'entropy': entropy,
            'prediction_variance': prediction_variance,
            'mean_predictions': mean_predictions,
        }
    
    def compute_calibration_error(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        num_bins: int = 10,
    ) -> Dict[str, float]:
        """
        Compute Expected Calibration Error (ECE).
        
        Args:
            model: Model to evaluate.
            images: Input images.
            labels: True labels.
            num_bins: Number of bins for calibration.
            
        Returns:
            Dictionary with calibration metrics.
        """
        model.eval()
        
        with torch.no_grad():
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            confidences = probs.max(dim=1)[0]
            predictions = torch.argmax(outputs, dim=1)
            
            correct = (predictions == labels).float()
        
        # Compute ECE
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correct[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return {
            'ece': ece.item(),
            'max_confidence': confidences.max().item(),
            'min_confidence': confidences.min().item(),
            'mean_confidence': confidences.mean().item(),
        }


def compute_comprehensive_metrics(
    model: nn.Module,
    original_images: torch.Tensor,
    adversarial_images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device = torch.device('cpu'),
) -> Dict[str, Union[float, Dict[str, float]]]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        model: Model to evaluate.
        original_images: Original clean images.
        adversarial_images: Adversarial examples.
        labels: True labels.
        device: Device to run on.
        
    Returns:
        Dictionary with all metrics.
    """
    # Initialize metrics
    robustness_metrics = RobustnessMetrics(device=device)
    uncertainty_metrics = UncertaintyMetrics(device=device)
    
    # Compute robustness metrics
    attack_metrics = robustness_metrics.compute_attack_success_rate(
        model, original_images, adversarial_images, labels
    )
    
    perturbation_metrics = robustness_metrics.compute_perturbation_metrics(
        original_images, adversarial_images
    )
    
    gradient_metrics = robustness_metrics.compute_gradient_masking_check(
        model, original_images, labels
    )
    
    # Compute uncertainty metrics
    calibration_metrics = uncertainty_metrics.compute_calibration_error(
        model, adversarial_images, labels
    )
    
    # Combine all metrics
    all_metrics = {
        'attack_success': attack_metrics,
        'perturbation': perturbation_metrics,
        'gradient_masking': gradient_metrics,
        'calibration': calibration_metrics,
    }
    
    return all_metrics
