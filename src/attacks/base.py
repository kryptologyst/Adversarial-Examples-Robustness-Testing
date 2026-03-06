"""Adversarial attack implementations using PyTorch."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchattacks import FGSM, PGD, CW, AutoAttack


class BaseAttack(ABC):
    """Base class for adversarial attacks."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        targeted: bool = False,
        verbose: bool = False,
    ):
        """
        Initialize base attack.
        
        Args:
            model: Target model to attack.
            device: Device to run attack on.
            targeted: Whether to perform targeted attack.
            verbose: Whether to print progress.
        """
        self.model = model
        self.device = device
        self.targeted = targeted
        self.verbose = verbose
        
        # Set model to eval mode
        self.model.eval()
    
    @abstractmethod
    def attack(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate adversarial examples.
        
        Args:
            images: Input images.
            labels: True labels (or target labels for targeted attacks).
            **kwargs: Additional attack parameters.
            
        Returns:
            Adversarial examples.
        """
        pass
    
    def _check_inputs(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Check and prepare input tensors."""
        if images.dim() != 4:
            raise ValueError("Images must be 4D tensor (batch, channels, height, width)")
        
        if labels.dim() != 1:
            raise ValueError("Labels must be 1D tensor")
        
        if images.size(0) != labels.size(0):
            raise ValueError("Batch size mismatch between images and labels")
        
        # Move to device
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        return images, labels
    
    def _clip_to_valid_range(
        self,
        images: torch.Tensor,
        min_val: float = 0.0,
        max_val: float = 1.0,
    ) -> torch.Tensor:
        """Clip images to valid range."""
        return torch.clamp(images, min_val, max_val)


class FGSMAttack(BaseAttack):
    """Fast Gradient Sign Method (FGSM) attack."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        epsilon: float = 0.1,
        targeted: bool = False,
        verbose: bool = False,
    ):
        """
        Initialize FGSM attack.
        
        Args:
            model: Target model.
            device: Device to run on.
            epsilon: Attack strength (perturbation budget).
            targeted: Whether to perform targeted attack.
            verbose: Whether to print progress.
        """
        super().__init__(model, device, targeted, verbose)
        self.epsilon = epsilon
    
    def attack(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        epsilon: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Generate FGSM adversarial examples.
        
        Args:
            images: Input images.
            labels: True labels.
            epsilon: Override default epsilon value.
            
        Returns:
            Adversarial examples.
        """
        images, labels = self._check_inputs(images, labels)
        eps = epsilon if epsilon is not None else self.epsilon
        
        # Enable gradient computation
        images.requires_grad_(True)
        
        # Forward pass
        outputs = self.model(images)
        loss = F.cross_entropy(outputs, labels)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            loss, images, create_graph=False, retain_graph=False
        )[0]
        
        # Generate perturbation
        perturbation = eps * gradients.sign()
        
        # Create adversarial examples
        if self.targeted:
            adversarial_images = images - perturbation
        else:
            adversarial_images = images + perturbation
        
        # Clip to valid range
        adversarial_images = self._clip_to_valid_range(adversarial_images)
        
        return adversarial_images.detach()


class PGDAttack(BaseAttack):
    """Projected Gradient Descent (PGD) attack."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        epsilon: float = 0.1,
        alpha: float = 0.01,
        steps: int = 40,
        random_start: bool = True,
        targeted: bool = False,
        verbose: bool = False,
    ):
        """
        Initialize PGD attack.
        
        Args:
            model: Target model.
            device: Device to run on.
            epsilon: Attack strength (perturbation budget).
            alpha: Step size for each iteration.
            steps: Number of attack iterations.
            random_start: Whether to start with random perturbation.
            targeted: Whether to perform targeted attack.
            verbose: Whether to print progress.
        """
        super().__init__(model, device, targeted, verbose)
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
    
    def attack(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        epsilon: Optional[float] = None,
        alpha: Optional[float] = None,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate PGD adversarial examples.
        
        Args:
            images: Input images.
            labels: True labels.
            epsilon: Override default epsilon value.
            alpha: Override default alpha value.
            steps: Override default steps value.
            
        Returns:
            Adversarial examples.
        """
        images, labels = self._check_inputs(images, labels)
        eps = epsilon if epsilon is not None else self.epsilon
        step_size = alpha if alpha is not None else self.alpha
        num_steps = steps if steps is not None else self.steps
        
        # Initialize perturbation
        if self.random_start:
            perturbation = torch.empty_like(images).uniform_(-eps, eps)
        else:
            perturbation = torch.zeros_like(images)
        
        adversarial_images = images + perturbation
        adversarial_images = self._clip_to_valid_range(adversarial_images)
        
        # Iterative attack
        for step in range(num_steps):
            adversarial_images.requires_grad_(True)
            
            # Forward pass
            outputs = self.model(adversarial_images)
            loss = F.cross_entropy(outputs, labels)
            
            # Compute gradients
            gradients = torch.autograd.grad(
                loss, adversarial_images, create_graph=False, retain_graph=False
            )[0]
            
            # Update perturbation
            if self.targeted:
                perturbation = perturbation - step_size * gradients.sign()
            else:
                perturbation = perturbation + step_size * gradients.sign()
            
            # Project to epsilon ball
            perturbation = torch.clamp(perturbation, -eps, eps)
            
            # Update adversarial images
            adversarial_images = images + perturbation
            adversarial_images = self._clip_to_valid_range(adversarial_images)
            
            if self.verbose and step % 10 == 0:
                print(f"PGD step {step}/{num_steps}")
        
        return adversarial_images.detach()


class CWL2Attack(BaseAttack):
    """Carlini & Wagner L2 attack."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        c: float = 1.0,
        kappa: float = 0.0,
        steps: int = 1000,
        lr: float = 0.01,
        targeted: bool = False,
        verbose: bool = False,
    ):
        """
        Initialize CW L2 attack.
        
        Args:
            model: Target model.
            device: Device to run on.
            c: Confidence parameter.
            kappa: Confidence threshold.
            steps: Number of optimization steps.
            lr: Learning rate for optimization.
            targeted: Whether to perform targeted attack.
            verbose: Whether to print progress.
        """
        super().__init__(model, device, targeted, verbose)
        self.c = c
        self.kappa = kappa
        self.steps = steps
        self.lr = lr
    
    def attack(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        c: Optional[float] = None,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate CW L2 adversarial examples.
        
        Args:
            images: Input images.
            labels: True labels.
            c: Override default confidence parameter.
            steps: Override default steps value.
            
        Returns:
            Adversarial examples.
        """
        images, labels = self._check_inputs(images, labels)
        confidence = c if c is not None else self.c
        num_steps = steps if steps is not None else self.steps
        
        batch_size = images.size(0)
        
        # Initialize variables
        w = torch.zeros_like(images, requires_grad=True)
        optimizer = torch.optim.Adam([w], lr=self.lr)
        
        # Convert to tanh space
        def tanh_space(x):
            return torch.tanh(x) * 0.5 + 0.5
        
        # Convert from tanh space
        def inverse_tanh_space(x):
            return torch.atanh(2 * x - 1)
        
        # Initialize w in tanh space
        w.data = inverse_tanh_space(images)
        
        for step in range(num_steps):
            optimizer.zero_grad()
            
            # Convert to image space
            adversarial_images = tanh_space(w)
            
            # Forward pass
            outputs = self.model(adversarial_images)
            
            # Compute loss
            if self.targeted:
                # Targeted attack: maximize target class probability
                target_scores = outputs.gather(1, labels.unsqueeze(1))
                max_scores = outputs.max(1)[0]
                loss1 = torch.clamp(max_scores - target_scores.squeeze() + self.kappa, min=0)
            else:
                # Untargeted attack: minimize true class probability
                true_scores = outputs.gather(1, labels.unsqueeze(1))
                max_scores = outputs.max(1)[0]
                loss1 = torch.clamp(true_scores.squeeze() - max_scores + self.kappa, min=0)
            
            # L2 distance loss
            loss2 = torch.sum((adversarial_images - images) ** 2, dim=(1, 2, 3))
            
            # Total loss
            loss = torch.sum(confidence * loss1 + loss2)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            if self.verbose and step % 100 == 0:
                print(f"CW step {step}/{num_steps}, loss: {loss.item():.4f}")
        
        # Final adversarial images
        adversarial_images = tanh_space(w)
        adversarial_images = self._clip_to_valid_range(adversarial_images)
        
        return adversarial_images.detach()


class TorchAttacksWrapper(BaseAttack):
    """Wrapper for torchattacks library attacks."""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        attack_name: str = "fgsm",
        **attack_kwargs,
    ):
        """
        Initialize torchattacks wrapper.
        
        Args:
            model: Target model.
            device: Device to run on.
            attack_name: Name of attack ('fgsm', 'pgd', 'cw', 'autoattack').
            **attack_kwargs: Additional attack parameters.
        """
        super().__init__(model, device, attack_kwargs.get('targeted', False), False)
        
        self.attack_name = attack_name.lower()
        
        # Initialize attack
        if self.attack_name == "fgsm":
            self.attack_obj = FGSM(model, **attack_kwargs)
        elif self.attack_name == "pgd":
            self.attack_obj = PGD(model, **attack_kwargs)
        elif self.attack_name == "cw":
            self.attack_obj = CW(model, **attack_kwargs)
        elif self.attack_name == "autoattack":
            self.attack_obj = AutoAttack(model, **attack_kwargs)
        else:
            raise ValueError(f"Unknown attack: {attack_name}")
    
    def attack(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate adversarial examples using torchattacks.
        
        Args:
            images: Input images.
            labels: True labels.
            **kwargs: Additional attack parameters.
            
        Returns:
            Adversarial examples.
        """
        images, labels = self._check_inputs(images, labels)
        
        # Generate adversarial examples
        adversarial_images = self.attack_obj(images, labels)
        
        return adversarial_images


def create_attack(
    attack_name: str,
    model: nn.Module,
    device: torch.device,
    **kwargs,
) -> BaseAttack:
    """
    Create attack instance by name.
    
    Args:
        attack_name: Name of attack method.
        model: Target model.
        device: Device to run on.
        **kwargs: Additional attack parameters.
        
    Returns:
        Attack instance.
    """
    attack_name = attack_name.lower()
    
    if attack_name == "fgsm":
        return FGSMAttack(model, device, **kwargs)
    elif attack_name == "pgd":
        return PGDAttack(model, device, **kwargs)
    elif attack_name == "cw":
        return CWL2Attack(model, device, **kwargs)
    elif attack_name in ["autoattack", "aa"]:
        return TorchAttacksWrapper(model, device, "autoattack", **kwargs)
    else:
        raise ValueError(f"Unknown attack: {attack_name}")


def get_available_attacks() -> List[str]:
    """Get list of available attack methods."""
    return ["fgsm", "pgd", "cw", "autoattack"]
