"""Device utilities for adversarial example generation."""

import os
import warnings
from typing import Optional, Union

import torch


def get_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """
    Get the best available device for computation.
    
    Priority: CUDA -> MPS (Apple Silicon) -> CPU
    
    Args:
        device: Optional device specification. If None, auto-detect best device.
        
    Returns:
        torch.device: The selected device.
        
    Raises:
        RuntimeError: If specified device is not available.
    """
    if device is not None:
        if isinstance(device, str):
            device = torch.device(device)
        
        if not torch.cuda.is_available() and device.type == 'cuda':
            raise RuntimeError("CUDA is not available but CUDA device was requested")
        
        if not torch.backends.mps.is_available() and device.type == 'mps':
            raise RuntimeError("MPS is not available but MPS device was requested")
        
        return device
    
    # Auto-detect best device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS device (Apple Silicon)")
    else:
        device = torch.device('cpu')
        print("Using CPU device")
    
    return device


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Make deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Suppress warnings
    warnings.filterwarnings("ignore", category=UserWarning)


def get_device_memory_info(device: torch.device) -> dict:
    """
    Get memory information for the specified device.
    
    Args:
        device: The device to get memory info for.
        
    Returns:
        dict: Memory information including total and allocated memory.
    """
    if device.type == 'cuda':
        return {
            'total': torch.cuda.get_device_properties(device).total_memory,
            'allocated': torch.cuda.memory_allocated(device),
            'cached': torch.cuda.memory_reserved(device),
        }
    elif device.type == 'mps':
        # MPS doesn't provide detailed memory info
        return {
            'total': None,
            'allocated': None,
            'cached': None,
        }
    else:
        # CPU - no GPU memory info
        return {
            'total': None,
            'allocated': None,
            'cached': None,
        }


def clear_cache(device: torch.device) -> None:
    """
    Clear device cache to free up memory.
    
    Args:
        device: The device to clear cache for.
    """
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
