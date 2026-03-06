"""Streamlit demo for adversarial example generation and robustness testing."""

import os
import sys
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.attacks.base import create_attack, get_available_attacks
from src.data.loaders import SyntheticDataset, load_cifar10
from src.models.architectures import create_model, get_available_models
from src.utils.device import get_device, set_seed
from src.viz.plots import AdversarialVisualizer


# Page configuration
st.set_page_config(
    page_title="Adversarial Examples Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🛡️ Adversarial Examples & Robustness Testing</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ Important Disclaimer</h4>
    <p><strong>This tool is for research and educational purposes only.</strong></p>
    <ul>
        <li>Adversarial examples may be unstable or misleading</li>
        <li>Results should not be used for regulated decisions without human review</li>
        <li>This tool is not a substitute for professional security assessment</li>
        <li>Use responsibly and in accordance with applicable laws and regulations</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.header("Configuration")

# Device selection
device_options = ["auto", "cpu", "cuda", "mps"]
selected_device = st.sidebar.selectbox("Device", device_options, index=0)
device = get_device(selected_device if selected_device != "auto" else None)

# Model selection
model_options = get_available_models()
selected_model = st.sidebar.selectbox("Model Architecture", model_options, index=0)

# Dataset selection
dataset_options = ["synthetic", "cifar10"]
selected_dataset = st.sidebar.selectbox("Dataset", dataset_options, index=0)

# Attack selection
attack_options = get_available_attacks()
selected_attack = st.sidebar.selectbox("Attack Method", attack_options, index=0)

# Attack parameters
st.sidebar.subheader("Attack Parameters")

if selected_attack == "fgsm":
    epsilon = st.sidebar.slider("Epsilon (FGSM)", 0.01, 0.5, 0.1, 0.01)
    attack_params = {"epsilon": epsilon, "targeted": False, "verbose": False}
elif selected_attack == "pgd":
    epsilon = st.sidebar.slider("Epsilon (PGD)", 0.01, 0.5, 0.1, 0.01)
    alpha = st.sidebar.slider("Alpha (Step Size)", 0.001, 0.05, 0.01, 0.001)
    steps = st.sidebar.slider("Steps", 10, 100, 40, 5)
    attack_params = {
        "epsilon": epsilon,
        "alpha": alpha,
        "steps": steps,
        "random_start": True,
        "targeted": False,
        "verbose": False
    }
elif selected_attack == "cw":
    c = st.sidebar.slider("Confidence (C)", 0.1, 10.0, 1.0, 0.1)
    steps = st.sidebar.slider("Steps", 100, 2000, 1000, 100)
    lr = st.sidebar.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001)
    attack_params = {
        "c": c,
        "kappa": 0.0,
        "steps": steps,
        "lr": lr,
        "targeted": False,
        "verbose": False
    }
else:  # autoattack
    epsilon = st.sidebar.slider("Epsilon (AutoAttack)", 0.01, 0.5, 0.1, 0.01)
    attack_params = {"eps": epsilon, "version": "standard", "verbose": False}

# Evaluation parameters
st.sidebar.subheader("Evaluation Parameters")
num_samples = st.sidebar.slider("Number of Samples", 10, 1000, 100, 10)
batch_size = st.sidebar.slider("Batch Size", 1, 32, 8, 1)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Single Example", "📊 Batch Evaluation", "📈 Robustness Curve", "ℹ️ About"])

with tab1:
    st.header("Single Example Analysis")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Image")
        
        # Image upload or generation
        image_source = st.radio("Image Source", ["Generate Synthetic", "Upload Image"])
        
        if image_source == "Generate Synthetic":
            if st.button("Generate New Image"):
                # Generate synthetic image
                dataset = SyntheticDataset(num_samples=1, num_classes=10, seed=42)
                image, label = dataset[0]
                
                # Convert to PIL Image
                image_np = image.permute(1, 2, 0).numpy()
                image_np = (image_np * 255).astype(np.uint8)
                pil_image = Image.fromarray(image_np)
                
                st.session_state['input_image'] = pil_image
                st.session_state['input_label'] = label
        
        if 'input_image' in st.session_state:
            st.image(st.session_state['input_image'], caption="Input Image", use_column_width=True)
            
            # Model setup
            model = create_model(selected_model, num_classes=10)
            model.to(device)
            model.eval()
            
            # Convert image to tensor
            image_tensor = torch.from_numpy(np.array(st.session_state['input_image'])).float()
            image_tensor = image_tensor.permute(2, 0, 1) / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(device)
            
            # Get prediction
            with torch.no_grad():
                output = model(image_tensor)
                prediction = torch.argmax(output, dim=1).item()
                confidence = torch.softmax(output, dim=1).max().item()
            
            st.write(f"**Prediction:** Class {prediction}")
            st.write(f"**Confidence:** {confidence:.4f}")
    
    with col2:
        st.subheader("Adversarial Example")
        
        if 'input_image' in st.session_state and st.button("Generate Adversarial Example"):
            with st.spinner("Generating adversarial example..."):
                # Setup attack
                attack = create_attack(selected_attack, model, device, **attack_params)
                
                # Generate adversarial example
                adversarial_image = attack.attack(image_tensor, torch.tensor([st.session_state['input_label']]).to(device))
                
                # Convert to PIL Image
                adv_image_np = adversarial_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
                adv_image_np = np.clip(adv_image_np, 0, 1)
                adv_image_np = (adv_image_np * 255).astype(np.uint8)
                adv_pil_image = Image.fromarray(adv_image_np)
                
                st.image(adv_pil_image, caption="Adversarial Example", use_column_width=True)
                
                # Get adversarial prediction
                with torch.no_grad():
                    adv_output = model(adversarial_image)
                    adv_prediction = torch.argmax(adv_output, dim=1).item()
                    adv_confidence = torch.softmax(adv_output, dim=1).max().item()
                
                st.write(f"**Prediction:** Class {adv_prediction}")
                st.write(f"**Confidence:** {adv_confidence:.4f}")
                
                # Compute perturbation
                perturbation = adversarial_image - image_tensor
                l2_norm = torch.norm(perturbation).item()
                linf_norm = torch.norm(perturbation, p=float('inf')).item()
                
                st.write(f"**L2 Perturbation:** {l2_norm:.4f}")
                st.write(f"**L∞ Perturbation:** {linf_norm:.4f}")
                
                # Show perturbation
                pert_np = perturbation.squeeze(0).permute(1, 2, 0).cpu().numpy()
                pert_np = np.clip(pert_np * 5 + 0.5, 0, 1)  # Magnify and center
                pert_pil_image = Image.fromarray((pert_np * 255).astype(np.uint8))
                
                st.image(pert_pil_image, caption="Perturbation (×5)", use_column_width=True)

with tab2:
    st.header("Batch Evaluation")
    
    if st.button("Run Batch Evaluation"):
        with st.spinner("Running batch evaluation..."):
            # Setup model
            model = create_model(selected_model, num_classes=10)
            model.to(device)
            model.eval()
            
            # Setup dataset
            if selected_dataset == "synthetic":
                dataset = SyntheticDataset(num_samples=num_samples, num_classes=10, seed=42)
            else:  # cifar10
                dataset = load_cifar10(root="./data", train=False, download=True)
            
            # Setup attack
            attack = create_attack(selected_attack, model, device, **attack_params)
            
            # Evaluate
            clean_correct = 0
            adv_correct = 0
            total_samples = 0
            
            for i in range(0, min(num_samples, len(dataset)), batch_size):
                batch_end = min(i + batch_size, num_samples)
                batch_images = []
                batch_labels = []
                
                for j in range(i, batch_end):
                    image, label = dataset[j]
                    batch_images.append(image)
                    batch_labels.append(label)
                
                batch_images = torch.stack(batch_images).to(device)
                batch_labels = torch.tensor(batch_labels).to(device)
                
                # Clean accuracy
                with torch.no_grad():
                    clean_outputs = model(batch_images)
                    clean_predictions = torch.argmax(clean_outputs, dim=1)
                    clean_correct += (clean_predictions == batch_labels).sum().item()
                
                # Generate adversarial examples
                adversarial_images = attack.attack(batch_images, batch_labels)
                
                # Adversarial accuracy
                with torch.no_grad():
                    adv_outputs = model(adversarial_images)
                    adv_predictions = torch.argmax(adv_outputs, dim=1)
                    adv_correct += (adv_predictions == batch_labels).sum().item()
                
                total_samples += len(batch_labels)
            
            # Compute metrics
            clean_accuracy = clean_correct / total_samples
            adversarial_accuracy = adv_correct / total_samples
            attack_success_rate = 1 - adversarial_accuracy
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Clean Accuracy", f"{clean_accuracy:.4f}")
            
            with col2:
                st.metric("Adversarial Accuracy", f"{adversarial_accuracy:.4f}")
            
            with col3:
                st.metric("Attack Success Rate", f"{attack_success_rate:.4f}")
            
            # Create visualization
            fig, ax = plt.subplots(figsize=(8, 6))
            categories = ['Clean', 'Adversarial']
            accuracies = [clean_accuracy, adversarial_accuracy]
            
            bars = ax.bar(categories, accuracies, color=['green', 'red'], alpha=0.7)
            ax.set_ylabel('Accuracy')
            ax.set_title(f'{selected_attack.upper()} Attack Results')
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{acc:.4f}', ha='center', va='bottom')
            
            st.pyplot(fig)

with tab3:
    st.header("Robustness Curve Analysis")
    
    st.write("Evaluate model robustness across different perturbation budgets (epsilon values).")
    
    # Epsilon range
    epsilon_min = st.slider("Min Epsilon", 0.001, 0.1, 0.01, 0.001)
    epsilon_max = st.slider("Max Epsilon", 0.01, 0.5, 0.3, 0.01)
    num_epsilons = st.slider("Number of Epsilon Values", 5, 20, 10, 1)
    
    epsilons = np.linspace(epsilon_min, epsilon_max, num_epsilons)
    
    if st.button("Generate Robustness Curve"):
        with st.spinner("Generating robustness curve..."):
            # Setup model
            model = create_model(selected_model, num_classes=10)
            model.to(device)
            model.eval()
            
            # Setup dataset
            if selected_dataset == "synthetic":
                dataset = SyntheticDataset(num_samples=min(num_samples, 500), num_classes=10, seed=42)
            else:  # cifar10
                dataset = load_cifar10(root="./data", train=False, download=True)
            
            accuracies = []
            
            for epsilon in epsilons:
                # Update attack parameters
                current_params = attack_params.copy()
                if selected_attack in ["fgsm", "pgd"]:
                    current_params["epsilon"] = epsilon
                elif selected_attack == "autoattack":
                    current_params["eps"] = epsilon
                
                # Setup attack
                attack = create_attack(selected_attack, model, device, **current_params)
                
                # Evaluate
                correct = 0
                total = 0
                
                for i in range(0, min(num_samples, len(dataset)), batch_size):
                    batch_end = min(i + batch_size, num_samples)
                    batch_images = []
                    batch_labels = []
                    
                    for j in range(i, batch_end):
                        image, label = dataset[j]
                        batch_images.append(image)
                        batch_labels.append(label)
                    
                    batch_images = torch.stack(batch_images).to(device)
                    batch_labels = torch.tensor(batch_labels).to(device)
                    
                    # Generate adversarial examples
                    adversarial_images = attack.attack(batch_images, batch_labels)
                    
                    # Compute accuracy
                    with torch.no_grad():
                        outputs = model(adversarial_images)
                        predictions = torch.argmax(outputs, dim=1)
                        correct += (predictions == batch_labels).sum().item()
                    
                    total += len(batch_labels)
                
                accuracy = correct / total
                accuracies.append(accuracy)
            
            # Plot robustness curve
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(epsilons, accuracies, 'o-', linewidth=2, markersize=6, label=f'{selected_attack.upper()} Accuracy')
            ax.set_xlabel('Epsilon (Perturbation Budget)')
            ax.set_ylabel('Accuracy')
            ax.set_title(f'Robustness Curve - {selected_attack.upper()}')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% Accuracy')
            
            st.pyplot(fig)
            
            # Display table
            st.subheader("Results Table")
            import pandas as pd
            
            results_df = pd.DataFrame({
                'Epsilon': epsilons,
                'Accuracy': accuracies
            })
            
            st.dataframe(results_df, use_container_width=True)

with tab4:
    st.header("About This Demo")
    
    st.markdown("""
    ## Adversarial Examples & Robustness Testing
    
    This interactive demo showcases adversarial example generation and robustness evaluation for deep learning models.
    
    ### Features
    
    - **Multiple Attack Methods**: FGSM, PGD, C&W, AutoAttack
    - **Model Architectures**: Simple CNN, ResNet-18, VGG-16
    - **Datasets**: Synthetic patterns, CIFAR-10
    - **Comprehensive Evaluation**: Single examples, batch evaluation, robustness curves
    - **Visualization**: Adversarial examples, perturbations, performance metrics
    
    ### Attack Methods
    
    1. **FGSM (Fast Gradient Sign Method)**: Single-step attack using gradient sign
    2. **PGD (Projected Gradient Descent)**: Iterative attack with projection
    3. **C&W (Carlini & Wagner)**: Optimization-based attack
    4. **AutoAttack**: Ensemble of multiple attack methods
    
    ### Metrics
    
    - **Clean Accuracy**: Model accuracy on original images
    - **Adversarial Accuracy**: Model accuracy on adversarial examples
    - **Attack Success Rate**: Percentage of successful attacks
    - **Perturbation Magnitude**: L2 and L∞ norms of perturbations
    
    ### Usage Instructions
    
    1. Select your preferred model architecture and dataset
    2. Choose an attack method and configure parameters
    3. Run evaluations in the different tabs
    4. Analyze results and visualizations
    
    ### Technical Details
    
    - Built with PyTorch for deep learning
    - Streamlit for interactive interface
    - Support for CUDA, MPS (Apple Silicon), and CPU
    - Reproducible results with fixed random seeds
    
    ### Limitations & Disclaimers
    
    - Results may vary due to randomness and model initialization
    - Adversarial examples are not guaranteed to transfer across models
    - This tool is for research and educational purposes only
    - Not suitable for production security assessments without additional validation
    """)
    
    st.markdown("""
    ### References
    
    - Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples.
    - Madry, A., et al. (2017). Towards deep learning models resistant to adversarial attacks.
    - Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks.
    - Croce, F., & Hein, M. (2020). Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks.
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    Adversarial Examples Demo | Built with Streamlit & PyTorch | For Research & Education Only
</div>
""", unsafe_allow_html=True)
