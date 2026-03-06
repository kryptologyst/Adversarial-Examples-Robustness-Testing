# Adversarial Examples & Robustness Testing

Comprehensive framework for generating adversarial examples and evaluating model robustness in deep learning systems.

## ⚠️ Important Disclaimer

**This tool is for research and educational purposes only.**

- Adversarial examples may be unstable or misleading
- Results should not be used for regulated decisions without human review
- This tool is not a substitute for professional security assessment
- Use responsibly and in accordance with applicable laws and regulations

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Adversarial-Examples-Robustness-Testing.git
cd Adversarial-Examples-Robustness-Testing

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```bash
# Run evaluation with default configuration
python scripts/evaluate.py

# Run with specific configuration
python scripts/evaluate.py --config configs/cifar10.yaml --attack fgsm

# Generate robustness curve
python scripts/evaluate.py --config configs/cifar10.yaml --robustness-curve --attack pgd

# Launch interactive demo
streamlit run demo/app.py
```

## 📁 Project Structure

```
├── src/                    # Source code
│   ├── attacks/           # Adversarial attack implementations
│   ├── data/              # Data loading and preprocessing
│   ├── eval/               # Evaluation metrics
│   ├── models/             # Model architectures
│   ├── utils/              # Utility functions
│   └── viz/                # Visualization tools
├── configs/                # Configuration files
├── scripts/                # Evaluation scripts
├── demo/                   # Interactive demo
├── tests/                  # Unit tests
├── data/                   # Data directory
├── assets/                 # Generated plots and results
└── docs/                   # Documentation
```

## 🔧 Configuration

The framework uses YAML configuration files for easy customization:

### Model Configuration

```yaml
model:
  name: "resnet18"          # Model architecture
  num_classes: 10           # Number of classes
  pretrained: false         # Use pretrained weights
  checkpoint_path: null    # Path to model checkpoint
```

### Data Configuration

```yaml
data:
  name: "cifar10"           # Dataset name
  batch_size: 32            # Batch size
  num_workers: 4            # Number of workers
  shuffle: false            # Shuffle data
```

### Attack Configuration

```yaml
attacks:
  fgsm:
    epsilon: 0.03           # Perturbation budget
    targeted: false         # Targeted attack
  pgd:
    epsilon: 0.03           # Perturbation budget
    alpha: 0.01             # Step size
    steps: 40               # Number of iterations
    random_start: true      # Random initialization
```

## Supported Attack Methods

### 1. FGSM (Fast Gradient Sign Method)
- **Type**: Single-step attack
- **Advantage**: Fast computation
- **Use Case**: Quick robustness assessment

### 2. PGD (Projected Gradient Descent)
- **Type**: Iterative attack
- **Advantage**: Strong attack performance
- **Use Case**: Comprehensive robustness evaluation

### 3. C&W (Carlini & Wagner)
- **Type**: Optimization-based attack
- **Advantage**: High success rate
- **Use Case**: Advanced security testing

### 4. AutoAttack
- **Type**: Ensemble attack
- **Advantage**: State-of-the-art performance
- **Use Case**: Benchmark evaluation

## Evaluation Metrics

### Robustness Metrics
- **Clean Accuracy**: Model accuracy on original images
- **Adversarial Accuracy**: Model accuracy on adversarial examples
- **Attack Success Rate**: Percentage of successful attacks
- **Robust Accuracy**: Accuracy under adversarial conditions

### Perturbation Metrics
- **L2 Norm**: Euclidean distance of perturbations
- **L∞ Norm**: Maximum pixel-wise perturbation
- **L1 Norm**: Manhattan distance of perturbations

### Gradient Analysis
- **Gradient Magnitude**: Strength of gradients
- **Gradient Consistency**: Stability of gradients
- **Vanishing Gradients**: Detection of gradient masking

## Visualization Features

- **Adversarial Examples**: Side-by-side comparison of original and adversarial images
- **Perturbation Patterns**: Visualization of attack perturbations
- **Robustness Curves**: Accuracy vs. perturbation budget
- **Attack Comparison**: Performance comparison across different attacks
- **Confidence Distributions**: Analysis of model confidence

## Interactive Demo

The Streamlit demo provides an intuitive interface for:

- **Single Example Analysis**: Generate adversarial examples for individual images
- **Batch Evaluation**: Evaluate robustness on multiple samples
- **Robustness Curves**: Analyze performance across perturbation budgets
- **Real-time Visualization**: Interactive plots and metrics

### Launch Demo

```bash
streamlit run demo/app.py
```

## Testing

Run the test suite to ensure everything works correctly:

```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_attacks.py
pytest tests/test_models.py
pytest tests/test_metrics.py
```

## Performance Considerations

### Device Support
- **CUDA**: Optimal performance for GPU acceleration
- **MPS**: Apple Silicon optimization
- **CPU**: Fallback for systems without GPU

### Memory Management
- Automatic device memory clearing
- Batch size optimization
- Gradient checkpointing for large models

### Reproducibility
- Fixed random seeds across all components
- Deterministic operations where possible
- Consistent results across runs

## Research Applications

### Model Robustness Assessment
- Evaluate model vulnerability to adversarial attacks
- Compare robustness across different architectures
- Analyze the impact of training strategies

### Defense Mechanism Evaluation
- Test effectiveness of adversarial training
- Evaluate robustness enhancement techniques
- Compare defense strategies

### Security Analysis
- Identify model weaknesses
- Assess real-world attack feasibility
- Develop robust model architectures

## Dataset Support

### Built-in Datasets
- **Synthetic**: Generated patterns for testing
- **CIFAR-10**: Standard computer vision benchmark
- **ImageNet**: Large-scale image classification

### Custom Datasets
- Easy integration with custom data loaders
- Support for various image formats
- Flexible preprocessing pipelines

## 🛠️ Advanced Usage

### Custom Attack Implementation

```python
from src.attacks.base import BaseAttack

class CustomAttack(BaseAttack):
    def attack(self, images, labels, **kwargs):
        # Implement your attack logic
        return adversarial_images
```

### Custom Model Integration

```python
from src.models.architectures import create_model

# Register custom model
custom_model = create_model("custom_model", num_classes=10)
```

### Evaluation Pipeline

```python
from src.eval.metrics import RobustnessMetrics

metrics = RobustnessMetrics(device=device)
results = metrics.compute_attack_success_rate(
    model, original_images, adversarial_images, labels
)
```

## Contributing

We welcome contributions! Please see our contributing guidelines for details on:

- Code style and formatting
- Testing requirements
- Documentation standards
- Pull request process

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Streamlit team for the interactive web framework
- The adversarial machine learning research community
- Contributors and users of this project

## Support

For questions, issues, or contributions:

- Open an issue on GitHub
- Check the documentation
- Review the example configurations
- Run the test suite for troubleshooting

---

**Remember**: This tool is for research and educational purposes only. Always use responsibly and in accordance with applicable laws and regulations.
# Adversarial-Examples-Robustness-Testing
