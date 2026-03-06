"""Main evaluation script for adversarial robustness testing."""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from tqdm import tqdm

from src.attacks.base import create_attack, get_available_attacks
from src.data.loaders import SyntheticDataset, load_cifar10, create_data_loaders
from src.eval.metrics import RobustnessMetrics, compute_comprehensive_metrics
from src.models.architectures import create_model, get_available_models
from src.utils.device import get_device, set_seed
from src.viz.plots import AdversarialVisualizer


class AdversarialEvaluator:
    """Main evaluator for adversarial robustness testing."""
    
    def __init__(
        self,
        config: Dict,
        device: torch.device,
        save_dir: str = "./results",
    ):
        """
        Initialize evaluator.
        
        Args:
            config: Configuration dictionary.
            device: Device to run evaluation on.
            save_dir: Directory to save results.
        """
        self.config = config
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.model = None
        self.dataset = None
        self.data_loader = None
        self.metrics = RobustnessMetrics(device=device)
        self.visualizer = AdversarialVisualizer(save_dir=str(self.save_dir / "plots"))
        
        # Set random seed
        set_seed(config.get('seed', 42))
    
    def setup_model(self) -> nn.Module:
        """Setup and load model."""
        model_config = self.config['model']
        
        # Create model
        model = create_model(
            model_name=model_config['name'],
            num_classes=model_config['num_classes'],
            pretrained=model_config.get('pretrained', False),
            **model_config.get('kwargs', {})
        )
        
        # Load checkpoint if specified
        if 'checkpoint_path' in model_config and model_config['checkpoint_path']:
            checkpoint_path = model_config['checkpoint_path']
            if os.path.exists(checkpoint_path):
                print(f"Loading model from {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    model.load_state_dict(checkpoint)
            else:
                print(f"Checkpoint not found at {checkpoint_path}, using random weights")
        
        model.to(self.device)
        model.eval()
        
        self.model = model
        return model
    
    def setup_data(self) -> Tuple[torch.utils.data.Dataset, torch.utils.data.DataLoader]:
        """Setup dataset and data loader."""
        data_config = self.config['data']
        
        if data_config['name'] == 'synthetic':
            dataset = SyntheticDataset(
                num_samples=data_config.get('num_samples', 1000),
                num_classes=data_config.get('num_classes', 10),
                image_size=tuple(data_config.get('image_size', [32, 32])),
                noise_level=data_config.get('noise_level', 0.1),
                seed=self.config.get('seed', 42),
            )
        elif data_config['name'] == 'cifar10':
            dataset = load_cifar10(
                root=data_config.get('root', './data'),
                train=data_config.get('train', False),
                download=data_config.get('download', True),
            )
        else:
            raise ValueError(f"Unknown dataset: {data_config['name']}")
        
        data_loader = create_data_loaders(
            dataset=dataset,
            batch_size=data_config.get('batch_size', 32),
            num_workers=data_config.get('num_workers', 4),
            shuffle=data_config.get('shuffle', False),
            device=self.device,
        )
        
        self.dataset = dataset
        self.data_loader = data_loader
        
        return dataset, data_loader
    
    def evaluate_single_attack(
        self,
        attack_name: str,
        attack_config: Dict,
        num_samples: Optional[int] = None,
    ) -> Dict:
        """
        Evaluate a single attack method.
        
        Args:
            attack_name: Name of the attack.
            attack_config: Attack configuration.
            num_samples: Number of samples to evaluate (None for all).
            
        Returns:
            Dictionary with evaluation results.
        """
        print(f"\nEvaluating {attack_name.upper()} attack...")
        
        # Create attack
        attack = create_attack(
            attack_name=attack_name,
            model=self.model,
            device=self.device,
            **attack_config
        )
        
        # Initialize results
        results = {
            'attack_name': attack_name,
            'attack_config': attack_config,
            'metrics': {},
            'examples': [],
        }
        
        # Evaluate on batches
        total_samples = 0
        all_metrics = []
        
        for batch_idx, (images, labels) in enumerate(tqdm(self.data_loader, desc=f"{attack_name} evaluation")):
            if num_samples and total_samples >= num_samples:
                break
            
            # Move to device
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Limit batch size if needed
            if num_samples and total_samples + images.size(0) > num_samples:
                images = images[:num_samples - total_samples]
                labels = labels[:num_samples - total_samples]
            
            # Generate adversarial examples
            adversarial_images = attack.attack(images, labels)
            
            # Compute metrics
            batch_metrics = compute_comprehensive_metrics(
                model=self.model,
                original_images=images,
                adversarial_images=adversarial_images,
                labels=labels,
                device=self.device,
            )
            
            all_metrics.append(batch_metrics)
            
            # Store examples for visualization
            if batch_idx == 0:  # Store first batch examples
                results['examples'] = {
                    'original_images': images[:8].cpu(),
                    'adversarial_images': adversarial_images[:8].cpu(),
                    'labels': labels[:8].cpu(),
                }
            
            total_samples += images.size(0)
        
        # Aggregate metrics
        aggregated_metrics = self._aggregate_metrics(all_metrics)
        results['metrics'] = aggregated_metrics
        
        print(f"Completed {attack_name} evaluation on {total_samples} samples")
        print(f"Clean Accuracy: {aggregated_metrics['attack_success']['clean_accuracy']:.4f}")
        print(f"Adversarial Accuracy: {aggregated_metrics['attack_success']['adversarial_accuracy']:.4f}")
        print(f"Attack Success Rate: {aggregated_metrics['attack_success']['attack_success_rate']:.4f}")
        
        return results
    
    def evaluate_robustness_curve(
        self,
        attack_name: str,
        attack_config: Dict,
        epsilons: List[float],
        num_samples: Optional[int] = None,
    ) -> Dict:
        """
        Evaluate robustness curve across different epsilon values.
        
        Args:
            attack_name: Name of the attack.
            attack_config: Attack configuration.
            epsilons: List of epsilon values to test.
            num_samples: Number of samples to evaluate.
            
        Returns:
            Dictionary with robustness curve results.
        """
        print(f"\nEvaluating robustness curve for {attack_name.upper()}...")
        
        # Create attack
        attack = create_attack(
            attack_name=attack_name,
            model=self.model,
            device=self.device,
            **attack_config
        )
        
        # Initialize results
        results = {
            'attack_name': attack_name,
            'epsilons': epsilons,
            'accuracies': [],
            'attack_success_rates': [],
        }
        
        # Evaluate at each epsilon
        for epsilon in tqdm(epsilons, desc="Robustness curve"):
            # Update attack epsilon
            if hasattr(attack, 'epsilon'):
                attack.epsilon = epsilon
            
            # Evaluate on subset of data
            accuracies = []
            attack_success_rates = []
            
            sample_count = 0
            for images, labels in self.data_loader:
                if num_samples and sample_count >= num_samples:
                    break
                
                # Move to device
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Limit batch size if needed
                if num_samples and sample_count + images.size(0) > num_samples:
                    images = images[:num_samples - sample_count]
                    labels = labels[:num_samples - sample_count]
                
                # Generate adversarial examples
                adversarial_images = attack.attack(images, labels, epsilon=epsilon)
                
                # Compute accuracy
                accuracy = self.metrics.compute_accuracy(self.model, adversarial_images, labels)
                accuracies.append(accuracy)
                
                # Compute attack success rate
                attack_metrics = self.metrics.compute_attack_success_rate(
                    self.model, images, adversarial_images, labels
                )
                attack_success_rates.append(attack_metrics['attack_success_rate'])
                
                sample_count += images.size(0)
            
            # Average results
            avg_accuracy = sum(accuracies) / len(accuracies)
            avg_attack_success = sum(attack_success_rates) / len(attack_success_rates)
            
            results['accuracies'].append(avg_accuracy)
            results['attack_success_rates'].append(avg_attack_success)
            
            print(f"Epsilon {epsilon:.3f}: Accuracy {avg_accuracy:.4f}, Attack Success {avg_attack_success:.4f}")
        
        return results
    
    def _aggregate_metrics(self, metrics_list: List[Dict]) -> Dict:
        """Aggregate metrics across batches."""
        if not metrics_list:
            return {}
        
        # Initialize aggregated metrics
        aggregated = {}
        
        for key in metrics_list[0].keys():
            if isinstance(metrics_list[0][key], dict):
                aggregated[key] = {}
                for subkey in metrics_list[0][key].keys():
                    values = [m[key][subkey] for m in metrics_list]
                    aggregated[key][subkey] = sum(values) / len(values)
            else:
                values = [m[key] for m in metrics_list]
                aggregated[key] = sum(values) / len(values)
        
        return aggregated
    
    def save_results(self, results: Dict, filename: str = "evaluation_results.json") -> None:
        """Save evaluation results to file."""
        # Convert tensors to lists for JSON serialization
        def convert_tensors(obj):
            if isinstance(obj, torch.Tensor):
                return obj.cpu().tolist()
            elif isinstance(obj, dict):
                return {k: convert_tensors(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_tensors(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_tensors(results)
        
        # Save to file
        results_path = self.save_dir / filename
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {results_path}")
    
    def create_visualizations(self, results: Dict) -> None:
        """Create visualizations from results."""
        print("\nCreating visualizations...")
        
        # Plot adversarial examples
        if 'examples' in results:
            examples = results['examples']
            self.visualizer.plot_adversarial_examples(
                original_images=examples['original_images'],
                adversarial_images=examples['adversarial_images'],
                original_labels=examples['labels'],
                adversarial_labels=examples['labels'],  # Placeholder
                save_name=f"{results['attack_name']}_examples"
            )
        
        # Plot perturbations
        if 'examples' in results:
            examples = results['examples']
            self.visualizer.plot_perturbations(
                original_images=examples['original_images'],
                adversarial_images=examples['adversarial_images'],
                save_name=f"{results['attack_name']}_perturbations"
            )
        
        # Plot perturbation distribution
        if 'metrics' in results and 'perturbation' in results['metrics']:
            self.visualizer.plot_perturbation_distribution(
                original_images=examples['original_images'],
                adversarial_images=examples['adversarial_images'],
                save_name=f"{results['attack_name']}_perturbation_dist"
            )
        
        print("Visualizations created successfully!")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Adversarial Robustness Evaluation")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, cuda, mps)")
    parser.add_argument("--num-samples", type=int, default=None, help="Number of samples to evaluate")
    parser.add_argument("--save-dir", type=str, default="./results", help="Directory to save results")
    parser.add_argument("--attack", type=str, default=None, help="Specific attack to evaluate")
    parser.add_argument("--robustness-curve", action="store_true", help="Evaluate robustness curve")
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = args.config
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        print("Using default configuration...")
        config = get_default_config()
    else:
        config = OmegaConf.load(config_path)
    
    # Get device
    device = get_device(args.device if args.device != "auto" else None)
    
    # Initialize evaluator
    evaluator = AdversarialEvaluator(config, device, args.save_dir)
    
    # Setup model and data
    print("Setting up model and data...")
    evaluator.setup_model()
    evaluator.setup_data()
    
    # Run evaluation
    if args.robustness_curve:
        # Evaluate robustness curve
        attack_config = config['attacks'][args.attack or 'fgsm']
        epsilons = config.get('robustness_curve', {}).get('epsilons', [0.01, 0.02, 0.05, 0.1, 0.2])
        
        results = evaluator.evaluate_robustness_curve(
            attack_name=args.attack or 'fgsm',
            attack_config=attack_config,
            epsilons=epsilons,
            num_samples=args.num_samples,
        )
        
        # Plot robustness curve
        evaluator.visualizer.plot_robustness_curve(
            epsilons=results['epsilons'],
            accuracies=results['accuracies'],
            attack_name=results['attack_name'],
            save_name=f"{results['attack_name']}_robustness_curve"
        )
        
    else:
        # Evaluate specific attack or all attacks
        if args.attack:
            attacks_to_evaluate = [args.attack]
        else:
            attacks_to_evaluate = list(config['attacks'].keys())
        
        all_results = {}
        
        for attack_name in attacks_to_evaluate:
            if attack_name in config['attacks']:
                attack_config = config['attacks'][attack_name]
                
                results = evaluator.evaluate_single_attack(
                    attack_name=attack_name,
                    attack_config=attack_config,
                    num_samples=args.num_samples,
                )
                
                all_results[attack_name] = results
                
                # Create visualizations
                evaluator.create_visualizations(results)
        
        # Save all results
        evaluator.save_results(all_results, "all_evaluation_results.json")
    
    print("\nEvaluation completed successfully!")


def get_default_config() -> Dict:
    """Get default configuration."""
    return {
        'seed': 42,
        'model': {
            'name': 'simple_cnn',
            'num_classes': 10,
            'pretrained': False,
            'kwargs': {}
        },
        'data': {
            'name': 'synthetic',
            'num_samples': 1000,
            'num_classes': 10,
            'image_size': [32, 32],
            'noise_level': 0.1,
            'batch_size': 32,
            'num_workers': 4,
            'shuffle': False,
        },
        'attacks': {
            'fgsm': {
                'epsilon': 0.1,
                'targeted': False,
                'verbose': False,
            },
            'pgd': {
                'epsilon': 0.1,
                'alpha': 0.01,
                'steps': 40,
                'random_start': True,
                'targeted': False,
                'verbose': False,
            },
            'cw': {
                'c': 1.0,
                'kappa': 0.0,
                'steps': 1000,
                'lr': 0.01,
                'targeted': False,
                'verbose': False,
            },
        },
        'robustness_curve': {
            'epsilons': [0.01, 0.02, 0.05, 0.1, 0.2, 0.3],
        },
    }


if __name__ == "__main__":
    main()
