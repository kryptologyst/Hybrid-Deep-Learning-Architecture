#!/usr/bin/env python3
"""Quick demo script for hybrid deep learning architecture project."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
from src.data.datasets import SyntheticTimeSeriesDataset, create_data_loaders
from src.models.baselines import create_baseline_models
from src.models.hybrid import create_hybrid_models
from src.utils.core import set_seed, get_device, count_parameters
from src.eval.metrics import ModelEvaluator


def main():
    """Run a quick demonstration of the hybrid deep learning project."""
    print("🧠 Hybrid Deep Learning Architecture Demo")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")
    
    # Create dataset
    print("\n📊 Creating synthetic dataset...")
    dataset = SyntheticTimeSeriesDataset(
        num_samples=200,
        sequence_length=20,
        spatial_size=(32, 32),
        num_classes=2,
        noise_level=0.1,
        seed=42
    )
    
    print(f"Dataset created: {len(dataset)} samples")
    print(f"Data shape: {dataset.data.shape}")
    print(f"Class distribution: {torch.bincount(dataset.labels).tolist()}")
    
    # Create data loaders
    print("\n🔄 Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset=dataset,
        batch_size=16,
        train_ratio=0.7,
        val_ratio=0.15,
        seed=42
    )
    
    print(f"Train: {len(train_loader.dataset)} samples")
    print(f"Validation: {len(val_loader.dataset)} samples")
    print(f"Test: {len(test_loader.dataset)} samples")
    
    # Create models
    print("\n🏗️ Creating model architectures...")
    input_shape = (20, 1, 32, 32)
    num_classes = 2
    
    # Baseline models
    baseline_models = create_baseline_models(
        input_shape=input_shape,
        num_classes=num_classes,
        device=device
    )
    
    # Hybrid models
    hybrid_models = create_hybrid_models(
        input_shape=input_shape,
        num_classes=num_classes,
        device=device
    )
    
    # Combine all models
    all_models = {**baseline_models, **hybrid_models}
    
    print("\nModel architectures created:")
    for name, model in all_models.items():
        param_count = count_parameters(model)
        print(f"  {name:15} : {param_count:>8,} parameters")
    
    # Test forward pass
    print("\n🧪 Testing model forward passes...")
    test_input = torch.randn(2, 20, 1, 32, 32).to(device)
    
    successful_models = []
    for name, model in all_models.items():
        try:
            with torch.no_grad():
                output = model(test_input)
            print(f"  ✓ {name:15} : Output shape {output.shape}")
            successful_models.append(name)
        except Exception as e:
            print(f"  ✗ {name:15} : Error - {str(e)[:50]}...")
    
    # Simulate evaluation
    print("\n📈 Simulating model evaluation...")
    evaluator = ModelEvaluator(num_classes=2)
    
    # Get some test data
    test_data, test_labels = [], []
    for batch_data, batch_labels in test_loader:
        test_data.append(batch_data)
        test_labels.append(batch_labels)
        if len(test_data) >= 2:  # Limit for demo
            break
    
    test_data = torch.cat(test_data, dim=0)
    test_labels = torch.cat(test_labels, dim=0)
    
    # Evaluate successful models
    for name in successful_models:
        model = all_models[name]
        try:
            with torch.no_grad():
                outputs = model(test_data)
                probabilities = torch.softmax(outputs, dim=1)
                predictions = outputs.argmax(dim=1)
            
            evaluator.evaluate_model(
                model_name=name,
                y_true=test_labels.cpu().numpy(),
                y_pred=predictions.cpu().numpy(),
                y_prob=probabilities.cpu().numpy(),
                num_parameters=count_parameters(model)
            )
            
        except Exception as e:
            print(f"  ✗ Error evaluating {name}: {str(e)[:50]}...")
    
    # Show results
    if evaluator.results:
        print("\n🏆 Model Performance Summary:")
        leaderboard = evaluator.get_leaderboard(metric='accuracy')
        
        for _, row in leaderboard.iterrows():
            model_name = row['Model']
            accuracy = row['accuracy']
            f1_score = row['f1_score']
            params = row['num_parameters']
            print(f"  {model_name:15} : Accuracy={accuracy:.3f}, F1={f1_score:.3f}, Params={params:,}")
    
    # Project summary
    print("\n" + "=" * 50)
    print("📋 Project Summary:")
    print(f"  • Domain: Meta/Hybrid Deep Learning Architecture")
    print(f"  • Models: {len(successful_models)}/{len(all_models)} architectures working")
    print(f"  • Dataset: {len(dataset)} synthetic time series samples")
    print(f"  • Device: {device}")
    print(f"  • Framework: PyTorch {torch.__version__}")
    
    print("\n🚀 Next Steps:")
    print("  1. Run full training: python scripts/train.py")
    print("  2. Launch demo app: streamlit run demo/app.py")
    print("  3. Explore notebook: jupyter notebook notebooks/demo.ipynb")
    
    print("\n⚠️  Safety Notice:")
    print("  This is a research/educational project. Not for production use.")
    print("  Author: kryptologyst | GitHub: https://github.com/kryptologyst")
    
    print("\n✨ Demo completed successfully!")


if __name__ == "__main__":
    main()
