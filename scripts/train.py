"""Main training script for hybrid deep learning architecture project."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any

import torch
import yaml
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.datasets import SyntheticTimeSeriesDataset, create_data_loaders
from src.models.baselines import create_baseline_models, ClassicalBaseline
from src.models.hybrid import create_hybrid_models
from src.train.trainer import Trainer, ClassicalTrainer
from src.eval.metrics import ModelEvaluator
from src.utils.core import set_seed, get_device, setup_logging


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_dataset(config: Dict[str, Any]) -> SyntheticTimeSeriesDataset:
    """Create dataset based on configuration.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Dataset instance.
    """
    data_config = config['data']
    
    dataset = SyntheticTimeSeriesDataset(
        num_samples=data_config['num_samples'],
        sequence_length=data_config['sequence_length'],
        spatial_size=tuple(data_config['spatial_size']),
        num_classes=data_config['num_classes'],
        noise_level=data_config['noise_level'],
        seed=config['system']['seed']
    )
    
    return dataset


def create_model(config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Create model based on configuration.
    
    Args:
        config: Configuration dictionary.
        device: Device to create model on.
        
    Returns:
        Model instance.
    """
    model_config = config['model']
    data_config = config['data']
    
    # Determine input shape
    input_shape = (
        data_config['sequence_length'],
        data_config['input_channels'],
        data_config['spatial_size'][0],
        data_config['spatial_size'][1]
    )
    
    model_type = model_config['type']
    
    if model_type in ['cnn_lstm', 'cnn_transformer', 'multiscale', 'attention_fusion']:
        # Create hybrid model
        hybrid_models = create_hybrid_models(
            input_shape=input_shape,
            num_classes=data_config['num_classes'],
            device=device
        )
        model = hybrid_models[model_type]
    else:
        # Create baseline model
        baseline_models = create_baseline_models(
            input_shape=input_shape,
            num_classes=data_config['num_classes'],
            device=device
        )
        model = baseline_models[model_type]
    
    return model


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device
) -> Dict[str, Any]:
    """Train the model.
    
    Args:
        model: Model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        test_loader: Test data loader.
        config: Configuration dictionary.
        device: Device to train on.
        
    Returns:
        Training history.
    """
    training_config = config['training']
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        scheduler_patience=training_config['scheduler_patience'],
        early_stopping_patience=training_config['early_stopping_patience'],
        checkpoint_dir=config['system']['checkpoint_dir']
    )
    
    # Train model
    history = trainer.train(
        epochs=training_config['epochs'],
        save_best=training_config['save_best'],
        save_last=training_config['save_last']
    )
    
    return history


def evaluate_models(
    models: Dict[str, torch.nn.Module],
    test_loader: DataLoader,
    device: torch.device,
    config: Dict[str, Any]
) -> ModelEvaluator:
    """Evaluate multiple models.
    
    Args:
        models: Dictionary of models to evaluate.
        test_loader: Test data loader.
        device: Device to evaluate on.
        config: Configuration dictionary.
        
    Returns:
        Model evaluator with results.
    """
    evaluator = ModelEvaluator(num_classes=config['data']['num_classes'])
    
    for model_name, model in models.items():
        logging.info(f"Evaluating {model_name}")
        
        # Set model to evaluation mode
        model.eval()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                # Forward pass
                output = model(data)
                probabilities = torch.softmax(output, dim=1)
                predictions = output.argmax(dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Evaluate model
        evaluator.evaluate_model(
            model_name=model_name,
            y_true=all_targets,
            y_pred=all_predictions,
            y_prob=all_probabilities,
            num_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
    
    return evaluator


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train hybrid deep learning models')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                      help='Path to configuration file')
    parser.add_argument('--model', type=str, default='all',
                      help='Model to train (all, cnn_lstm, cnn_transformer, etc.)')
    parser.add_argument('--eval-only', action='store_true',
                      help='Only evaluate existing models')
    parser.add_argument('--checkpoint', type=str, default=None,
                      help='Path to checkpoint to load')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    log_level = config['system']['log_level']
    log_file = config['system']['log_file']
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    setup_logging(level=log_level, log_file=log_file)
    
    # Set random seed
    set_seed(config['system']['seed'])
    
    # Get device
    device = get_device()
    logging.info(f"Using device: {device}")
    
    # Create dataset
    logging.info("Creating dataset...")
    dataset = create_dataset(config)
    
    # Create data loaders
    data_config = config['data']
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset=dataset,
        batch_size=data_config['batch_size'],
        train_ratio=data_config['train_ratio'],
        val_ratio=data_config['val_ratio'],
        num_workers=data_config['num_workers'],
        pin_memory=data_config['pin_memory'],
        seed=config['system']['seed']
    )
    
    # Determine input shape
    input_shape = (
        data_config['sequence_length'],
        data_config['input_channels'],
        data_config['spatial_size'][0],
        data_config['spatial_size'][1]
    )
    
    # Create models to train/evaluate
    models_to_train = {}
    
    if args.model == 'all':
        # Train all models
        baseline_models = create_baseline_models(
            input_shape=input_shape,
            num_classes=data_config['num_classes'],
            device=device
        )
        hybrid_models = create_hybrid_models(
            input_shape=input_shape,
            num_classes=data_config['num_classes'],
            device=device
        )
        models_to_train.update(baseline_models)
        models_to_train.update(hybrid_models)
    else:
        # Train specific model
        if args.model in ['cnn_lstm', 'cnn_transformer', 'multiscale', 'attention_fusion']:
            hybrid_models = create_hybrid_models(
                input_shape=input_shape,
                num_classes=data_config['num_classes'],
                device=device
            )
            models_to_train[args.model] = hybrid_models[args.model]
        else:
            baseline_models = create_baseline_models(
                input_shape=input_shape,
                num_classes=data_config['num_classes'],
                device=device
            )
            models_to_train[args.model] = baseline_models[args.model]
    
    # Train models
    if not args.eval_only:
        logging.info("Starting training...")
        
        for model_name, model in models_to_train.items():
            logging.info(f"Training {model_name}")
            
            # Update config for this model
            model_config = config.copy()
            model_config['model']['type'] = model_name
            
            # Train model
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=model_config,
                device=device
            )
            
            logging.info(f"Training completed for {model_name}")
    
    # Evaluate models
    logging.info("Starting evaluation...")
    evaluator = evaluate_models(
        models=models_to_train,
        test_loader=test_loader,
        device=device,
        config=config
    )
    
    # Generate leaderboard
    leaderboard = evaluator.get_leaderboard(metric='accuracy')
    logging.info("Model Leaderboard:")
    logging.info(f"\n{leaderboard.to_string()}")
    
    # Save results
    results_path = "assets/evaluation_results.json"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    evaluator.save_results(results_path)
    
    # Generate plots
    if config['evaluation']['plot_confusion_matrix']:
        evaluator.plot_confusion_matrices(save_path="assets/confusion_matrices.png")
    
    if config['evaluation']['plot_metrics_comparison']:
        evaluator.plot_metrics_comparison(save_path="assets/metrics_comparison.png")
    
    logging.info("Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
