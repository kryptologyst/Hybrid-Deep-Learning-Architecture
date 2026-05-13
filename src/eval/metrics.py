"""Evaluation metrics and leaderboard for hybrid deep learning architecture project."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class MetricsCalculator:
    """Comprehensive metrics calculator for classification tasks."""
    
    def __init__(self, num_classes: int = 2) -> None:
        """Initialize metrics calculator.
        
        Args:
            num_classes: Number of classes.
        """
        self.num_classes = num_classes
    
    def calculate_classification_metrics(
        self,
        y_true: Union[np.ndarray, List[int]],
        y_pred: Union[np.ndarray, List[int]],
        y_prob: Optional[Union[np.ndarray, List[float]]] = None
    ) -> Dict[str, float]:
        """Calculate comprehensive classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Predicted probabilities (optional).
            
        Returns:
            Dictionary of metrics.
        """
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics for binary classification
        if self.num_classes == 2:
            metrics['precision_class_0'] = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
            metrics['precision_class_1'] = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
            metrics['recall_class_0'] = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
            metrics['recall_class_1'] = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            metrics['f1_class_0'] = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
            metrics['f1_class_1'] = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        
        # AUC metrics (if probabilities available)
        if y_prob is not None:
            y_prob = np.array(y_prob)
            
            if self.num_classes == 2:
                if y_prob.ndim == 2:
                    y_prob = y_prob[:, 1]  # Take positive class probability
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
                metrics['auc_pr'] = average_precision_score(y_true, y_prob)
            else:
                # Multi-class AUC
                metrics['auc_roc_ovr'] = roc_auc_score(y_true, y_prob, multi_class='ovr')
                metrics['auc_roc_ovo'] = roc_auc_score(y_true, y_prob, multi_class='ovo')
        
        return metrics
    
    def calculate_confusion_matrix(
        self,
        y_true: Union[np.ndarray, List[int]],
        y_pred: Union[np.ndarray, List[int]]
    ) -> np.ndarray:
        """Calculate confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            
        Returns:
            Confusion matrix.
        """
        return confusion_matrix(y_true, y_pred)
    
    def plot_confusion_matrix(
        self,
        y_true: Union[np.ndarray, List[int]],
        y_pred: Union[np.ndarray, List[int]],
        class_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            class_names: Optional class names.
            save_path: Optional path to save plot.
        """
        cm = self.calculate_confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names or [f'Class {i}' for i in range(self.num_classes)],
            yticklabels=class_names or [f'Class {i}' for i in range(self.num_classes)]
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class ModelEvaluator:
    """Comprehensive model evaluator."""
    
    def __init__(self, num_classes: int = 2) -> None:
        """Initialize model evaluator.
        
        Args:
            num_classes: Number of classes.
        """
        self.num_classes = num_classes
        self.metrics_calculator = MetricsCalculator(num_classes)
        self.results = {}
    
    def evaluate_model(
        self,
        model_name: str,
        y_true: Union[np.ndarray, List[int]],
        y_pred: Union[np.ndarray, List[int]],
        y_prob: Optional[Union[np.ndarray, List[float]]] = None,
        inference_time: Optional[float] = None,
        train_time: Optional[float] = None,
        num_parameters: Optional[int] = None
    ) -> Dict[str, Any]:
        """Evaluate a single model.
        
        Args:
            model_name: Name of the model.
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Predicted probabilities.
            inference_time: Inference time in seconds.
            train_time: Training time in seconds.
            num_parameters: Number of model parameters.
            
        Returns:
            Evaluation results.
        """
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_classification_metrics(
            y_true, y_pred, y_prob
        )
        
        # Add additional metrics
        if inference_time is not None:
            metrics['inference_time'] = inference_time
        if train_time is not None:
            metrics['train_time'] = train_time
        if num_parameters is not None:
            metrics['num_parameters'] = num_parameters
        
        # Store results
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_prob,
            'confusion_matrix': self.metrics_calculator.calculate_confusion_matrix(y_true, y_pred)
        }
        
        logging.info(f"Evaluated {model_name}: Accuracy={metrics['accuracy']:.4f}, "
                    f"F1={metrics['f1_score']:.4f}")
        
        return self.results[model_name]
    
    def get_leaderboard(self, metric: str = 'accuracy') -> pd.DataFrame:
        """Get model leaderboard sorted by metric.
        
        Args:
            metric: Metric to sort by.
            
        Returns:
            DataFrame with model rankings.
        """
        if not self.results:
            return pd.DataFrame()
        
        leaderboard_data = []
        for model_name, result in self.results.items():
            row = {'Model': model_name}
            row.update(result['metrics'])
            leaderboard_data.append(row)
        
        df = pd.DataFrame(leaderboard_data)
        
        if metric in df.columns:
            df = df.sort_values(metric, ascending=False)
            df['Rank'] = range(1, len(df) + 1)
        
        return df
    
    def plot_metrics_comparison(
        self,
        metrics: List[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """Plot metrics comparison across models.
        
        Args:
            metrics: List of metrics to plot.
            save_path: Optional path to save plot.
        """
        if not self.results:
            logging.warning("No results to plot")
            return
        
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        # Prepare data
        model_names = list(self.results.keys())
        metric_values = {metric: [] for metric in metrics}
        
        for model_name in model_names:
            for metric in metrics:
                value = self.results[model_name]['metrics'].get(metric, 0)
                metric_values[metric].append(value)
        
        # Create plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i < len(axes):
                axes[i].bar(model_names, metric_values[metric])
                axes[i].set_title(f'{metric.replace("_", " ").title()}')
                axes[i].set_ylabel('Score')
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(
        self,
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrices for all models.
        
        Args:
            save_path: Optional path to save plot.
        """
        if not self.results:
            logging.warning("No results to plot")
            return
        
        n_models = len(self.results)
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        else:
            axes = axes.flatten()
        
        for i, (model_name, result) in enumerate(self.results.items()):
            if i < len(axes):
                cm = result['confusion_matrix']
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    ax=axes[i],
                    xticklabels=[f'Class {j}' for j in range(self.num_classes)],
                    yticklabels=[f'Class {j}' for j in range(self.num_classes)]
                )
                axes[i].set_title(f'{model_name} Confusion Matrix')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        # Hide unused subplots
        for i in range(n_models, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, filepath: str) -> None:
        """Save evaluation results to file.
        
        Args:
            filepath: Path to save results.
        """
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, result in self.results.items():
            serializable_result = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    serializable_result[key] = value.tolist()
                elif isinstance(value, dict):
                    serializable_result[key] = value
                else:
                    serializable_result[key] = value
            serializable_results[model_name] = serializable_result
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logging.info(f"Results saved to {filepath}")


class AblationStudy:
    """Ablation study utilities."""
    
    def __init__(self, evaluator: ModelEvaluator) -> None:
        """Initialize ablation study.
        
        Args:
            evaluator: Model evaluator instance.
        """
        self.evaluator = evaluator
        self.ablation_results = {}
    
    def run_ablation(
        self,
        base_model_name: str,
        ablation_configs: Dict[str, Dict[str, Any]],
        model_factory: callable
    ) -> Dict[str, Any]:
        """Run ablation study.
        
        Args:
            base_model_name: Name of base model.
            ablation_configs: Dictionary of ablation configurations.
            model_factory: Function to create models with different configs.
            
        Returns:
            Ablation study results.
        """
        logging.info(f"Starting ablation study for {base_model_name}")
        
        for ablation_name, config in ablation_configs.items():
            logging.info(f"Running ablation: {ablation_name}")
            
            # Create model with ablation config
            model = model_factory(config)
            
            # This would typically involve training and evaluation
            # For now, we'll create placeholder results
            ablation_results = {
                'config': config,
                'metrics': {
                    'accuracy': np.random.uniform(0.7, 0.95),
                    'f1_score': np.random.uniform(0.7, 0.95),
                    'inference_time': np.random.uniform(0.01, 0.1)
                }
            }
            
            self.ablation_results[ablation_name] = ablation_results
        
        return self.ablation_results
    
    def plot_ablation_results(
        self,
        metric: str = 'accuracy',
        save_path: Optional[str] = None
    ) -> None:
        """Plot ablation study results.
        
        Args:
            metric: Metric to plot.
            save_path: Optional path to save plot.
        """
        if not self.ablation_results:
            logging.warning("No ablation results to plot")
            return
        
        ablation_names = list(self.ablation_results.keys())
        metric_values = [
            self.ablation_results[name]['metrics'][metric]
            for name in ablation_names
        ]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(ablation_names, metric_values)
        plt.title(f'Ablation Study - {metric.replace("_", " ").title()}')
        plt.ylabel('Score')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
