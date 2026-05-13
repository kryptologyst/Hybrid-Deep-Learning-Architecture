"""Test suite for hybrid deep learning architecture project."""

import pytest
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data.datasets import SyntheticTimeSeriesDataset, create_data_loaders
from src.models.baselines import SimpleCNN, SimpleLSTM, SimpleTransformer
from src.models.hybrid import CNNLSTMHybrid, CNNTransformerHybrid
from src.utils.core import set_seed, get_device, count_parameters
from src.eval.metrics import MetricsCalculator, ModelEvaluator


class TestDataUtils:
    """Test data utilities."""
    
    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset creation."""
        dataset = SyntheticTimeSeriesDataset(
            num_samples=100,
            sequence_length=10,
            spatial_size=(16, 16),
            num_classes=2,
            seed=42
        )
        
        assert len(dataset) == 100
        assert dataset.data.shape == (100, 10, 16, 16)
        assert dataset.labels.shape == (100,)
        assert dataset.labels.dtype == torch.long
    
    def test_data_loaders(self):
        """Test data loader creation."""
        dataset = SyntheticTimeSeriesDataset(num_samples=100, seed=42)
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset, batch_size=16, train_ratio=0.7, val_ratio=0.15
        )
        
        assert len(train_loader.dataset) == 70
        assert len(val_loader.dataset) == 15
        assert len(test_loader.dataset) == 15
        
        # Test batch iteration
        for batch_data, batch_labels in train_loader:
            assert batch_data.shape[0] <= 16
            assert batch_labels.shape[0] <= 16
            break


class TestBaselineModels:
    """Test baseline models."""
    
    def test_simple_cnn(self):
        """Test SimpleCNN model."""
        model = SimpleCNN(input_channels=1, num_classes=2)
        
        # Test forward pass
        x = torch.randn(2, 1, 32, 32)
        output = model(x)
        
        assert output.shape == (2, 2)
        assert not torch.isnan(output).any()
    
    def test_simple_lstm(self):
        """Test SimpleLSTM model."""
        model = SimpleLSTM(input_size=1024, num_classes=2)
        
        # Test forward pass
        x = torch.randn(2, 10, 1024)
        output = model(x)
        
        assert output.shape == (2, 2)
        assert not torch.isnan(output).any()
    
    def test_simple_transformer(self):
        """Test SimpleTransformer model."""
        model = SimpleTransformer(input_size=1024, num_classes=2)
        
        # Test forward pass
        x = torch.randn(2, 10, 1024)
        output = model(x)
        
        assert output.shape == (2, 2)
        assert not torch.isnan(output).any()


class TestHybridModels:
    """Test hybrid models."""
    
    def test_cnn_lstm_hybrid(self):
        """Test CNNLSTMHybrid model."""
        model = CNNLSTMHybrid(
            input_channels=1,
            sequence_length=10,
            spatial_size=(32, 32),
            num_classes=2
        )
        
        # Test forward pass
        x = torch.randn(2, 10, 1, 32, 32)
        output = model(x)
        
        assert output.shape == (2, 2)
        assert not torch.isnan(output).any()
    
    def test_cnn_transformer_hybrid(self):
        """Test CNNTransformerHybrid model."""
        model = CNNTransformerHybrid(
            input_channels=1,
            sequence_length=10,
            spatial_size=(32, 32),
            num_classes=2
        )
        
        # Test forward pass
        x = torch.randn(2, 10, 1, 32, 32)
        output = model(x)
        
        assert output.shape == (2, 2)
        assert not torch.isnan(output).any()


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_metrics_calculator(self):
        """Test MetricsCalculator."""
        calculator = MetricsCalculator(num_classes=2)
        
        y_true = [0, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 0, 1]
        y_prob = [[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]
        
        metrics = calculator.calculate_classification_metrics(y_true, y_pred, y_prob)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'auc_roc' in metrics
        
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1_score'] <= 1
        assert 0 <= metrics['auc_roc'] <= 1
    
    def test_model_evaluator(self):
        """Test ModelEvaluator."""
        evaluator = ModelEvaluator(num_classes=2)
        
        y_true = [0, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 0, 1]
        y_prob = [[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]
        
        result = evaluator.evaluate_model(
            model_name="test_model",
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob
        )
        
        assert "test_model" in evaluator.results
        assert 'metrics' in result
        assert 'predictions' in result
        assert 'confusion_matrix' in result


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Generate some random numbers
        torch_rand1 = torch.randn(5)
        np_rand1 = np.random.randn(5)
        
        set_seed(42)
        
        # Generate again with same seed
        torch_rand2 = torch.randn(5)
        np_rand2 = np.random.randn(5)
        
        # Should be the same
        assert torch.allclose(torch_rand1, torch_rand2)
        assert np.allclose(np_rand1, np_rand2)
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = SimpleCNN(input_channels=1, num_classes=2)
        param_count = count_parameters(model)
        
        assert isinstance(param_count, int)
        assert param_count > 0


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training pipeline."""
        set_seed(42)
        
        # Create dataset
        dataset = SyntheticTimeSeriesDataset(
            num_samples=50,
            sequence_length=10,
            spatial_size=(16, 16),
            seed=42
        )
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset, batch_size=8, train_ratio=0.6, val_ratio=0.2
        )
        
        # Create model
        device = get_device()
        model = SimpleCNN(input_channels=1, num_classes=2).to(device)
        
        # Test forward pass
        for batch_data, batch_labels in train_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            
            # Handle sequence input (take mean across time)
            if batch_data.dim() == 5:
                batch_data = batch_data.mean(dim=1)
            
            output = model(batch_data)
            
            assert output.shape == (batch_data.shape[0], 2)
            assert not torch.isnan(output).any()
            break


if __name__ == "__main__":
    pytest.main([__file__])
