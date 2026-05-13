"""Baseline models for hybrid deep learning architecture project."""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np


class SimpleCNN(nn.Module):
    """Simple CNN baseline for spatial feature extraction."""
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        hidden_dim: int = 64
    ) -> None:
        """Initialize simple CNN.
        
        Args:
            input_channels: Number of input channels.
            num_classes: Number of output classes.
            hidden_dim: Hidden dimension size.
        """
        super().__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Calculate flattened size
        self.flattened_size = hidden_dim * 4 * 4  # Assuming 32x32 input
        
        self.fc1 = nn.Linear(self.flattened_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width).
            
        Returns:
            Output logits.
        """
        # Handle sequence input by taking mean across time dimension
        if x.dim() == 5:  # (batch, time, channels, height, width)
            x = x.mean(dim=1)  # Average pooling across time
        
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        
        return x


class SimpleLSTM(nn.Module):
    """Simple LSTM baseline for temporal sequence modeling."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3
    ) -> None:
        """Initialize simple LSTM.
        
        Args:
            input_size: Input feature size.
            hidden_size: LSTM hidden size.
            num_layers: Number of LSTM layers.
            num_classes: Number of output classes.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).
            
        Returns:
            Output logits.
        """
        # Handle spatial input by flattening
        if x.dim() == 5:  # (batch, time, channels, height, width)
            batch_size, seq_len, channels, height, width = x.shape
            x = x.view(batch_size, seq_len, -1)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state
        last_hidden = hidden[-1]  # (batch_size, hidden_size)
        
        # Apply dropout and final classification
        output = self.dropout(last_hidden)
        output = self.fc(output)
        
        return output


class SimpleTransformer(nn.Module):
    """Simple Transformer baseline for sequence modeling."""
    
    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 8,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.1
    ) -> None:
        """Initialize simple Transformer.
        
        Args:
            input_size: Input feature size.
            d_model: Model dimension.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.
            num_classes: Number of output classes.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))  # Max sequence length
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size).
            
        Returns:
            Output logits.
        """
        # Handle spatial input by flattening
        if x.dim() == 5:  # (batch, time, channels, height, width)
            batch_size, seq_len, channels, height, width = x.shape
            x = x.view(batch_size, seq_len, -1)
        
        seq_len = x.size(1)
        
        # Project input to model dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # Apply transformer
        x = self.transformer(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        
        # Final classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


class ClassicalBaseline:
    """Wrapper for classical ML baselines."""
    
    def __init__(self, model_type: str = "logistic", **kwargs) -> None:
        """Initialize classical baseline.
        
        Args:
            model_type: Type of model ("logistic", "random_forest").
            **kwargs: Additional model parameters.
        """
        self.model_type = model_type
        
        if model_type == "logistic":
            self.model = LogisticRegression(**kwargs)
        elif model_type == "random_forest":
            self.model = RandomForestClassifier(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the model.
        
        Args:
            X: Training features.
            y: Training labels.
        """
        # Flatten spatial and temporal dimensions
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        
        self.model.fit(X, y)
        logging.info(f"Fitted {self.model_type} model")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Input features.
            
        Returns:
            Predictions.
        """
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Input features.
            
        Returns:
            Class probabilities.
        """
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        
        return self.model.predict_proba(X)


class BaselineEnsemble(nn.Module):
    """Ensemble of baseline models."""
    
    def __init__(
        self,
        models: list,
        weights: Optional[list] = None,
        fusion_method: str = "weighted"
    ) -> None:
        """Initialize ensemble.
        
        Args:
            models: List of models to ensemble.
            weights: Optional weights for each model.
            fusion_method: Fusion method ("weighted", "average", "max").
        """
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.fusion_method = fusion_method
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            self.weights = weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor.
            
        Returns:
            Ensemble predictions.
        """
        predictions = []
        
        for model in self.models:
            pred = model(x)
            predictions.append(pred)
        
        if self.fusion_method == "weighted":
            # Weighted average
            weighted_pred = sum(w * pred for w, pred in zip(self.weights, predictions))
            return weighted_pred
        
        elif self.fusion_method == "average":
            # Simple average
            return torch.stack(predictions).mean(dim=0)
        
        elif self.fusion_method == "max":
            # Max pooling
            return torch.stack(predictions).max(dim=0)[0]
        
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")


def create_baseline_models(
    input_shape: Tuple[int, ...],
    num_classes: int = 2,
    device: torch.device = torch.device("cpu")
) -> Dict[str, nn.Module]:
    """Create a collection of baseline models.
    
    Args:
        input_shape: Input tensor shape.
        num_classes: Number of output classes.
        device: Device to create models on.
        
    Returns:
        Dictionary of baseline models.
    """
    models = {}
    
    # Determine input parameters
    if len(input_shape) == 4:  # (channels, height, width)
        input_channels = input_shape[0]
        spatial_size = input_shape[1] * input_shape[2]
    elif len(input_shape) == 5:  # (time, channels, height, width)
        input_channels = input_shape[1]
        spatial_size = input_shape[2] * input_shape[3]
    else:
        input_channels = 1
        spatial_size = input_shape[-1] if len(input_shape) > 1 else 1
    
    # Simple CNN
    models["cnn"] = SimpleCNN(
        input_channels=input_channels,
        num_classes=num_classes
    ).to(device)
    
    # Simple LSTM
    models["lstm"] = SimpleLSTM(
        input_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # Simple Transformer
    models["transformer"] = SimpleTransformer(
        input_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # Log model parameters
    for name, model in models.items():
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"{name.upper()} baseline: {param_count:,} parameters")
    
    return models
