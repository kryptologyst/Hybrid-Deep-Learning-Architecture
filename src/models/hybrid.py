"""Advanced hybrid models for deep learning architecture project."""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention


class CNNLSTMHybrid(nn.Module):
    """CNN-LSTM hybrid architecture for spatial-temporal learning."""
    
    def __init__(
        self,
        input_channels: int = 1,
        sequence_length: int = 30,
        spatial_size: Tuple[int, int] = (32, 32),
        cnn_filters: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3
    ) -> None:
        """Initialize CNN-LSTM hybrid.
        
        Args:
            input_channels: Number of input channels.
            sequence_length: Length of temporal sequences.
            spatial_size: Spatial dimensions (height, width).
            cnn_filters: Number of CNN filters.
            lstm_hidden: LSTM hidden size.
            lstm_layers: Number of LSTM layers.
            num_classes: Number of output classes.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.sequence_length = sequence_length
        self.spatial_size = spatial_size
        
        # CNN feature extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, cnn_filters // 2, 3, padding=1),
            nn.BatchNorm2d(cnn_filters // 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(cnn_filters // 2, cnn_filters, 3, padding=1),
            nn.BatchNorm2d(cnn_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(cnn_filters, cnn_filters, 3, padding=1),
            nn.BatchNorm2d(cnn_filters),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Calculate CNN output size
        cnn_output_size = cnn_filters * 4 * 4
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=cnn_output_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden * 2,  # Bidirectional
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels, height, width).
            
        Returns:
            Output logits.
        """
        batch_size, seq_len, channels, height, width = x.shape
        
        # Reshape for CNN processing
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # Extract spatial features with CNN
        cnn_features = self.cnn(x)  # (batch_size * seq_len, cnn_filters, 4, 4)
        
        # Flatten CNN features
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        # Process temporal patterns with LSTM
        lstm_out, _ = self.lstm(cnn_features)  # (batch_size, seq_len, lstm_hidden * 2)
        
        # Apply attention mechanism
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling
        pooled = attn_out.mean(dim=1)  # (batch_size, lstm_hidden * 2)
        
        # Final classification
        output = self.classifier(pooled)
        
        return output


class CNNTransformerHybrid(nn.Module):
    """CNN-Transformer hybrid architecture."""
    
    def __init__(
        self,
        input_channels: int = 1,
        sequence_length: int = 30,
        spatial_size: Tuple[int, int] = (32, 32),
        cnn_filters: int = 64,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        num_classes: int = 2,
        dropout: float = 0.1
    ) -> None:
        """Initialize CNN-Transformer hybrid.
        
        Args:
            input_channels: Number of input channels.
            sequence_length: Length of temporal sequences.
            spatial_size: Spatial dimensions (height, width).
            cnn_filters: Number of CNN filters.
            d_model: Transformer model dimension.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.
            num_classes: Number of output classes.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.sequence_length = sequence_length
        self.spatial_size = spatial_size
        
        # CNN feature extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, cnn_filters // 2, 3, padding=1),
            nn.BatchNorm2d(cnn_filters // 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(cnn_filters // 2, cnn_filters, 3, padding=1),
            nn.BatchNorm2d(cnn_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(cnn_filters, cnn_filters, 3, padding=1),
            nn.BatchNorm2d(cnn_filters),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Calculate CNN output size
        cnn_output_size = cnn_filters * 4 * 4
        
        # Project CNN features to transformer dimension
        self.input_projection = nn.Linear(cnn_output_size, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Cross-attention for spatial-temporal fusion
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels, height, width).
            
        Returns:
            Output logits.
        """
        batch_size, seq_len, channels, height, width = x.shape
        
        # Reshape for CNN processing
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # Extract spatial features with CNN
        cnn_features = self.cnn(x)  # (batch_size * seq_len, cnn_filters, 4, 4)
        
        # Flatten and reshape
        cnn_features = cnn_features.view(batch_size, seq_len, -1)
        
        # Project to transformer dimension
        transformer_input = self.input_projection(cnn_features)
        
        # Add positional encoding
        seq_len = transformer_input.size(1)
        transformer_input = transformer_input + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # Apply transformer
        transformer_out = self.transformer(transformer_input)
        
        # Cross-attention for temporal-spatial fusion
        attn_out, _ = self.cross_attention(
            transformer_out, transformer_out, transformer_out
        )
        
        # Global average pooling
        pooled = attn_out.mean(dim=1)  # (batch_size, d_model)
        
        # Final classification
        output = self.classifier(pooled)
        
        return output


class MultiScaleHybrid(nn.Module):
    """Multi-scale hybrid architecture with multiple CNN branches."""
    
    def __init__(
        self,
        input_channels: int = 1,
        sequence_length: int = 30,
        spatial_size: Tuple[int, int] = (32, 32),
        num_classes: int = 2,
        dropout: float = 0.3
    ) -> None:
        """Initialize multi-scale hybrid.
        
        Args:
            input_channels: Number of input channels.
            sequence_length: Length of temporal sequences.
            spatial_size: Spatial dimensions (height, width).
            num_classes: Number of output classes.
            dropout: Dropout rate.
        """
        super().__init__()
        
        self.sequence_length = sequence_length
        
        # Multi-scale CNN branches
        self.branch1 = self._create_cnn_branch(input_channels, 32, 2)  # Fine details
        self.branch2 = self._create_cnn_branch(input_channels, 64, 3)  # Medium features
        self.branch3 = self._create_cnn_branch(input_channels, 128, 4)  # Coarse features
        
        # Feature fusion
        total_features = 32 * 8 * 8 + 64 * 4 * 4 + 128 * 2 * 2
        self.fusion = nn.Sequential(
            nn.Linear(total_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Temporal modeling with LSTM
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
    def _create_cnn_branch(self, in_channels: int, out_channels: int, num_layers: int) -> nn.Module:
        """Create a CNN branch with specified parameters."""
        layers = []
        
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2) if i < num_layers - 1 else nn.AdaptiveAvgPool2d((8, 8))
            ])
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        batch_size, seq_len, channels, height, width = x.shape
        
        # Reshape for CNN processing
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # Extract multi-scale features
        feat1 = self.branch1(x)  # Fine features
        feat2 = self.branch2(x)  # Medium features
        feat3 = self.branch3(x)  # Coarse features
        
        # Flatten and concatenate
        feat1 = feat1.view(batch_size, seq_len, -1)
        feat2 = feat2.view(batch_size, seq_len, -1)
        feat3 = feat3.view(batch_size, seq_len, -1)
        
        # Concatenate multi-scale features
        combined_features = torch.cat([feat1, feat2, feat3], dim=-1)
        
        # Feature fusion
        fused_features = self.fusion(combined_features)
        
        # Temporal modeling
        lstm_out, _ = self.lstm(fused_features)
        
        # Use last hidden state
        final_features = lstm_out[:, -1, :]  # (batch_size, 256 * 2)
        
        # Final classification
        output = self.classifier(final_features)
        
        return output


class AttentionFusionHybrid(nn.Module):
    """Hybrid architecture with attention-based fusion."""
    
    def __init__(
        self,
        input_channels: int = 1,
        sequence_length: int = 30,
        spatial_size: Tuple[int, int] = (32, 32),
        num_classes: int = 2,
        dropout: float = 0.3
    ) -> None:
        """Initialize attention fusion hybrid."""
        super().__init__()
        
        self.sequence_length = sequence_length
        
        # Spatial feature extractor (CNN)
        self.spatial_extractor = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Temporal feature extractor (LSTM)
        spatial_feature_size = 256 * 4 * 4
        self.temporal_extractor = nn.LSTM(
            input_size=spatial_feature_size,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # Attention-based fusion
        self.spatial_attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=256 * 2,  # Bidirectional LSTM
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Cross-modal attention
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 + 256 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        batch_size, seq_len, channels, height, width = x.shape
        
        # Extract spatial features
        spatial_features = []
        for t in range(seq_len):
            frame = x[:, t, :, :, :]  # (batch_size, channels, height, width)
            spatial_feat = self.spatial_extractor(frame)  # (batch_size, 256, 4, 4)
            spatial_feat = spatial_feat.view(batch_size, -1)  # (batch_size, 256*4*4)
            spatial_features.append(spatial_feat)
        
        spatial_features = torch.stack(spatial_features, dim=1)  # (batch_size, seq_len, 256*4*4)
        
        # Extract temporal features
        temporal_features, _ = self.temporal_extractor(spatial_features)
        
        # Apply attention mechanisms
        spatial_attn, _ = self.spatial_attention(spatial_features, spatial_features, spatial_features)
        temporal_attn, _ = self.temporal_attention(temporal_features, temporal_features, temporal_features)
        
        # Cross-modal attention
        cross_attn, _ = self.cross_modal_attention(spatial_attn, temporal_attn, temporal_attn)
        
        # Global pooling
        spatial_pooled = spatial_attn.mean(dim=1)  # (batch_size, 256*4*4)
        temporal_pooled = temporal_attn.mean(dim=1)  # (batch_size, 256*2)
        
        # Project spatial features to match temporal dimension
        spatial_projected = spatial_pooled.view(batch_size, 256, -1).mean(dim=-1)  # (batch_size, 256)
        
        # Concatenate features
        combined_features = torch.cat([spatial_projected, temporal_pooled], dim=-1)
        
        # Final classification
        output = self.classifier(combined_features)
        
        return output


def create_hybrid_models(
    input_shape: Tuple[int, ...],
    num_classes: int = 2,
    device: torch.device = torch.device("cpu")
) -> Dict[str, nn.Module]:
    """Create a collection of hybrid models.
    
    Args:
        input_shape: Input tensor shape.
        num_classes: Number of output classes.
        device: Device to create models on.
        
    Returns:
        Dictionary of hybrid models.
    """
    models = {}
    
    # Determine input parameters
    if len(input_shape) == 5:  # (time, channels, height, width)
        input_channels = input_shape[1]
        sequence_length = input_shape[0]
        spatial_size = (input_shape[2], input_shape[3])
    else:
        input_channels = 1
        sequence_length = 30
        spatial_size = (32, 32)
    
    # CNN-LSTM Hybrid
    models["cnn_lstm"] = CNNLSTMHybrid(
        input_channels=input_channels,
        sequence_length=sequence_length,
        spatial_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # CNN-Transformer Hybrid
    models["cnn_transformer"] = CNNTransformerHybrid(
        input_channels=input_channels,
        sequence_length=sequence_length,
        spatial_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # Multi-scale Hybrid
    models["multiscale"] = MultiScaleHybrid(
        input_channels=input_channels,
        sequence_length=sequence_length,
        spatial_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # Attention Fusion Hybrid
    models["attention_fusion"] = AttentionFusionHybrid(
        input_channels=input_channels,
        sequence_length=sequence_length,
        spatial_size=spatial_size,
        num_classes=num_classes
    ).to(device)
    
    # Log model parameters
    for name, model in models.items():
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"{name.upper()} hybrid: {param_count:,} parameters")
    
    return models
