"""Data utilities for hybrid deep learning architecture project."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class SyntheticTimeSeriesDataset(Dataset):
    """Synthetic time series dataset for hybrid architecture testing.
    
    This dataset generates synthetic time series data with spatial and temporal
    patterns suitable for CNN-LSTM hybrid architectures.
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        sequence_length: int = 30,
        spatial_size: Tuple[int, int] = (32, 32),
        num_classes: int = 2,
        noise_level: float = 0.1,
        seed: Optional[int] = None
    ) -> None:
        """Initialize synthetic dataset.
        
        Args:
            num_samples: Number of samples to generate.
            sequence_length: Length of temporal sequences.
            spatial_size: Spatial dimensions (height, width).
            num_classes: Number of output classes.
            noise_level: Amount of noise to add.
            seed: Random seed for reproducibility.
        """
        self.num_samples = num_samples
        self.sequence_length = sequence_length
        self.spatial_size = spatial_size
        self.num_classes = num_classes
        self.noise_level = noise_level
        
        if seed is not None:
            np.random.seed(seed)
        
        self.data, self.labels = self._generate_data()
        
    def _generate_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate synthetic time series data.
        
        Returns:
            Tuple of (data, labels) tensors.
        """
        data = []
        labels = []
        
        for i in range(self.num_samples):
            # Generate spatial patterns
            spatial_pattern = self._generate_spatial_pattern()
            
            # Generate temporal evolution
            temporal_sequence = self._generate_temporal_sequence(spatial_pattern)
            
            # Add noise
            if self.noise_level > 0:
                noise = np.random.normal(0, self.noise_level, temporal_sequence.shape)
                temporal_sequence += noise
            
            data.append(temporal_sequence)
            
            # Generate label based on pattern characteristics
            label = self._generate_label(temporal_sequence)
            labels.append(label)
        
        return torch.stack([torch.tensor(d) for d in data]), torch.tensor(labels, dtype=torch.long)
    
    def _generate_spatial_pattern(self) -> np.ndarray:
        """Generate a spatial pattern.
        
        Returns:
            Spatial pattern array.
        """
        h, w = self.spatial_size
        
        # Create different spatial patterns
        pattern_type = np.random.choice(["circle", "line", "checkerboard", "random"])
        
        if pattern_type == "circle":
            y, x = np.ogrid[:h, :w]
            center_y, center_x = h // 2, w // 2
            radius = min(h, w) // 4
            pattern = ((x - center_x) ** 2 + (y - center_y) ** 2) <= radius ** 2
        elif pattern_type == "line":
            pattern = np.zeros((h, w))
            start_y, end_y = np.random.randint(0, h, 2)
            start_x, end_x = np.random.randint(0, w, 2)
            pattern[start_y:end_y, start_x:end_x] = 1
        elif pattern_type == "checkerboard":
            pattern = np.indices((h, w)).sum(axis=0) % 2
        else:  # random
            pattern = np.random.rand(h, w) > 0.5
        
        return pattern.astype(np.float32)
    
    def _generate_temporal_sequence(self, spatial_pattern: np.ndarray) -> np.ndarray:
        """Generate temporal evolution of spatial pattern.
        
        Args:
            spatial_pattern: Base spatial pattern.
            
        Returns:
            Temporal sequence tensor.
        """
        h, w = spatial_pattern.shape
        sequence = np.zeros((self.sequence_length, h, w))
        
        # Create temporal evolution
        for t in range(self.sequence_length):
            # Apply temporal transformation
            if np.random.random() > 0.5:
                # Translation
                shift_y = np.random.randint(-2, 3)
                shift_x = np.random.randint(-2, 3)
                shifted = np.roll(np.roll(spatial_pattern, shift_y, axis=0), shift_x, axis=1)
                sequence[t] = shifted
            else:
                # Scaling/rotation effect
                scale = 1.0 + 0.1 * np.sin(2 * np.pi * t / self.sequence_length)
                sequence[t] = spatial_pattern * scale
        
        return sequence.astype(np.float32)
    
    def _generate_label(self, temporal_sequence: np.ndarray) -> int:
        """Generate label based on temporal sequence characteristics.
        
        Args:
            temporal_sequence: Input temporal sequence.
            
        Returns:
            Class label.
        """
        # Simple heuristic: classify based on temporal variance
        temporal_var = np.var(temporal_sequence)
        return int(temporal_var > np.median([np.var(self._generate_temporal_sequence(
            self._generate_spatial_pattern()
        )) for _ in range(10)]))
    
    def __len__(self) -> int:
        """Return dataset size."""
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item by index.
        
        Args:
            idx: Item index.
            
        Returns:
            Tuple of (data, label).
        """
        return self.data[idx], self.labels[idx]


class ImageSequenceDataset(Dataset):
    """Dataset for image sequences (e.g., video frames)."""
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        sequence_length: int = 10,
        transform: Optional[Any] = None
    ) -> None:
        """Initialize image sequence dataset.
        
        Args:
            image_paths: List of image file paths.
            labels: Corresponding labels.
            sequence_length: Number of frames per sequence.
            transform: Optional image transformations.
        """
        self.image_paths = image_paths
        self.labels = labels
        self.sequence_length = sequence_length
        self.transform = transform
        
        # Group images by sequences
        self.sequences = self._create_sequences()
    
    def _create_sequences(self) -> List[List[str]]:
        """Create sequences from image paths."""
        sequences = []
        for i in range(0, len(self.image_paths) - self.sequence_length + 1, self.sequence_length):
            sequence = self.image_paths[i:i + self.sequence_length]
            sequences.append(sequence)
        return sequences
    
    def __len__(self) -> int:
        """Return number of sequences."""
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get sequence by index."""
        sequence_paths = self.sequences[idx]
        label = self.labels[idx * self.sequence_length]
        
        # Load and transform images
        images = []
        for path in sequence_paths:
            # This would load actual images in a real implementation
            # For now, return random tensors
            image = torch.randn(3, 224, 224)  # Placeholder
            if self.transform:
                image = self.transform(image)
            images.append(image)
        
        return torch.stack(images), label


def create_data_loaders(
    dataset: Dataset,
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test data loaders.
    
    Args:
        dataset: PyTorch dataset.
        batch_size: Batch size.
        train_ratio: Ratio of data for training.
        val_ratio: Ratio of data for validation.
        num_workers: Number of worker processes.
        pin_memory: Whether to pin memory.
        seed: Random seed for splitting.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    logging.info(f"Created data loaders - Train: {len(train_dataset)}, "
                f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def normalize_data(
    data: torch.Tensor,
    method: str = "standard",
    fit_data: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Optional[Any]]:
    """Normalize data using specified method.
    
    Args:
        data: Input data tensor.
        method: Normalization method ("standard", "minmax", "robust").
        fit_data: Data to fit normalizer on (if None, uses input data).
        
    Returns:
        Tuple of (normalized_data, fitted_normalizer).
    """
    if fit_data is None:
        fit_data = data
    
    if method == "standard":
        scaler = StandardScaler()
        # Reshape for sklearn
        original_shape = data.shape
        data_flat = data.view(-1, data.shape[-1])
        fit_flat = fit_data.view(-1, fit_data.shape[-1])
        
        scaler.fit(fit_flat)
        normalized_flat = scaler.transform(data_flat)
        normalized_data = torch.tensor(normalized_flat).view(original_shape)
        
    elif method == "minmax":
        # Min-max normalization
        data_min = fit_data.min()
        data_max = fit_data.max()
        normalized_data = (data - data_min) / (data_max - data_min)
        scaler = None
        
    else:  # robust
        # Robust normalization using median and IQR
        median = torch.median(fit_data)
        q75, q25 = torch.quantile(fit_data, 0.75), torch.quantile(fit_data, 0.25)
        iqr = q75 - q25
        normalized_data = (data - median) / iqr
        scaler = None
    
    return normalized_data, scaler
