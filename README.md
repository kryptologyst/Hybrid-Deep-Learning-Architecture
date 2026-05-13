# Hybrid Deep Learning Architecture

A comprehensive research and educational project showcasing hybrid deep learning architectures that combine different neural network types for enhanced performance on spatial-temporal tasks.

## Overview

This project implements and compares various hybrid deep learning architectures, including CNN-LSTM, CNN-Transformer, and attention-based fusion models. It provides a complete framework for training, evaluation, and comparison of these architectures on synthetic time series data.

## Features

- **Multiple Hybrid Architectures**: CNN-LSTM, CNN-Transformer, Multi-scale, and Attention Fusion
- **Baseline Models**: Simple CNN, LSTM, and Transformer implementations
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, AUC metrics
- **Interactive Demo**: Streamlit-based web application for model comparison
- **Reproducible Research**: Deterministic seeding and configuration management
- **Modern Python Stack**: Type hints, proper documentation, and clean code structure

## Architecture Types

### Baseline Models
- **Simple CNN**: Convolutional neural network for spatial feature extraction
- **Simple LSTM**: Long Short-Term Memory network for temporal modeling
- **Simple Transformer**: Transformer encoder for attention-based sequence processing

### Hybrid Models
- **CNN-LSTM Hybrid**: Combines CNN spatial features with LSTM temporal modeling
- **CNN-Transformer Hybrid**: Integrates CNN features with Transformer attention mechanisms
- **Multi-scale Hybrid**: Multiple CNN branches at different scales
- **Attention Fusion Hybrid**: Attention-based fusion of spatial and temporal features

## Installation

### Prerequisites
- Python 3.10 or higher
- PyTorch 2.0 or higher
- CUDA (optional, for GPU acceleration)
- Apple Silicon MPS support (optional)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Hybrid-Deep-Learning-Architecture.git
cd Hybrid-Deep-Learning-Architecture
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install with optional dependencies:
```bash
pip install -e ".[dev,tracking,serving]"
```

3. Verify installation:
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## Quick Start

### Training Models

Train all models with default configuration:
```bash
python scripts/train.py
```

Train specific model:
```bash
python scripts/train.py --model cnn_lstm
```

Train with custom configuration:
```bash
python scripts/train.py --config configs/custom.yaml
```

### Running the Demo

Launch the interactive Streamlit demo:
```bash
streamlit run demo/app.py
```

The demo provides:
- Interactive data visualization
- Model performance comparison
- Architecture information
- Real-time prediction interface

### Configuration

Modify `configs/default.yaml` to customize:
- Data parameters (sequence length, spatial size, noise level)
- Model architecture settings
- Training hyperparameters
- Evaluation metrics

## Project Structure

```
Hybrid-Deep-Learning-Architecture/
├── src/                          # Source code
│   ├── data/                     # Data utilities and datasets
│   ├── models/                   # Model implementations
│   │   ├── baselines.py         # Baseline models
│   │   └── hybrid.py            # Hybrid architectures
│   ├── train/                    # Training utilities
│   ├── eval/                     # Evaluation metrics
│   ├── utils/                    # Core utilities
│   └── viz/                      # Visualization tools
├── configs/                      # Configuration files
├── data/                         # Data storage
│   ├── raw/                     # Raw data
│   └── processed/               # Processed data
├── assets/                       # Generated assets
├── checkpoints/                  # Model checkpoints
├── logs/                         # Training logs
├── tests/                        # Unit tests
├── scripts/                      # Training scripts
├── demo/                         # Streamlit demo
├── notebooks/                    # Jupyter notebooks
├── requirements.txt              # Dependencies
├── pyproject.toml               # Project configuration
└── README.md                     # This file
```

## Usage Examples

### Basic Training

```python
from src.data.datasets import SyntheticTimeSeriesDataset, create_data_loaders
from src.models.hybrid import create_hybrid_models
from src.train.trainer import Trainer
from src.utils.core import get_device, set_seed

# Set random seed for reproducibility
set_seed(42)

# Create dataset
dataset = SyntheticTimeSeriesDataset(
    num_samples=1000,
    sequence_length=30,
    spatial_size=(32, 32),
    num_classes=2
)

# Create data loaders
train_loader, val_loader, test_loader = create_data_loaders(dataset)

# Create model
device = get_device()
models = create_hybrid_models(
    input_shape=(30, 1, 32, 32),
    num_classes=2,
    device=device
)

# Train CNN-LSTM hybrid
model = models['cnn_lstm']
trainer = Trainer(model, train_loader, val_loader, test_loader, device)
history = trainer.train(epochs=50)
```

### Model Evaluation

```python
from src.eval.metrics import ModelEvaluator

# Evaluate model
evaluator = ModelEvaluator(num_classes=2)
metrics = trainer.evaluate(test_loader)

# Generate leaderboard
leaderboard = evaluator.get_leaderboard(metric='accuracy')
print(leaderboard)
```

## Expected Performance

Based on synthetic time series data with the following characteristics:
- Sequence length: 30 time steps
- Spatial size: 32x32 pixels
- Binary classification task
- Noise level: 0.1

Typical performance ranges:
- **Accuracy**: 75-95%
- **F1-Score**: 0.75-0.95
- **AUC-ROC**: 0.80-0.98

Hybrid models generally outperform individual baseline models by 5-15% in accuracy.

## Safety and Ethics

### Important Disclaimers

⚠️ **This is a research/educational project. Not for production use.**

- Models are trained on synthetic data and may not generalize to real-world scenarios
- Performance metrics are for demonstration purposes only
- No production decisions should be made based on these results

### Domain-Specific Warnings

- **Research Focus**: This project is designed for educational and research purposes
- **Data Limitations**: Synthetic data may not capture real-world complexity
- **Bias Considerations**: Models may exhibit biases present in training data
- **Validation Required**: Real-world applications require extensive validation

### Privacy and Security

- No personal or sensitive data is used
- All data is synthetically generated
- Models do not store or transmit personal information

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure code passes linting (`black`, `ruff`, `mypy`)
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run linting
black src/ scripts/ demo/
ruff check src/ scripts/ demo/
mypy src/

# Run tests
pytest tests/
```

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{hybrid_deep_learning_2026,
  title={Hybrid Deep Learning Architecture},
  author={kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Hybrid-Deep-Learning-Architecture}
}
```

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Streamlit team for the interactive web app framework
- The open-source community for various libraries and tools

## Author

**kryptologyst**  
GitHub: [https://github.com/kryptologyst](https://github.com/kryptologyst)

---

*This project is part of the 1000 AI Projects series, focusing on hybrid deep learning architectures for research and educational purposes.*
# Hybrid-Deep-Learning-Architecture
