"""Training utilities for hybrid deep learning architecture project."""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.core import EarlyStopping, save_checkpoint, load_checkpoint


class Trainer:
    """Main trainer class for hybrid deep learning models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        device: torch.device = torch.device("cpu"),
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_patience: int = 5,
        early_stopping_patience: int = 10,
        checkpoint_dir: str = "checkpoints"
    ) -> None:
        """Initialize trainer.
        
        Args:
            model: PyTorch model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            test_loader: Optional test data loader.
            device: Device to train on.
            learning_rate: Learning rate.
            weight_decay: Weight decay for regularization.
            scheduler_patience: Patience for learning rate scheduler.
            early_stopping_patience: Patience for early stopping.
            checkpoint_dir: Directory to save checkpoints.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=scheduler_patience,
            verbose=True
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            restore_best_weights=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        logging.info(f"Trainer initialized with {self._count_parameters():,} parameters")
    
    def _count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy).
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate_epoch(self) -> Tuple[float, float]:
        """Validate for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy).
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation", leave=False)
            
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * correct / total:.2f}%'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def train(
        self,
        epochs: int = 100,
        save_best: bool = True,
        save_last: bool = True
    ) -> Dict[str, List[float]]:
        """Train the model.
        
        Args:
            epochs: Number of epochs to train.
            save_best: Whether to save best model.
            save_last: Whether to save last model.
            
        Returns:
            Training history.
        """
        logging.info(f"Starting training for {epochs} epochs")
        start_time = time.time()
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Train and validate
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # Log progress
            epoch_time = time.time() - epoch_start
            logging.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% - "
                f"LR: {current_lr:.6f} - Time: {epoch_time:.2f}s"
            )
            
            # Save best model
            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    val_loss,
                    {'val_acc': val_acc, 'train_acc': train_acc},
                    f"{self.checkpoint_dir}/best_model.pth"
                )
            
            # Early stopping
            if self.early_stopping(val_loss, self.model):
                logging.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Save last model
        if save_last:
            save_checkpoint(
                self.model,
                self.optimizer,
                epoch,
                val_loss,
                {'val_acc': val_acc, 'train_acc': train_acc},
                f"{self.checkpoint_dir}/last_model.pth"
            )
        
        total_time = time.time() - start_time
        logging.info(f"Training completed in {total_time:.2f}s")
        
        return self.history
    
    def evaluate(self, data_loader: Optional[DataLoader] = None) -> Dict[str, float]:
        """Evaluate the model.
        
        Args:
            data_loader: Optional data loader (uses test_loader if None).
            
        Returns:
            Dictionary of evaluation metrics.
        """
        if data_loader is None:
            data_loader = self.test_loader
        
        if data_loader is None:
            raise ValueError("No data loader provided for evaluation")
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in tqdm(data_loader, desc="Evaluating"):
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                all_predictions.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        accuracy = 100. * correct / total
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'predictions': all_predictions,
            'targets': all_targets
        }
        
        logging.info(f"Evaluation - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        return metrics
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        epoch, loss, metrics = load_checkpoint(
            self.model, self.optimizer, checkpoint_path, self.device
        )
        logging.info(f"Loaded checkpoint from epoch {epoch} with loss {loss:.4f}")


class ClassicalTrainer:
    """Trainer for classical ML models."""
    
    def __init__(
        self,
        model: Any,
        model_type: str = "logistic"
    ) -> None:
        """Initialize classical trainer.
        
        Args:
            model: Classical ML model.
            model_type: Type of model.
        """
        self.model = model
        self.model_type = model_type
        self.history = {}
    
    def train(self, X_train: torch.Tensor, y_train: torch.Tensor) -> Dict[str, Any]:
        """Train classical model.
        
        Args:
            X_train: Training features.
            y_train: Training labels.
            
        Returns:
            Training history.
        """
        # Convert to numpy
        X_np = X_train.numpy()
        y_np = y_train.numpy()
        
        # Flatten spatial and temporal dimensions
        if X_np.ndim > 2:
            X_np = X_np.reshape(X_np.shape[0], -1)
        
        # Train model
        start_time = time.time()
        self.model.fit(X_np, y_np)
        train_time = time.time() - start_time
        
        self.history = {
            'train_time': train_time,
            'model_type': self.model_type
        }
        
        logging.info(f"Classical {self.model_type} model trained in {train_time:.2f}s")
        
        return self.history
    
    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> Dict[str, float]:
        """Evaluate classical model.
        
        Args:
            X_test: Test features.
            y_test: Test labels.
            
        Returns:
            Evaluation metrics.
        """
        # Convert to numpy
        X_np = X_test.numpy()
        y_np = y_test.numpy()
        
        # Flatten spatial and temporal dimensions
        if X_np.ndim > 2:
            X_np = X_np.reshape(X_np.shape[0], -1)
        
        # Make predictions
        start_time = time.time()
        predictions = self.model.predict(X_np)
        pred_proba = self.model.predict_proba(X_np) if hasattr(self.model, 'predict_proba') else None
        inference_time = time.time() - start_time
        
        # Calculate accuracy
        accuracy = 100.0 * (predictions == y_np).mean()
        
        metrics = {
            'accuracy': accuracy,
            'inference_time': inference_time,
            'predictions': predictions.tolist(),
            'targets': y_np.tolist()
        }
        
        if pred_proba is not None:
            metrics['probabilities'] = pred_proba.tolist()
        
        logging.info(f"Classical {self.model_type} evaluation - Accuracy: {accuracy:.2f}%")
        
        return metrics
