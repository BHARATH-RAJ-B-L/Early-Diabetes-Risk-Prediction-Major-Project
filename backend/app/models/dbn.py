"""
Deep Belief Network (DBN) with Attention Mechanism.
Implements stacked RBM pretraining and fine-tuning with backpropagation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict
from .rbm import RBM


class AttentionLayer(nn.Module):
    """
    Feature-level attention mechanism for interpretable feature importance.
    """
    
    def __init__(self, input_dim: int, attention_dim: int = 64):
        """
        Args:
            input_dim: Number of input features
            attention_dim: Dimension of attention hidden layer
        """
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, input_dim),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention to input features.
        
        Args:
            x: Input features [batch_size, input_dim]
            
        Returns:
            attended_features: Weighted features [batch_size, input_dim]
            attention_weights: Attention scores [batch_size, input_dim]
        """
        attention_weights = self.attention(x)
        attended_features = x * attention_weights
        return attended_features, attention_weights


class DBN(nn.Module):
    """
    Deep Belief Network with attention mechanism and RBM pretraining.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: List[int],
        attention_dim: int = 64,
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        """
        Args:
            input_dim: Number of input features
            hidden_sizes: List of hidden layer sizes
            attention_dim: Dimension for attention mechanism
            dropout: Dropout probability
            use_batch_norm: Use batch normalization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.attention_dim = attention_dim
        
        # Attention layer
        self.attention = AttentionLayer(input_dim, attention_dim)
        
        # Build feedforward layers
        layers = []
        prev_size = input_dim
        
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # Store RBM layers for pretraining
        self.rbm_layers: List[RBM] = []
        
    def initialize_from_rbms(self, rbm_layers: List[RBM]):
        """
        Initialize network weights from pretrained RBM layers.
        
        Args:
            rbm_layers: List of pretrained RBM models
        """
        self.rbm_layers = rbm_layers
        
        # Copy weights from RBMs to feedforward network
        linear_idx = 0
        for i, module in enumerate(self.network.modules()):
            if isinstance(module, nn.Linear) and linear_idx < len(rbm_layers):
                rbm = rbm_layers[linear_idx]
                with torch.no_grad():
                    module.weight.copy_(rbm.W.t())
                    module.bias.copy_(rbm.h_bias)
                linear_idx += 1
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through DBN.
        
        Args:
            x: Input features [batch_size, input_dim]
            return_attention: Whether to return attention weights
            
        Returns:
            output: Predictions [batch_size, 1]
            info: Dictionary with attention weights and intermediate activations
        """
        # Apply attention
        attended_x, attention_weights = self.attention(x)
        
        # Forward through network
        output = self.network(attended_x)
        
        info = {
            'attention_weights': attention_weights
        }
        
        if return_attention:
            return output, info
        else:
            return output
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make binary predictions.
        
        Args:
            x: Input features [batch_size, input_dim]
            threshold: Classification threshold
            
        Returns:
            probabilities: Predicted probabilities [batch_size]
            predictions: Binary predictions [batch_size]
        """
        with torch.no_grad():
            if isinstance(self.forward(x), tuple):
                probabilities, _ = self.forward(x, return_attention=True)
            else:
                probabilities = self.forward(x)
            probabilities = probabilities.squeeze()
            predictions = (probabilities >= threshold).long()
        return probabilities, predictions


def pretrain_dbn(
    input_dim: int,
    hidden_sizes: List[int],
    train_loader: torch.utils.data.DataLoader,
    rbm_config: dict,
    device: str = 'cpu',
    verbose: bool = True
) -> List[RBM]:
    """
    Pretrain DBN using stacked RBMs (layer-wise unsupervised learning).
    
    Args:
        input_dim: Input feature dimension
        hidden_sizes: List of hidden layer sizes
        train_loader: DataLoader for training data
        rbm_config: Configuration dict for RBM (lr, epochs, cd_k, etc.)
        device: Device to train on
        verbose: Print progress
        
    Returns:
        List of pretrained RBM layers
    """
    rbm_layers = []
    current_input_dim = input_dim
    
    for layer_idx, hidden_size in enumerate(hidden_sizes):
        if verbose:
            print(f"\nPretraining RBM Layer {layer_idx + 1}/{len(hidden_sizes)}")
            print(f"  Input: {current_input_dim}, Hidden: {hidden_size}")
        
        # Create RBM for this layer
        rbm = RBM(
            n_visible=current_input_dim,
            n_hidden=hidden_size,
            learning_rate=rbm_config.get('learning_rate', 0.01),
            momentum=rbm_config.get('momentum', 0.5),
            weight_decay=rbm_config.get('weight_decay', 0.0001),
            k=rbm_config.get('cd_k', 1)
        )
        
        # Pretrain this RBM
        from .rbm import pretrain_rbm
        pretrain_rbm(
            rbm=rbm,
            train_loader=train_loader,
            epochs=rbm_config.get('epochs', 50),
            device=device,
            verbose=verbose
        )
        
        rbm_layers.append(rbm)
        
        # Transform data for next layer
        if layer_idx < len(hidden_sizes) - 1:
            # Create new dataset with transformed features
            transformed_data = []
            transformed_labels = []
            
            rbm.eval()
            with torch.no_grad():
                for batch, labels in train_loader:
                    batch = batch.to(device)
                    hidden = rbm(batch)
                    transformed_data.append(hidden.cpu())
                    transformed_labels.append(labels)
            
            # Create new dataloader for next layer
            transformed_data = torch.cat(transformed_data, dim=0)
            transformed_labels = torch.cat(transformed_labels, dim=0)
            
            from torch.utils.data import TensorDataset, DataLoader
            transformed_dataset = TensorDataset(transformed_data, transformed_labels)
            train_loader = DataLoader(
                transformed_dataset,
                batch_size=rbm_config.get('batch_size', 32),
                shuffle=True
            )
            
            current_input_dim = hidden_size
    
    if verbose:
        print(f"\nRBM Pretraining Complete! Trained {len(rbm_layers)} layers.")
    
    return rbm_layers


def create_dbn_with_pretraining(
    input_dim: int,
    hidden_sizes: List[int],
    train_loader: torch.utils.data.DataLoader,
    rbm_config: dict,
    attention_dim: int = 64,
    dropout: float = 0.3,
    device: str = 'cpu',
    verbose: bool = True
) -> DBN:
    """
    Create and pretrain a DBN model.
    
    Args:
        input_dim: Input feature dimension
        hidden_sizes: List of hidden layer sizes
        train_loader: Training data loader
        rbm_config: RBM configuration
        attention_dim: Attention mechanism dimension
        dropout: Dropout rate
        device: Training device
        verbose: Print progress
        
    Returns:
        DBN model with pretrained weights
    """
    # Pretrain RBM layers
    rbm_layers = pretrain_dbn(
        input_dim=input_dim,
        hidden_sizes=hidden_sizes,
        train_loader=train_loader,
        rbm_config=rbm_config,
        device=device,
        verbose=verbose
    )
    
    # Create DBN and initialize from RBMs
    dbn = DBN(
        input_dim=input_dim,
        hidden_sizes=hidden_sizes,
        attention_dim=attention_dim,
        dropout=dropout
    )
    
    dbn.initialize_from_rbms(rbm_layers)
    
    if verbose:
        print("\nDBN created and initialized from pretrained RBMs!")
    
    return dbn
