"""
Restricted Boltzmann Machine (RBM) implementation for DBN pretraining.
Supports Bernoulli-Bernoulli and Gaussian-Bernoulli variants.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class RBM(nn.Module):
    """
    Restricted Boltzmann Machine for unsupervised feature learning.
    Uses Contrastive Divergence (CD-k) for training.
    """
    
    def __init__(
        self,
        n_visible: int,
        n_hidden: int,
        learning_rate: float = 0.01,
        momentum: float = 0.5,
        weight_decay: float = 0.0001,
        use_gaussian: bool = False,
        k: int = 1
    ):
        """
        Args:
            n_visible: Number of visible units (input features)
            n_hidden: Number of hidden units
            learning_rate: Learning rate for CD training
            momentum: Momentum coefficient
            weight_decay: L2 regularization coefficient
            use_gaussian: Use Gaussian visible units (for continuous data)
            k: Number of Gibbs sampling steps (CD-k)
        """
        super().__init__()
        
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.use_gaussian = use_gaussian
        self.k = k
        
        # Initialize weights and biases
        self.W = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)
        self.v_bias = nn.Parameter(torch.zeros(n_visible))
        self.h_bias = nn.Parameter(torch.zeros(n_hidden))
        
        # Momentum parameters
        self.W_momentum = torch.zeros_like(self.W)
        self.v_bias_momentum = torch.zeros_like(self.v_bias)
        self.h_bias_momentum = torch.zeros_like(self.h_bias)
        
    def sample_hidden(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample hidden units given visible units.
        
        Args:
            v: Visible unit activations [batch_size, n_visible]
            
        Returns:
            h_prob: Hidden unit probabilities [batch_size, n_hidden]
            h_sample: Binary hidden unit samples [batch_size, n_hidden]
        """
        h_prob = torch.sigmoid(F.linear(v, self.W.t(), self.h_bias))
        h_sample = torch.bernoulli(h_prob)
        return h_prob, h_sample
    
    def sample_visible(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample visible units given hidden units.
        
        Args:
            h: Hidden unit activations [batch_size, n_hidden]
            
        Returns:
            v_prob: Visible unit probabilities [batch_size, n_visible]
            v_sample: Visible unit samples [batch_size, n_visible]
        """
        v_activation = F.linear(h, self.W, self.v_bias)
        
        if self.use_gaussian:
            # Gaussian visible units (mean parameterization, fixed variance=1)
            v_prob = v_activation
            v_sample = v_activation + torch.randn_like(v_activation)
        else:
            # Bernoulli visible units
            v_prob = torch.sigmoid(v_activation)
            v_sample = torch.bernoulli(v_prob)
            
        return v_prob, v_sample
    
    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """
        Compute free energy of visible units.
        
        Args:
            v: Visible unit activations [batch_size, n_visible]
            
        Returns:
            Free energy values [batch_size]
        """
        v_bias_term = torch.matmul(v, self.v_bias)
        h_activation = F.linear(v, self.W.t(), self.h_bias)
        h_term = torch.sum(F.softplus(h_activation), dim=1)
        return -v_bias_term - h_term
    
    def contrastive_divergence(
        self, 
        v_data: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform one step of Contrastive Divergence (CD-k).
        
        Args:
            v_data: Input data [batch_size, n_visible]
            
        Returns:
            W_grad: Weight gradient
            v_bias_grad: Visible bias gradient
            h_bias_grad: Hidden bias gradient
        """
        # Positive phase
        h_prob_pos, h_sample_pos = self.sample_hidden(v_data)
        
        # Negative phase (k-step Gibbs sampling)
        v_sample = v_data
        for _ in range(self.k):
            h_prob_neg, h_sample_neg = self.sample_hidden(v_sample)
            v_prob_neg, v_sample = self.sample_visible(h_sample_neg)
        
        # Compute gradients
        batch_size = v_data.size(0)
        
        # Weight gradient
        positive_grad = torch.matmul(v_data.t(), h_prob_pos) / batch_size
        negative_grad = torch.matmul(v_sample.t(), h_prob_neg) / batch_size
        W_grad = positive_grad - negative_grad
        
        # Bias gradients
        v_bias_grad = torch.mean(v_data - v_sample, dim=0)
        h_bias_grad = torch.mean(h_prob_pos - h_prob_neg, dim=0)
        
        return W_grad, v_bias_grad, h_bias_grad
    
    def train_step(self, batch: torch.Tensor) -> float:
        """
        Perform one training step.
        
        Args:
            batch: Input batch [batch_size, n_visible]
            
        Returns:
            Reconstruction error
        """
        # Compute gradients via CD
        W_grad, v_bias_grad, h_bias_grad = self.contrastive_divergence(batch)
        
        # Apply weight decay
        W_grad -= self.weight_decay * self.W.data
        
        # Update momentum
        self.W_momentum = self.momentum * self.W_momentum + self.learning_rate * W_grad
        self.v_bias_momentum = self.momentum * self.v_bias_momentum + self.learning_rate * v_bias_grad
        self.h_bias_momentum = self.momentum * self.h_bias_momentum + self.learning_rate * h_bias_grad
        
        # Update parameters
        self.W.data += self.W_momentum
        self.v_bias.data += self.v_bias_momentum
        self.h_bias.data += self.h_bias_momentum
        
        # Compute reconstruction error
        h_prob, _ = self.sample_hidden(batch)
        v_recon, _ = self.sample_visible(h_prob)
        error = torch.mean((batch - v_recon) ** 2).item()
        
        return error
    
    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through RBM (encode visible to hidden).
        
        Args:
            v: Visible units [batch_size, n_visible]
            
        Returns:
            Hidden unit activations [batch_size, n_hidden]
        """
        h_prob, _ = self.sample_hidden(v)
        return h_prob
    
    def reconstruct(self, v: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct visible units from input.
        
        Args:
            v: Input visible units [batch_size, n_visible]
            
        Returns:
            Reconstructed visible units [batch_size, n_visible]
        """
        h_prob, _ = self.sample_hidden(v)
        v_recon, _ = self.sample_visible(h_prob)
        return v_recon


def pretrain_rbm(
    rbm: RBM,
    train_loader: torch.utils.data.DataLoader,
    epochs: int = 50,
    device: str = 'cpu',
    verbose: bool = True
) -> list:
    """
    Pretrain an RBM using Contrastive Divergence.
    
    Args:
        rbm: RBM model to train
        train_loader: DataLoader for training data
        epochs: Number of training epochs
        device: Device to train on
        verbose: Print training progress
        
    Returns:
        List of reconstruction errors per epoch
    """
    rbm = rbm.to(device)
    rbm.W_momentum = rbm.W_momentum.to(device)
    rbm.v_bias_momentum = rbm.v_bias_momentum.to(device)
    rbm.h_bias_momentum = rbm.h_bias_momentum.to(device)
    
    errors = []
    
    for epoch in range(epochs):
        epoch_error = 0.0
        n_batches = 0
        
        for batch, _ in train_loader:
            batch = batch.to(device)
            error = rbm.train_step(batch)
            epoch_error += error
            n_batches += 1
        
        avg_error = epoch_error / n_batches
        errors.append(avg_error)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"RBM Epoch {epoch + 1}/{epochs}, Reconstruction Error: {avg_error:.6f}")
    
    return errors
