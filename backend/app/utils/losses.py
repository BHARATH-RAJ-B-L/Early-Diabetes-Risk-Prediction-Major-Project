"""
Hybrid loss function combining Cross-Entropy and Focal Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses on hard examples by down-weighting easy examples.
    
    FL(p_t) = -(1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: Reduction method ('none', 'mean', 'sum')
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted probabilities [batch_size, 1] or [batch_size]
            targets: Ground truth labels [batch_size]
            
        Returns:
            Focal loss value
        """
        # Ensure inputs are probabilities
        inputs = inputs.squeeze()
        targets = targets.float()
        
        # Compute binary cross entropy
        bce = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # Compute p_t (probability of true class)
        p_t = inputs * targets + (1 - inputs) * (1 - targets)
        
        # Compute focal term: (1 - p_t)^gamma
        focal_term = (1 - p_t).pow(self.gamma)
        
        # Focal loss
        focal_loss = focal_term * bce
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class HybridLoss(nn.Module):
    """
    Hybrid loss combining Cross-Entropy and Focal Loss.
    
    L = alpha * L_CE + (1 - alpha) * L_focal
    """
    
    def __init__(self, alpha: float = 0.5, gamma: float = 2.0):
        """
        Args:
            alpha: Weight for cross-entropy loss (0 to 1)
            gamma: Focal loss gamma parameter
        """
        super().__init__()
        self.alpha = alpha
        self.ce_loss = nn.BCELoss()
        self.focal_loss = FocalLoss(gamma=gamma)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute hybrid loss.
        
        Args:
            inputs: Predicted probabilities [batch_size, 1] or [batch_size]
            targets: Ground truth labels [batch_size]
            
        Returns:
            Hybrid loss value
        """
        inputs = inputs.squeeze()
        targets = targets.float()
        
        ce = self.ce_loss(inputs, targets)
        focal = self.focal_loss(inputs, targets)
        
        return self.alpha * ce + (1 - self.alpha) * focal
