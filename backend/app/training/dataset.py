"""
PyTorch Dataset for diabetes data.
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class DiabetesDataset(Dataset):
    """
    PyTorch Dataset for diabetes prediction.
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Args:
            X: Feature matrix [n_samples, n_features]
            y: Target labels [n_samples]
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
