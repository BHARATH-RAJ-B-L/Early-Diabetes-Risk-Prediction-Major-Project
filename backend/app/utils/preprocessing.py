"""
Data preprocessing utilities for diabetes dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import Tuple, Dict, Any


def load_and_preprocess_data(
    data_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    missing_strategy: str = 'median',
    scaling: str = 'minmax',
    random_state: int = 42,
    save_scalers: bool = True,
    scaler_dir: str = '../experiments/scalers'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load and preprocess diabetes dataset.
    
    Args:
        data_path: Path to CSV file
        test_size: Proportion of test set
        val_size: Proportion of validation set
        missing_strategy: Strategy for missing values ('median', 'mean', 'mode')
        scaling: Scaling method ('minmax', 'standard')
        random_state: Random seed
        save_scalers: Whether to save scaler for inference
        scaler_dir: Directory to save scaler
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, metadata
    """
    # Load data
    df = pd.read_csv(data_path)
    
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"Class distribution:\n{df['class'].value_counts()}")
    
    # Encode target variable
    label_encoder = LabelEncoder()
    df['class'] = label_encoder.fit_transform(df['class'])  # Positive=1, Negative=0
    
    # Separate features and target
    X = df.drop('class', axis=1)
    y = df['class'].values
    
    # Get feature names
    feature_names = X.columns.tolist()
    
    # Encode categorical variables
    categorical_columns = X.select_dtypes(include=['object']).columns
    
    for col in categorical_columns:
        if X[col].nunique() == 2:
            # Binary encoding
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
        else:
            # One-hot encoding (if needed)
            X = pd.get_dummies(X, columns=[col], drop_first=True)
    
    # Handle missing values
    if missing_strategy == 'median':
        X = X.fillna(X.median())
    elif missing_strategy == 'mean':
        X = X.fillna(X.mean())
    elif missing_strategy == 'mode':
        X = X.fillna(X.mode().iloc[0])
    
    # Convert to numpy
    X = X.values.astype(np.float32)
    y = y.astype(np.float32)
    
    # Train/val/test split (stratified)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=random_state
    )
    
    # Scaling
    if scaling == 'minmax':
        scaler = MinMaxScaler()
    else:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
    
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Save scaler
    if save_scalers:
        os.makedirs(scaler_dir, exist_ok=True)
        scaler_path = os.path.join(scaler_dir, 'feature_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
    
    # Metadata
    metadata = {
        'n_features': X_train.shape[1],
        'n_train': X_train.shape[0],
        'n_val': X_val.shape[0],
        'n_test': X_test.shape[0],
        'class_distribution_train': {
            'positive': int(np.sum(y_train == 1)),
            'negative': int(np.sum(y_train == 0))
        },
        'feature_names': feature_names,
        'scaler_type': scaling
    }
    
    print(f"\nDataset split:")
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val: {X_val.shape[0]} samples")
    print(f"  Test: {X_test.shape[0]} samples")
    print(f"  Features: {X_train.shape[1]}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, metadata


def load_scaler(scaler_path: str):
    """Load saved scaler for inference."""
    return joblib.load(scaler_path)


def preprocess_single_sample(
    sample: Dict[str, Any],
    scaler_path: str,
    feature_names: list
) -> np.ndarray:
    """
    Preprocess a single sample for inference.
    
    Args:
        sample: Dictionary of feature values
        scaler_path: Path to saved scaler
        feature_names: List of feature names in order
        
    Returns:
        Preprocessed feature vector
    """
    # Create dataframe from sample
    df = pd.DataFrame([sample])
    
    # Encode categorical variables (same as training)
    # For single sample, check column names instead of nunique
    for col in df.columns:
        if df[col].dtype == 'object':
            # Handle specific known mappings
            if col.lower() == 'gender':
                df[col] = df[col].map({'Male': 1, 'Female': 0})
            else:
                # All other categorical features are Yes/No
                df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # Ensure all features are present
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0
    
    # Reorder columns to match training
    df = df[feature_names]
    
    # Convert to numpy and ensure float type
    X = df.values.astype(np.float32)
    
    # Load and apply scaler
    scaler = load_scaler(scaler_path)
    X = scaler.transform(X)
    
    return X
