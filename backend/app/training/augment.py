"""
GAN-based data augmentation for minority class oversampling.
"""

import torch
import numpy as np
from ..models import TabularGAN, train_gan
import os


def augment_minority_class(
    X_train: np.ndarray,
    y_train: np.ndarray,
    gan_config: dict,
    augment_ratio: float = 1.0,
    device: str = 'cpu',
    save_dir: str = '../experiments/augmented',
    verbose: bool = True
) -> tuple:
    """
    Augment minority class using GAN.
    
    Args:
        X_train: Training features
        y_train: Training labels
        gan_config: GAN configuration dict
        augment_ratio: Target ratio (1.0 = balanced classes)
        device: Training device
        save_dir: Directory to save augmented data
        verbose: Print progress
        
    Returns:
        X_augmented, y_augmented: Augmented dataset
    """
    # Identify minority class
    n_positive = np.sum(y_train == 1)
    n_negative = np.sum(y_train == 0)
    
    if n_positive < n_negative:
        minority_class = 1
        majority_count = n_negative
        minority_count = n_positive
    else:
        minority_class = 0
        majority_count = n_positive
        minority_count = n_negative
    
    # Calculate number of samples to generate
    target_minority = int(majority_count * augment_ratio)
    n_to_generate = max(0, target_minority - minority_count)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"GAN Augmentation")
        print(f"{'='*60}")
        print(f"Minority class: {minority_class}")
        print(f"Current distribution: {minority_count} vs {majority_count}")
        print(f"Target minority count: {target_minority}")
        print(f"Samples to generate: {n_to_generate}")
    
    if n_to_generate == 0:
        if verbose:
            print("Classes already balanced, skipping augmentation.")
        return X_train, y_train
    
    # Extract minority class samples
    minority_mask = y_train == minority_class
    minority_data = X_train[minority_mask]
    
    if verbose:
        print(f"\nTraining GAN on {len(minority_data)} minority class samples...")
    
    # Create and train GAN
    gan = TabularGAN(
        data_dim=X_train.shape[1],
        latent_dim=gan_config.get('latent_dim', 32),
        generator_dims=gan_config.get('generator_dims', [128, 256]),
        discriminator_dims=gan_config.get('discriminator_dims', [256, 128]),
        lr=gan_config.get('lr', 0.0002),
        beta1=gan_config.get('beta1', 0.5),
        gradient_penalty_lambda=gan_config.get('gradient_penalty_lambda', 10),
        device=device
    )
    
    # Train GAN
    minority_tensor = torch.FloatTensor(minority_data)
    train_gan(
        gan=gan,
        train_data=minority_tensor,
        epochs=gan_config.get('epochs', 200),
        batch_size=gan_config.get('batch_size', 64),
        n_critic=5,
        verbose=verbose
    )
    
    # Generate synthetic samples
    if verbose:
        print(f"\nGenerating {n_to_generate} synthetic samples...")
    
    synthetic_samples = gan.generate(n_to_generate).cpu().numpy()
    synthetic_labels = np.full(n_to_generate, minority_class)
    
    # Combine original and synthetic data
    X_augmented = np.vstack([X_train, synthetic_samples])
    y_augmented = np.concatenate([y_train, synthetic_labels])
    
    if verbose:
        print(f"\nAugmentation complete!")
        print(f"Final dataset: {len(X_augmented)} samples")
        print(f"  Positive: {np.sum(y_augmented == 1)}")
        print(f"  Negative: {np.sum(y_augmented == 0)}")
    
    # Save augmented data
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, 'X_augmented.npy'), X_augmented)
    np.save(os.path.join(save_dir, 'y_augmented.npy'), y_augmented)
    
    if verbose:
        print(f"Augmented data saved to {save_dir}")
    
    return X_augmented, y_augmented
