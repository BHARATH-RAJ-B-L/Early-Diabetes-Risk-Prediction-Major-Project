"""
Complete training pipeline for DBN with attention, RBM pretraining, and GAN augmentation.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import yaml
import os
import json
import hashlib
from datetime import datetime
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from app.models import create_dbn_with_pretraining
from app.utils import load_and_preprocess_data, HybridLoss
from app.training.dataset import DiabetesDataset
from app.training.augment import augment_minority_class


def evaluate_model(model, dataloader, device='cpu'):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Forward pass
            outputs = model(X_batch, return_attention=False)
            if isinstance(outputs, tuple):
                probs = outputs[0].squeeze()
            else:
                probs = outputs.squeeze()
            
            preds = (probs >= 0.5).long()
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    
    metrics = {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'auc': float(auc),
        'confusion_matrix': cm.tolist()
    }
    
    return metrics


def train_dbn_model(config_path='config.yaml', use_augmentation=True, device=None):
    """
    Complete training pipeline.
    
    Args:
        config_path: Path to config.yaml
        use_augmentation: Whether to use GAN augmentation
        device: Training device (auto-detect if None)
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Set random seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    
    print("\n" + "="*80)
    print("DIABETES PREDICTION MODEL TRAINING")
    print("="*80)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1/6] Loading and preprocessing data...")
    data_path = os.path.join(os.path.dirname(config_path), config['data']['path'])
    
    X_train, X_val, X_test, y_train, y_val, y_test, metadata = load_and_preprocess_data(
        data_path=data_path,
        test_size=config['data']['test_size'],
        val_size=config['data']['val_size'],
        missing_strategy=config['preprocess']['missing_strategy'],
        scaling=config['preprocess']['scaling'],
        random_state=config['seed'],
        save_scalers=True,
        scaler_dir=os.path.join(os.path.dirname(config_path), config['paths']['scaler_dir'])
    )
    
    input_dim = metadata['n_features']
    
    # Step 2: GAN augmentation (optional)
    if use_augmentation:
        print("\n[Step 2/6] GAN-based data augmentation...")
        X_train, y_train = augment_minority_class(
            X_train=X_train,
            y_train=y_train,
            gan_config=config['gan'],
            augment_ratio=config['gan']['augment_ratio'],
            device=device,
            save_dir=os.path.join(os.path.dirname(config_path), config['paths']['augmented_dir']),
            verbose=True
        )
    else:
        print("\n[Step 2/6] Skipping GAN augmentation...")
    
    # Create datasets and dataloaders
    train_dataset = DiabetesDataset(X_train, y_train)
    val_dataset = DiabetesDataset(X_val, y_val)
    test_dataset = DiabetesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=config['rbm']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['train']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['train']['batch_size'], shuffle=False)
    
    # Step 3: RBM pretraining and DBN creation
    print("\n[Step 3/6] RBM pretraining and DBN initialization...")
    dbn = create_dbn_with_pretraining(
        input_dim=input_dim,
        hidden_sizes=config['dbn']['hidden_sizes'],
        train_loader=train_loader,
        rbm_config=config['rbm'],
        attention_dim=config['dbn']['attention_dim'],
        dropout=config['dbn']['dropout'],
        device=device,
        verbose=True
    )
    
    dbn = dbn.to(device)
    
    # Step 4: Fine-tuning with hybrid loss
    print("\n[Step 4/6] Fine-tuning DBN with hybrid loss...")
    
    criterion = HybridLoss(
        alpha=config['hybrid_loss']['alpha'],
        gamma=config['hybrid_loss']['focal_gamma']
    )
    optimizer = torch.optim.Adam(
        dbn.parameters(),
        lr=config['train']['lr'],
        weight_decay=config['train']['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=config['train']['scheduler_factor'],
        patience=config['train']['scheduler_patience'],
        verbose=True
    )
    
    # Training loop
    best_f1 = 0.0
    patience_counter = 0
    train_losses = []
    val_metrics_history = []
    
    for epoch in range(config['train']['epochs_finetune']):
        # Training
        dbn.train()
        epoch_loss = 0.0
        n_batches = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = dbn(X_batch, return_attention=False)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            loss = criterion(outputs, y_batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)
        
        # Validation
        val_metrics = evaluate_model(dbn, val_loader, device)
        val_metrics_history.append(val_metrics)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['f1'])
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{config['train']['epochs_finetune']} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Val F1: {val_metrics['f1']:.4f} | "
                  f"Val AUC: {val_metrics['auc']:.4f}")
        
        # Early stopping and checkpoint saving
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            patience_counter = 0
            
            # Save best model
            checkpoint_dir = os.path.join(os.path.dirname(config_path), config['paths']['checkpoint_dir'])
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': dbn.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'input_dim': input_dim,
                'config': config
            }, checkpoint_path)
            
            print(f"  → New best model saved (F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config['train']['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    # Step 5: Evaluate on test set
    print("\n[Step 5/6] Evaluating on test set...")
    
    # Load best model
    checkpoint = torch.load(checkpoint_path)
    dbn.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = evaluate_model(dbn, test_loader, device)
    
    print(f"\nTest Set Results:")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1 Score: {test_metrics['f1']:.4f}")
    print(f"  AUC-ROC: {test_metrics['auc']:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    {test_metrics['confusion_matrix']}")
    
    # Step 6: Save metadata and metrics
    print("\n[Step 6/6] Saving training metadata...")
    
    # Compute dataset hash
    with open(data_path, 'rb') as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()
    
    metadata_output = {
        'training_date': datetime.now().isoformat(),
        'dataset_hash': data_hash,
        'config': config,
        'data_metadata': metadata,
        'best_val_f1': float(best_f1),
        'test_metrics': test_metrics,
        'total_epochs': epoch + 1,
        'device': device
    }
    
    metadata_path = os.path.join(checkpoint_dir, 'training_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata_output, f, indent=2)
    
    print(f"Training metadata saved to {metadata_path}")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Best model: {checkpoint_path}")
    print(f"Test F1 Score: {test_metrics['f1']:.4f}")
    print(f"Test AUC-ROC: {test_metrics['auc']:.4f}")
    
    return dbn, test_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train diabetes prediction model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--no-augmentation', action='store_true', help='Disable GAN augmentation')
    parser.add_argument('--device', type=str, default=None, help='Training device (cuda/cpu)')
    
    args = parser.parse_args()
    
    train_dbn_model(
        config_path=args.config,
        use_augmentation=not args.no_augmentation,
        device=args.device
    )
