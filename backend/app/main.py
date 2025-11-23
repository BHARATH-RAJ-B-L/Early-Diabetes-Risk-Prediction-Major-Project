"""
FastAPI application for diabetes prediction.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import torch
import yaml
import os
import json
import numpy as np

from .api.routes import router, set_global_state
from .models import DBN


# Create FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="Deep Learning API for early diabetes risk prediction with explainability",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api", tags=["predictions"])


@app.on_event("startup")
async def load_model():
    """Load trained model and metadata on startup."""
    print("\n" + "="*80)
    print("Starting Diabetes Prediction API")
    print("="*80)
    
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\nConfiguration loaded from {config_path}")
    
    # Check if model exists
    checkpoint_dir = os.path.join(os.path.dirname(__file__), '..', config['paths']['checkpoint_dir'])
    checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
    metadata_path = os.path.join(checkpoint_dir, 'training_metadata.json')
    
    if not os.path.exists(checkpoint_path):
        print("\n⚠️  WARNING: No trained model found!")
        print(f"Expected path: {checkpoint_path}")
        print("Please train the model first using: python -m app.training.train")
        print("\nAPI will start but predictions will not be available.")
        return
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"\nModel metadata loaded:")
    print(f"  Training date: {metadata.get('training_date')}")
    print(f"  Test F1: {metadata['test_metrics']['f1']:.4f}")
    print(f"  Test AUC: {metadata['test_metrics']['auc']:.4f}")
    
    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nLoading model on device: {device}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Recreate model
    model = DBN(
        input_dim=checkpoint['input_dim'],
        hidden_sizes=config['dbn']['hidden_sizes'],
        attention_dim=config['dbn']['attention_dim'],
        dropout=config['dbn']['dropout']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded successfully!")
    
    # Load scaler and feature names
    scaler_dir = os.path.join(os.path.dirname(__file__), '..', config['paths']['scaler_dir'])
    scaler_path = os.path.join(scaler_dir, 'feature_scaler.pkl')
    
    feature_names = metadata['data_metadata']['feature_names']
    
    # Load background data for SHAP (subset of training data)
    augmented_dir = os.path.join(os.path.dirname(__file__), '..', config['paths']['augmented_dir'])
    augmented_data_path = os.path.join(augmented_dir, 'X_augmented.npy')
    
    if os.path.exists(augmented_data_path):
        background_data = np.load(augmented_data_path)[:100]  # Use first 100 samples
        print(f"✓ Background data loaded ({len(background_data)} samples)")
    else:
        # Fallback: create dummy background data
        background_data = np.random.randn(100, checkpoint['input_dim'])
        print("⚠️  Using dummy background data for SHAP")
    
    # Set global state
    set_global_state(
        model=model,
        config=config,
        metadata=metadata,
        feature_names=feature_names,
        background_data=background_data,
        scaler_path=scaler_path
    )
    
    print("\n" + "="*80)
    print("API Ready!")
    print("="*80)
    print(f"  Swagger UI: http://localhost:8000/docs")
    print(f"  ReDoc: http://localhost:8000/redoc")
    print("="*80 + "\n")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Diabetes Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
