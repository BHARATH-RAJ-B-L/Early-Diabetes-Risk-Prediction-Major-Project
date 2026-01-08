"""
FastAPI routes for diabetes prediction API.
"""

from fastapi import APIRouter, HTTPException, Depends
from datetime import datetime
import torch
import numpy as np
import json
import os
from typing import Dict

from ..schemas import (
    PredictRequest,
    PredictResponse,
    ModelStatus,
    HealthResponse,
    TrainRequest,
    TrainResponse,
    RecommendationDetail
)
from ..explainability import explain_prediction


router = APIRouter()

# Global state (loaded by main.py)
MODEL = None
CONFIG = None
METADATA = None
FEATURE_NAMES = None
BACKGROUND_DATA = None
SCALER_PATH = None
RECOMMENDATIONS = None


def load_recommendations(path: str = '../../../recommendations.json') -> Dict:
    """Load recommendations from JSON file."""
    recommendations_path = os.path.join(os.path.dirname(__file__), path)
    with open(recommendations_path, 'r') as f:
        return json.load(f)


async def get_model():
    """Dependency to check if model is loaded."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    return MODEL


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=MODEL is not None,
        timestamp=datetime.now().isoformat()
    )


@router.get("/model/status", response_model=ModelStatus)
async def get_model_status():
    """Get model metadata and status."""
    if MODEL is None:
        return ModelStatus(
            model_loaded=False,
            input_features=0
        )
    
    return ModelStatus(
        model_loaded=True,
        input_features=METADATA.get('n_features', 0) if METADATA else 0,
        training_date=METADATA.get('training_date') if METADATA else None,
        test_f1=METADATA.get('test_metrics', {}).get('f1') if METADATA else None,
        test_auc=METADATA.get('test_metrics', {}).get('auc') if METADATA else None,
        config=CONFIG
    )


@router.post("/predict", response_model=PredictResponse)
async def predict_diabetes(
    request: PredictRequest,
    model = Depends(get_model)
):
    """
    Predict diabetes risk with explainability.
    
    Returns probability, risk level, attention weights, SHAP values,
    and personalized health recommendations.
    """
    try:
        # Convert request to dictionary
        input_dict = request.model_dump(by_alias=True)
        
        # Preprocess input
        from ..utils import preprocess_single_sample
        
        X_input = preprocess_single_sample(
            sample=input_dict,
            scaler_path=SCALER_PATH,
            feature_names=FEATURE_NAMES
        )
        
        # Make prediction
        device = next(model.parameters()).device
        X_tensor = torch.FloatTensor(X_input).to(device)
        
        model.eval()
        with torch.no_grad():
            outputs = model(X_tensor, return_attention=False)
            if isinstance(outputs, tuple):
                probability = outputs[0].squeeze().item()
            else:
                probability = outputs.squeeze().item()
        
        # Determine risk level and label based on probability ranges
        # 5-tier system: 0-20% (VERY_LOW), 20-40% (LOW), 40-60% (MODERATE), 60-80% (HIGH), 80-100% (VERY_HIGH)
        if probability < 0.2:
            risk_level = "VERY_LOW_RISK"
        elif probability < 0.4:
            risk_level = "LOW_RISK"
        elif probability < 0.6:
            risk_level = "MODERATE_RISK"
        elif probability < 0.8:
            risk_level = "HIGH_RISK"
        else:
            risk_level = "VERY_HIGH_RISK"
        
        label = "Positive" if probability >= 0.5 else "Negative"
        
        # Generate explanations
        explanation = explain_prediction(
            model=model,
            input_sample=X_input,
            background_data=BACKGROUND_DATA,
            feature_names=FEATURE_NAMES,
            probability=probability,
            generate_plots=True
        )
        
        # Load recommendations
        global RECOMMENDATIONS
        if RECOMMENDATIONS is None:
            RECOMMENDATIONS = load_recommendations()
        
        recommendations_data = RECOMMENDATIONS.get(risk_level, RECOMMENDATIONS['LOW_RISK'])
        recommendations = RecommendationDetail(**recommendations_data)
        
        # Build response
        response = PredictResponse(
            patient_data=input_dict,
            probability=float(probability),
            label=label,
            risk_level=risk_level,
            attention_weights=explanation['attention_weights'],
            shap_values=explanation['shap_values'],
            explanations_text=explanation['explanations_text'],
            recommendations=recommendations,
            attention_plot=explanation.get('attention_plot'),
            shap_plot=explanation.get('shap_plot')
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.post("/train", response_model=TrainResponse)
async def trigger_training(request: TrainRequest):
    """
    Trigger model training (admin endpoint).
    Note: This is a simplified version. In production, use background tasks.
    """
    # In a production system, you would:
    # 1. Validate API key/authentication
    # 2. Queue training job in background (Celery, etc.)
    # 3. Return job ID for status checking
    
    return TrainResponse(
        status="not_implemented",
        message="Training endpoint requires background task queue. Please run training script directly.",
        run_id=None
    )


def set_global_state(model, config, metadata, feature_names, background_data, scaler_path):
    """Set global state variables (called from main.py)."""
    global MODEL, CONFIG, METADATA, FEATURE_NAMES, BACKGROUND_DATA, SCALER_PATH
    MODEL = model
    CONFIG = config
    METADATA = metadata
    FEATURE_NAMES = feature_names
    BACKGROUND_DATA = background_data
    SCALER_PATH = scaler_path
