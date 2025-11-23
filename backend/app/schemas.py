"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class PredictRequest(BaseModel):
    """Request schema for /predict endpoint."""
    
    Age: int = Field(..., ge=0, le=120, description="Patient age")
    Gender: str = Field(..., description="Gender (Male/Female)")
    Polyuria: str = Field(..., description="Excessive urination (Yes/No)")
    Polydipsia: str = Field(..., description="Excessive thirst (Yes/No)")
    sudden_weight_loss: str = Field(..., alias="sudden weight loss", description="Sudden weight loss (Yes/No)")
    weakness: str = Field(..., description="General weakness (Yes/No)")
    Polyphagia: str = Field(..., description="Excessive hunger (Yes/No)")
    Genital_thrush: str = Field(..., alias="Genital thrush", description="Genital thrush (Yes/No)")
    visual_blurring: str = Field(..., alias="visual blurring", description="Blurred vision (Yes/No)")
    Itching: str = Field(..., description="Itching (Yes/No)")
    Irritability: str = Field(..., description="Irritability (Yes/No)")
    delayed_healing: str = Field(..., alias="delayed healing", description="Delayed wound healing (Yes/No)")
    partial_paresis: str = Field(..., alias="partial paresis", description="Partial paralysis (Yes/No)")
    muscle_stiffness: str = Field(..., alias="muscle stiffness", description="Muscle stiffness (Yes/No)")
    Alopecia: str = Field(..., description="Hair loss (Yes/No)")
    Obesity: str = Field(..., description="Obesity (Yes/No)")
    
    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "Age": 45,
                "Gender": "Male",
                "Polyuria": "No",
                "Polydipsia": "Yes",
                "sudden weight loss": "No",
                "weakness": "Yes",
                "Polyphagia": "No",
                "Genital thrush": "No",
                "visual blurring": "No",
                "Itching": "Yes",
                "Irritability": "No",
                "delayed healing": "Yes",
                "partial paresis": "No",
                "muscle stiffness": "Yes",
                "Alopecia": "Yes",
                "Obesity": "Yes"
            }
        }


class RecommendationDetail(BaseModel):
    """Detailed health recommendations."""
    title: str
    summary: str
    urgency: str
    short_checklist: List[str]
    detail: Dict


class PredictResponse(BaseModel):
    """Response schema for /predict endpoint."""
    patient_data: Dict
    probability: float = Field(..., ge=0.0, le=1.0)
    label: str
    risk_level: str
    attention_weights: Dict[str, float]
    shap_values: Dict[str, float]
    explanations_text: List[str]
    recommendations: RecommendationDetail
    attention_plot: Optional[str] = None
    shap_plot: Optional[str] = None


class ModelStatus(BaseModel):
    """Model metadata response."""
    model_loaded: bool
    input_features: int
    training_date: Optional[str] = None
    test_f1: Optional[float] = None
    test_auc: Optional[float] = None
    config: Optional[Dict] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str


class TrainRequest(BaseModel):
    """Request schema for /train endpoint."""
    use_augmentation: bool = Field(default=True, description="Use GAN augmentation")
    epochs: Optional[int] = Field(default=None, description="Override training epochs")


class TrainResponse(BaseModel):
    """Response schema for /train endpoint."""
    status: str
    message: str
    run_id: Optional[str] = None
