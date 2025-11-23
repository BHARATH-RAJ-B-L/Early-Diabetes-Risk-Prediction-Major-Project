"""
Explainability module for DBN predictions using attention weights and SHAP.
"""

import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


def get_attention_weights(
    model,
    input_tensor: torch.Tensor,
    feature_names: List[str]
) -> Dict[str, float]:
    """
    Extract attention weights from model.
    
   Args:
        model: DBN model with attention
        input_tensor: Input features [1, n_features]
        feature_names: List of feature names
        
    Returns:
        Dictionary mapping feature names to attention weights
    """
    model.eval()
    with torch.no_grad():
        # Get attention weights
        _, info = model(input_tensor, return_attention=True)
        attention_weights = info['attention_weights'].squeeze().cpu().numpy()
    
    # Create feature importance dict
    attention_dict = {}
    for name, weight in zip(feature_names, attention_weights):
        attention_dict[name] = float(weight)
    
    # Sort by importance
    attention_dict = dict(sorted(attention_dict.items(), key=lambda x: x[1], reverse=True))
    
    return attention_dict


def compute_shap_values(
    model,
    background_data: np.ndarray,
    input_sample: np.ndarray,
    feature_names: List[str],
    max_evals: int = 100
) -> Dict[str, float]:
    """
    Compute SHAP values for a prediction.
    
    Args:
        model: Trained DBN model
        background_data: Background dataset for SHAP [n_samples, n_features]
        input_sample: Input to explain [1, n_features]
        feature_names: List of feature names
        max_evals: Maximum evaluations for SHAP
        
    Returns:
        Dictionary mapping feature names to SHAP values
    """
    model.eval()
    
    # Wrapper function for SHAP
    def model_predict(x):
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(next(model.parameters()).device)
            outputs = model(x_tensor, return_attention=False)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            # Squeeze last dimension: [n, 1] -> [n] for SHAP compatibility
            return outputs.squeeze(-1).cpu().numpy()
    
    # Create SHAP explainer
    # Use a subset of background data to speed up computation
    background_subset = background_data[:min(50, len(background_data))]
    explainer = shap.KernelExplainer(model_predict, background_subset)
    
    # Compute SHAP values
    shap_values = explainer.shap_values(input_sample, nsamples=max_evals)
    
    # Create feature importance dict
    shap_dict = {}
    for name, value in zip(feature_names, shap_values[0]):
        shap_dict[name] = float(value)
    
    # Sort by absolute importance
    shap_dict = dict(sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True))
    
    return shap_dict


def create_attention_plot(
    attention_weights: Dict[str, float],
    top_k: int = 10
) -> str:
    """
    Create attention heatmap visualization.
    
    Args:
        attention_weights: Dictionary of feature: weight
        top_k: Number of top features to display
        
    Returns:
        Base64 encoded PNG image
    """
    # Get top k features
    top_features = dict(list(attention_weights.items())[:top_k])
    
    features = list(top_features.keys())
    weights = list(top_features.values())
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
    bars = ax.barh(features, weights, color=colors)
    
    ax.set_xlabel('Attention Weight', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_k} Feature Attention Weights', fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(weights) * 1.1)
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2,
                f'{width:.4f}',
                ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    
    # Convert to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    plt.close()
    
    return image_base64


def create_shap_plot(
    shap_values: Dict[str, float],
    feature_values: Dict[str, float],
    top_k: int = 10
) -> str:
    """
    Create SHAP waterfall plot.
    
    Args:
        shap_values: Dictionary of feature: SHAP value
        feature_values: Dictionary of feature: feature value
        top_k: Number of top features to display
        
    Returns:
        Base64 encoded PNG image
    """
    # Get top k features by absolute SHAP value
    sorted_features = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
    
    features = [f[0] for f in sorted_features]
    values = [f[1] for f in sorted_features]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#FF6B6B' if v > 0 else '#4ECDC4' for v in values]
    bars = ax.barh(features, values, color=colors)
    
    ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_k} Feature SHAP Values', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    # Add value labels
    for bar, val in zip(bars, values):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2,
                f'{width:.4f}',
                ha='left' if width > 0 else 'right',
                va='center',
                fontsize=10)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF6B6B', label='Increases Risk'),
        Patch(facecolor='#4ECDC4', label='Decreases Risk')
    ]
    ax.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    
    # Convert to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    plt.close()
    
    return image_base64


def generate_explanation_text(
    attention_weights: Dict[str, float],
    shap_values: Dict[str, float],
    probability: float,
    top_k: int = 3
) -> List[str]:
    """
    Generate human-readable explanation text.
    
    Args:
        attention_weights: Attention weights dictionary
        shap_values: SHAP values dictionary
        probability: Predicted probability
        top_k: Number of top factors to mention
        
    Returns:
        List of explanation sentences
    """
    explanations = []
    
    # Risk level
    risk_level = "HIGH" if probability >= 0.5 else "LOW"
    explanations.append(f"The model predicts a {risk_level} risk of diabetes with {probability*100:.1f}% probability.")
    
    # Top attention features
    top_attention = list(attention_weights.items())[:top_k]
    top_features_str = ", ".join([f"{feat}" for feat, _ in top_attention])
    explanations.append(f"The model focused most on these features: {top_features_str}.")
    
    # Top SHAP contributors
    top_shap_positive = [(f, v) for f, v in shap_values.items() if v > 0][:top_k]
    top_shap_negative = [(f, v) for f, v in shap_values.items() if v < 0][:top_k]
    
    if top_shap_positive:
        risk_factors = ", ".join([f for f, _ in top_shap_positive])
        explanations.append(f"Key risk-increasing factors: {risk_factors}.")
    
    if top_shap_negative:
        protective_factors = ", ".join([f for f, _ in top_shap_negative])
        explanations.append(f"Protective factors: {protective_factors}.")
    
    return explanations


def explain_prediction(
    model,
    input_sample: np.ndarray,
    background_data: np.ndarray,
    feature_names: List[str],
    probability: float,
    generate_plots: bool = True
) -> Dict:
    """
    Generate complete explanation for a prediction.
    
    Args:
        model: Trained DBN model
        input_sample: Input to explain [1, n_features]
        background_data: Background dataset for SHAP
        feature_names: List of feature names
        probability: Predicted probability
        generate_plots: Whether to generate visualizations
        
    Returns:
        Dictionary with attention weights, SHAP values, plots, and explanations
    """
    # Convert to tensor
    device = next(model.parameters()).device
    input_tensor = torch.FloatTensor(input_sample).to(device)
    
    # Get attention weights
    attention_weights = get_attention_weights(model, input_tensor, feature_names)
    
    # Compute SHAP values
    shap_values = compute_shap_values(model, background_data, input_sample, feature_names)
    
    # Generate explanation text
    explanation_text = generate_explanation_text(attention_weights, shap_values, probability)
    
    result = {
        'attention_weights': attention_weights,
        'shap_values': shap_values,
        'explanations_text': explanation_text
    }
    
    # Generate plots if requested
    if generate_plots:
        # Create feature values dict for SHAP plot
        feature_values = {name: float(val) for name, val in zip(feature_names, input_sample[0])}
        
        result['attention_plot'] = create_attention_plot(attention_weights)
        result['shap_plot'] = create_shap_plot(shap_values, feature_values)
    
    return result
