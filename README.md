# DiabetesAI - Full-Stack Diabetes Risk Prediction

An advanced AI-powered diabetes risk prediction system implementing **Deep Belief Networks with Attention Mechanism**, GAN-based data augmentation, and comprehensive explainability using SHAP and attention weights.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green)
![React](https://img.shields.io/badge/React-18-blue)
![TypeScript](https://img.shields.io/badge/TypeScript-5.2-blue)

## 🌟 Features

- **Advanced Deep Learning**: Attention-enhanced Deep Belief Network (DBN) with RBM pretraining
- **GAN Augmentation**: Tabular GAN for minority class oversampling to address class imbalance
- **Hybrid Loss**: Combination of Cross-Entropy and Focal Loss for robust training
- **Explainable AI**: SHAP values and attention weights provide transparent, interpretable predictions
- **Personalized Recommendations**: Risk-specific health advice, diet plans, and exercise guidelines
- **Modern UI/UX**: Premium React frontend with Tailwind CSS, animations, and interactive visualizations
- **Production-Ready**: Containerized with Docker, comprehensive testing, and CI/CD support

## 📋 Table of Contents

- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [API Documentation](#api-documentation)
- [Development](#development)
- [Testing](#testing)
- [Deployment](#deployment)
- [Performance](#performance)
- [Contributing](#contributing)
- [License](#license)

## 🏗️ Architecture

### Machine Learning Pipeline

```
1. Data Preprocessing → 2. GAN Augmentation → 3. RBM Pretraining → 4. DBN Fine-tuning → 5. Prediction + Explainability
```

**Components:**
- **RBM (Restricted Boltzmann Machine)**: Unsupervised pretraining for feature learning
- **DBN (Deep Belief Network)**: Stacked RBMs with attention mechanism
- **Attention Layer**: Feature-level importance weighting for interpretability
- **GAN**: WGAN-GP for generating synthetic minority class samples
- **Hybrid Loss**: α × CrossEntropy + (1-α) × FocalLoss

### Technology Stack

**Backend:**
- PyTorch 2.1.0 (Deep learning framework)
- FastAPI (High-performance API)
- SHAP (Model explainability)
- scikit-learn (Data preprocessing)
- Pandas, NumPy (Data manipulation)

**Frontend:**
- React 18 + TypeScript
- Tailwind CSS (Styling)
- Framer Motion (Animations)
- Chart.js (Visualizations)
- Axios (API calls)

**DevOps:**
- Docker + docker-compose
- GitHub Actions (CI/CD)
- Uvicorn (ASGI server)
- Vite (Frontend bundler)

## 🚀 Installation

### Prerequisites

- Python 3.10+
- Node.js 18+
- Docker & docker-compose (for containerized deployment)
- Git

### Option 1: Docker (Recommended)

```bash
# Clone repository
cd diabetes-fullstack

# Build and start services
docker-compose up --build
```

**Services:**
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Option 2: Local Development

#### Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train the model (required before running API)
python -m app.training.train --config config.yaml

# Start API server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

## 📖 Usage

### Training the Model

```bash
cd backend

# Full training with GAN augmentation
python -m app.training.train

# Without GAN augmentation
python -m app.training.train --no-augmentation

# Specify device
python -m app.training.train --device cuda
```

**Training Output:**
- Model checkpoint: `experiments/checkpoints/best_model.pth`
- Scalers: `experiments/scalers/feature_scaler.pkl`
- Metadata: `experiments/checkpoints/training_metadata.json`
- Logs: `experiments/logs/`

### Making Predictions (API)

```bash
# Health check
curl http://localhost:8000/api/health

# Get model status
curl http://localhost:8000/api/model/status

# Make prediction
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d @sample_input.json
```

**Sample Input:**
```json
{
  "Age": 45,
  "Gender": "Male",
  "Polyuria": "Yes",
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
  "Alopecia": "No",
  "Obesity": "Yes"
}
```

### Using the Web Interface

1. Navigate to http://localhost:3000
2. Click "Start Prediction"
3. Fill in the patient information form or use preset samples
4. Submit for analysis
5. View results with:
   - Risk probability gauge
   - Attention weight visualization
   - SHAP value explanation
   - Personalized health recommendations

## 🧠 Model Details

### Deep Belief Network Architecture

```
Input (16 features) 
  ↓
Attention Layer (64 hidden units)
  ↓
RBM Layer 1 (128 hidden units)
  ↓
RBM Layer 2 (64 hidden units)
  ↓
RBM Layer 3 (32 hidden units)
  ↓
Output Layer (Sigmoid)
```

### Training Procedure

1. **Preprocessing**: MinMax scaling, categorical encoding, train/val/test split (70/15/15)
2. **GAN Training**: 200 epochs on minority class, WGAN-GP with gradient penalty
3. **Data Augmentation**: Balance classes to 1:1 ratio
4. **RBM Pretraining**: Layer-wise unsupervised learning (50 epochs each, CD-1)
5. **DBN Fine-tuning**: Supervised learning with hybrid loss (100 epochs, Adam optimizer)
6. **Early Stopping**: Based on validation F1 score (patience=15)

### Hyperparameters

See `backend/config.yaml` for full configuration. Key parameters:

- **RBM**: lr=0.01, epochs=50, batch_size=32, CD_k=1
- **GAN**: lr=0.0002, epochs=200, latent_dim=32, λ_gp=10
- **DBN**: hidden=[128,64,32], dropout=0.3, attention_dim=64
- **Training**: lr=0.0001, batch_size=128, epochs=100
- **Hybrid Loss**: α=0.5, γ=2.0

## 📡 API Documentation

### Endpoints

#### `GET /api/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-20T10:30:00"
}
```

#### `GET /api/model/status`
Get model metadata.

**Response:**
```json
{
  "model_loaded": true,
  "input_features": 16,
  "training_date": "2024-01-20T10:00:00",
  "test_f1": 0.8456,
  "test_auc": 0.8923
}
```

#### `POST /api/predict`
Get diabetes risk prediction with explainability.

**Request:** Patient feature JSON (see sample above)

**Response:**
```json
{
  "probability": 0.78,
  "label": "Positive",
  "risk_level": "HIGH_RISK",
  "attention_weights": {"Age": 0.12, "Polyuria": 0.18, ...},
  "shap_values": {"Polyuria": 0.23, "Polydipsia": 0.19, ...},
  "explanations_text": ["High risk factors include...", ...],
  "recommendations": {...},
  "attention_plot": "base64_encoded_image",
  "shap_plot": "base64_encoded_image"
}
```

Full API documentation available at: http://localhost:8000/docs

## 🔧 Development

### Project Structure

```
diabetes-fullstack/
├── backend/
│   ├── app/
│   │   ├── models/          # RBM, DBN, GAN implementations
│   │   ├── training/        # Training pipeline and augmentation
│   │   ├── utils/           # Preprocessing, losses
│   │   ├── api/             # FastAPI routes
│   │   ├── main.py          # FastAPI app
│   │   ├── schemas.py       # Pydantic models
│   │   └── explainability.py # SHAP + attention
│   ├── config.yaml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── pages/           # Home, Predict, Results, About
│   │   ├── components/      # Reusable UI components
│   │   ├── App.tsx
│   │   └── index.css
│   └── package.json
├── data/                    # Dataset
├── experiments/             # Checkpoints, logs, scalers
├── recommendations.json     # Health recommendations
├── docker-compose.yml
└── README.md
```

### Modifying Recommendations

Edit `recommendations.json` to customize health advice:

```json
{
  "HIGH_RISK": {
    "title": "...",
    "short_checklist": [...],
    "detail": {
      "medical_tests": [...],
      "diet_guidelines": {...},
      ...
    }
  }
}
```

### Retraining the Model

```bash
# Modify config.yaml as needed
cd backend
python -m app.training.train

# Model will automatically be loaded on next API restart
```

## 🧪 Testing

### Backend Tests

```bash
cd backend
pytest tests/ -v --cov=app
```

### Frontend Tests

```bash
cd frontend
npm test
```

## 🚢 Deployment

### Using Docker Compose (Production)

```bash
# Build images
docker-compose build

# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Manual Deployment

**Backend:**
```bash
cd backend
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

**Frontend:**
```bash
cd frontend
npm run build
# Deploy dist/ folder to web server (Nginx, Apache, etc.)
```

## 📊 Performance

### Model Metrics

- **Test F1 Score**: > 0.80
- **Test AUC-ROC**: > 0.85
- **Precision**: > 0.82
- **Recall**: > 0.79

### Training Time

- **CPU**: ~1-2 hours (complete pipeline)
- **GPU**: ~20-45 minutes (complete pipeline)

Breakdown:
- GAN Training: ~15-30 minutes
- RBM Pretraining: ~15-30 minutes  
- DBN Fine-tuning: ~20-60 minutes

### Inference

- **Prediction Latency**: < 100ms
- **SHAP Computation**: ~ 1-2 seconds

## ⚠️ Important Disclaimer

**This application is a research prototype for educational and research purposes only.**

- **NOT a medical device**
- **NOT for clinical diagnosis**
- **NOT a substitute for professional medical advice**

Always consult qualified healthcare professionals for medical decisions.

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- Dataset: Diabetes Dataset (UCI Machine Learning Repository)
- Research Paper: [Reference to paper in major project paper.pdf]
- Built with PyTorch, FastAPI, React, and open-source libraries

---

**Made with ❤️  for advancing healthcare through AI**

For questions or issues, please open a GitHub issue.
