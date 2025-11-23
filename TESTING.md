**🧪 Manual Backend Testing Guide**

## Quick Test Instructions

### 1️⃣ **Check if Backend is Running**
Open your browser and go to:
```
http://localhost:8000/docs
```
You should see the FastAPI interactive documentation (Swagger UI).

### 2️⃣ **Test Health Endpoint**
In the Swagger UI:
- Click on `GET /api/health`
- Click "Try it out"
- Click "Execute"
- You should see: `"status": "healthy"`

### 3️⃣ **Test Model Status**
In the Swagger UI:
- Click on `GET /api/model/status`
- Click "Try it out"  
- Click "Execute"
- Check if `"model_loaded": true`
  - If **false**: Model not trained yet or backend needs restart
  - If **true**: Model is loaded and ready!

### 4️⃣ **Test Prediction**
In the Swagger UI:
- Click on `POST /api/predict`
- Click "Try it out"
- Use this sample JSON:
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
- Click "Execute"
- You should get a response with `probability`, `risk_level`, etc.

## 🔧 Troubleshooting

### If "model_loaded": false
1. Check if training completed (look at the training window)
2. Make sure `experiments/checkpoints/best_model.pth` exists
3. **Restart the backend**:
   - Close the backend window (Ctrl+C)
   - Double-click `start-backend.bat`

### If Prediction Returns 500 Error
Look at the backend PowerShell window for error details. Common issues:
- **"Model not loaded"**: Restart backend after training
- **"KeyError"** or **"FileNotFoundError"**: Missing scaler or data files
- **Import errors**: Missing dependencies

### If Nothing Works
1. Stop all servers (close all PowerShell windows)
2. Run `check-status.bat` to see what's missing
3. If model doesn't exist, run `train-model.bat` or the quick training
4. Restart both servers with `start-all.ps1`

## 📊 Expected Response

A successful prediction should return:
```json
{
  "probability": 0.75,
  "label": "Positive",
  "risk_level": "HIGH_RISK",
  "attention_weights": {...},
  "shap_values": {...},
  "recommendations": {...}
}
```

## ✅ Success Criteria

-  Backend responds at http://localhost:8000
- ✓ Health endpoint returns "healthy"
- ✓ Model status shows "model_loaded": true
- ✓ Prediction returns probability and recommendations
- ✓ Frontend can successfully call and display results

---

**💡 Tip**: Keep the Swagger UI open at http://localhost:8000/docs - it's the best way to test and debug the API!
