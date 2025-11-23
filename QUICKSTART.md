# Quick Start Guide

## 🚀 Running the Application

### Option 1: Start Both Services (Easiest)
Double-click: `start-all.ps1`

This will open two PowerShell windows:
- Backend API on http://localhost:8000
- Frontend UI on http://localhost:3000

### Option 2: Start Separately

**Backend:**
```
Double-click: start-backend.bat
```
- API: http://localhost:8000
- Docs: http://localhost:8000/docs

**Frontend:**
```
Double-click: start-frontend.bat
```
- UI: http://localhost:3000

## 🧠 Training the Model (First Time Only)

Before using predictions, train the model:

```
Double-click: train-model.bat
```

Training time: 1-2 hours on CPU, 20-45 minutes on GPU

## 📝 Manual Commands

If scripts don't work, use these commands:

**Train Model:**
```bash
cd backend
python -m app.training.train
```

**Start Backend:**
```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Start Frontend:**
```bash
cd frontend
npm run dev
```

## ⚠️ First Time Setup

1. Install Python dependencies:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

2. Install Node dependencies:
   ```bash
   cd frontend
   npm install
   ```

3. Train the model:
   ```bash
   cd backend
   python -m app.training.train
   ```

4. Start the application using the scripts above

## 🔧 Troubleshooting

**PowerShell execution policy error:**
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Port already in use:**
- Backend: Change port in start-backend.bat (line with --port 8000)
- Frontend: Change port in vite.config.ts (server.port)

**Model not found:**
- Run train-model.bat first
- Or manually: `cd backend && python -m app.training.train`

## 📚 Full Documentation

See README.md for complete documentation.
