@echo off
echo ================================================================================
echo Starting Diabetes Prediction Backend Server
echo ================================================================================
echo.

cd /d "%~dp0backend"

echo Checking if model is trained...
if not exist "experiments\checkpoints\best_model.pth" (
    echo.
    echo WARNING: Model checkpoint not found!
    echo Please train the model first by running:
    echo   python -m app.training.train
    echo.
    echo The API will start but predictions will not work without a trained model.
    echo.
    pause
)

echo.
echo Starting FastAPI server on http://localhost:8000
echo API Documentation: http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop the server
echo.

python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
