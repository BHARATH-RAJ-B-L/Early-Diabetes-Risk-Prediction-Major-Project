@echo off
echo ================================================================================
echo Training Diabetes Prediction Model
echo ================================================================================
echo.

cd /d "%~dp0backend"

echo This will train the DBN model with:
echo - RBM pretraining
echo - GAN data augmentation
echo - Hybrid loss fine-tuning
echo.
echo Training time: ~1-2 hours on CPU, ~20-45 minutes on GPU
echo.

set /p confirm="Continue with training? (Y/N): "
if /i not "%confirm%"=="Y" (
    echo Training cancelled.
    pause
    exit /b 0
)

echo.
echo Starting training...
echo.

python -m app.training.train --config config.yaml

echo.
echo ================================================================================
echo Training Complete!
echo ================================================================================
echo.
echo Model saved to: experiments\checkpoints\best_model.pth
echo.
echo You can now start the backend server with: start-backend.bat
echo.
pause
