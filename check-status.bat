@echo off
echo.
echo ========================================
echo Diabetes App - System Check
echo ========================================
echo.

echo [1/5] Checking if data file exists...
if exist "..\data\diabetes_data_upload.csv" (
    echo   ✓ Data file found
) else (
    echo   ✗ Data file NOT found at ..\data\diabetes_data_upload.csv
    echo   Please check data location
)

echo.
echo [2/5] Checking if model is trained...
if exist "..\experiments\checkpoints\best_model.pth" (
    echo   ✓ Trained model found
) else (
    echo   ✗ Model NOT trained yet
    echo   Please run: train-model.bat
)

echo.
echo [3/5] Checking if backend is running...
netstat -an | findstr ":8000" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo   ✓ Backend is running on port 8000
) else (
    echo   ✗ Backend is NOT running
    echo   Please run: start-backend.bat
)

echo.
echo [4/5] Checking if frontend is running...
netstat -an | findstr ":3000" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo   ✓ Frontend is running on port 3000
) else (
    echo   ✗ Frontend is NOT running
    echo   Please run: start-frontend.bat
)

echo.
echo [5/5] Testing backend health endpoint...
powershell -Command "try { $response = Invoke-RestMethod -Uri 'http://localhost:8000/api/health' -Method Get -TimeoutSec 2; Write-Host '  ✓ Backend is responding'; Write-Host '    Status:' $response.status; Write-Host '    Model loaded:' $response.model_loaded } catch { Write-Host '  ✗ Backend is not responding or has an error'; Write-Host '    Error:' $_.Exception.Message }"

echo.
echo ========================================
echo Diagnosis Complete
echo ========================================
echo.
pause
