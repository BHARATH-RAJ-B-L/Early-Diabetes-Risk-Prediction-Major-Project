@echo off
echo ================================================================================
echo Backend API Test Suite
echo ================================================================================
echo.

echo [Test 1/4] Checking if backend is running...
powershell -Command "try { $null = Invoke-RestMethod -Uri 'http://localhost:8000/' -Method Get -TimeoutSec 2; Write-Host '  ✓ Backend is running' -ForegroundColor Green } catch { Write-Host '  ✗ Backend is NOT running' -ForegroundColor Red; Write-Host '    Please run: start-backend.bat' -ForegroundColor Yellow; exit 1 }"
if errorlevel 1 exit /b 1

echo.
echo [Test 2/4] Testing /api/health endpoint...
powershell -Command "$response = Invoke-RestMethod -Uri 'http://localhost:8000/api/health' -Method Get; Write-Host '  ✓ Health endpoint OK' -ForegroundColor Green; Write-Host ('    Status: ' + $response.status); Write-Host ('    Model Loaded: ' + $response.model_loaded); Write-Host ('    Timestamp: ' + $response.timestamp)"

echo.
echo [Test 3/4] Testing /api/model/status endpoint...
powershell -Command "$response = Invoke-RestMethod -Uri 'http://localhost:8000/api/model/status' -Method Get; Write-Host '  ✓ Model status endpoint OK' -ForegroundColor Green; Write-Host ('    Model Loaded: ' + $response.model_loaded); Write-Host ('    Input Features: ' + $response.input_features); if ($response.model_loaded) { Write-Host ('    Training Date: ' + $response.training_date); Write-Host ('    Test F1: ' + $response.test_f1); Write-Host ('    Test AUC: ' + $response.test_auc) }"

echo.
echo [Test 4/4] Testing /api/predict endpoint with sample data...
powershell -Command "$body = @{ Age=45; Gender='Male'; Polyuria='Yes'; Polydipsia='Yes'; 'sudden weight loss'='No'; weakness='Yes'; Polyphagia='No'; 'Genital thrush'='No'; 'visual blurring'='No'; Itching='Yes'; Irritability='No'; 'delayed healing'='Yes'; 'partial paresis'='No'; 'muscle stiffness'='Yes'; Alopecia='No'; Obesity='Yes' } | ConvertTo-Json; try { $response = Invoke-RestMethod -Uri 'http://localhost:8000/api/predict' -Method Post -Body $body -ContentType 'application/json'; Write-Host '  ✓ Prediction endpoint OK' -ForegroundColor Green; Write-Host ('    Probability: ' + $response.probability); Write-Host ('    Label: ' + $response.label); Write-Host ('    Risk Level: ' + $response.risk_level); Write-Host '    Top 3 Attention Features:'; $response.attention_weights.PSObject.Properties | Select-Object -First 3 | ForEach-Object { Write-Host ('      ' + $_.Name + ': ' + [math]::Round($_.Value, 4)) } } catch { Write-Host '  ✗ Prediction failed' -ForegroundColor Red; Write-Host '    Error:' $_.Exception.Message -ForegroundColor Yellow; if ($_.ErrorDetails.Message) { Write-Host '    Details:' $_.ErrorDetails.Message -ForegroundColor Yellow } }"

echo.
echo ================================================================================
echo Test Complete
echo ================================================================================
echo.
pause
