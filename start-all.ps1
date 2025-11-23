# PowerShell script to run backend and frontend in separate windows

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "Starting Diabetes Prediction Full Stack Application" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Check if model is trained
$modelPath = Join-Path $scriptDir "backend\experiments\checkpoints\best_model.pth"
if (-not (Test-Path $modelPath)) {
    Write-Host "WARNING: Model checkpoint not found!" -ForegroundColor Yellow
    Write-Host "Please train the model first by running: .\train-model.bat" -ForegroundColor Yellow
    Write-Host ""
    $continue = Read-Host "Continue anyway? The API will start but predictions won't work. (Y/N)"
    if ($continue -ne 'Y' -and $continue -ne 'y') {
        Write-Host "Cancelled." -ForegroundColor Red
        exit
    }
}

Write-Host ""
Write-Host "Starting Backend Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$scriptDir\backend'; Write-Host 'Backend Server Starting...' -ForegroundColor Green; python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"

Start-Sleep -Seconds 3

Write-Host "Starting Frontend Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$scriptDir\frontend'; Write-Host 'Frontend Server Starting...' -ForegroundColor Green; npm run dev"

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "Services Starting!" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Backend API:      http://localhost:8000" -ForegroundColor White
Write-Host "API Docs:         http://localhost:8000/docs" -ForegroundColor White
Write-Host "Frontend:         http://localhost:3000" -ForegroundColor White
Write-Host ""
Write-Host "Two new PowerShell windows have been opened." -ForegroundColor Yellow
Write-Host "Close those windows to stop the servers." -ForegroundColor Yellow
Write-Host ""
Write-Host "Press any key to exit this window..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
