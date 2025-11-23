@echo off
echo ================================================================================
echo Starting Diabetes Prediction Frontend
echo ================================================================================
echo.

cd /d "%~dp0frontend"

echo Checking if node_modules exists...
if not exist "node_modules" (
    echo.
    echo node_modules not found. Installing dependencies...
    echo This may take a few minutes...
    echo.
    call npm install
    if errorlevel 1 (
        echo.
        echo ERROR: npm install failed!
        pause
        exit /b 1
    )
)

echo.
echo Starting Vite development server...
echo Frontend will be available at: http://localhost:3000
echo.
echo Press Ctrl+C to stop the server
echo.

call npm run dev
