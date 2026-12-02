
@echo off
cd /d "%~dp0"
python app.py
if errorlevel 1 (
    echo.
    echo VISIONFORGE M6 encountered an error.
    pause
)
