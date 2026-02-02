@echo off
echo ========================================
echo   Group 17: Adaptive RL Demonstration
echo ========================================
echo.
echo Starting the interactive interface...
echo Open your browser to: http://localhost:7860
echo.
set PYTHONPATH=%CD%
python ui/gradio_app.py
pause
