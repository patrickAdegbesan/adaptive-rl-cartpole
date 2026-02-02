@echo off
echo Launching Adaptive RL CartPole Dashboard...
set PYTHONPATH=%CD%
streamlit run ui/app.py
pause
