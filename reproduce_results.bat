@echo off
echo Starting Project Group 17 Reproducibility Script...

echo [1/4] Training Baseline Agent...
set PYTHONPATH=%CD%
python -m src.experiments.train_baseline
if %errorlevel% neq 0 (
    echo Training failed!
    exit /b %errorlevel%
)

echo [2/4] Running Adaptation Experiments...
python -m src.experiments.run_adaptation
if %errorlevel% neq 0 (
    echo Adaptation experiments failed!
    exit /b %errorlevel%
)

echo [3/4] Generating Visualizations...
python -m src.evaluation.visualizer
if %errorlevel% neq 0 (
    echo Visualization failed!
    exit /b %errorlevel%
)

echo [4/4] Recording Demo Video...
python -m src.evaluation.record_demo
if %errorlevel% neq 0 (
    echo Demo recording failed!
    exit /b %errorlevel%
)

echo All steps completed successfully! Results are in data/results/ and docs/videos/
pause
