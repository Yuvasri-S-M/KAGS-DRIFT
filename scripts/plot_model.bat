@echo off
REM Run plot-model without "pip install -e ." (uses src/ on PYTHONPATH).
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
if not exist "%CD%\src\kags_drift\model_plots.py" (
  echo ERROR: model_plots.py not found. Use the merged2 folder that includes the plot-model update.
  exit /b 1
)
python -m kags_drift.cli plot-model %*
