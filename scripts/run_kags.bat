@echo off
REM Run any kags-drift CLI subcommand without editable install.
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
python -m kags_drift.cli %*
