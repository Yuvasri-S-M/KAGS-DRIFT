@echo off
REM Windows Command Prompt: create a virtual environment, install, train a demo model, run the bank replay demo.
cd /d "%~dp0\.."
python -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail
pip install -e ".[dev]" || goto :fail
kags-drift train --clients 600 --out models\gbm.joblib || goto :fail
kags-drift demo --model models\gbm.joblib --html-out demo_out\console.html || goto :fail
start "" demo_out\console.html
goto :eof
:fail
echo Something failed. See docs\SETUP.md (Troubleshooting).
exit /b 1
