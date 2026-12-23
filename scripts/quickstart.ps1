# Windows PowerShell: create a virtual environment, install, train a demo model, run the bank replay demo.
# If activation is blocked, run once in this window:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
kags-drift train --clients 600 --out models\gbm.joblib
kags-drift demo --model models\gbm.joblib --html-out demo_out\console.html
Write-Host "Opening demo_out\console.html ..."
Start-Process demo_out\console.html
