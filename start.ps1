# Start the F1 Pit Wall Intelligence dashboard at http://localhost:8000
# First run: creates .venv and installs the pinned requirements.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
Write-Host "Loading models and starting server on http://localhost:8000 ..."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
