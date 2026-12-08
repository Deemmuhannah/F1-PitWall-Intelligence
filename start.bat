@echo off
rem Start the F1 Pit Wall Intelligence dashboard (double-click this file).
rem Requires Python 3.10-3.13 installed and on PATH (python.org installer, tick "Add to PATH").
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment and installing requirements - first run only...
  python -m venv .venv || goto :nopython
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)
echo Starting server - open http://localhost:8000 in your browser.
start "" http://localhost:8000
".venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir backend --port 8000
goto :eof
:nopython
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
goto :eof
:fail
echo Installing requirements failed. Check your internet connection and try again.
pause
