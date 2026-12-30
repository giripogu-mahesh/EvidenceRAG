@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-lite.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m scripts.launch --mode demo
if errorlevel 1 goto failed
exit /b 0
:failed
echo Please check Python 3.12 and the messages above. See README.md for manual setup.
pause
exit /b 1
