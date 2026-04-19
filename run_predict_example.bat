@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat 2>nul
if errorlevel 1 (
  python -m venv venv
  call venv\Scripts\activate.bat
  pip install -q -r requirements.txt
)
python predict.py --example
