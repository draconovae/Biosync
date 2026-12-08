@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || exit /b 1
)
call .venv\Scripts\activate.bat
python -m ensurepip --upgrade --default-pip || exit /b 1
python -m pip install --upgrade pip || exit /b 1
python -m pip install -r requirements.txt || exit /b 1
echo BioSync virtual environment ready at D:\BIOSYNC\.venv
pause