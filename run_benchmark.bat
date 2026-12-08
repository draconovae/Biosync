@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set PYTHONPATH=src
pytest tests\ -v || exit /b 1
python scripts\verify_bidmc.py --data-dir data\raw\bidmc --out-dir outputs\tables || exit /b 1
pause